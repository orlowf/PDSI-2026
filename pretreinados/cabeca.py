"""Cabeça temporal (convoluções 1D + Transformer pequeno) sobre embeddings congelados, passo de 1 s.

Segue a interface de modelo de cp3.cv (treinar, prever, salvar, carregar), para reaproveitar a
validação cruzada por jogo do CP3. Alvo gaussiano e pós-processamento de picos são os do CP3.
"""

import copy
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cp3.rotulos import alvo_gaussiano

PASSO_S = 1.0
CONTEXTO = 120  # 2 min
SALTO_PREVISAO = 30

# Alvos auxiliares (só no treino): cada classe-alvo em separado e os demais eventos do SoccerNet, para a rede
# aprender a separar a exaltação de um lance da de uma falta, escanteio ou bola fora. A curva dos alertas
# continua sendo só a saída principal (união dos lances-alvo).
GRUPOS_AUX = (("Goal",), ("Shots on target",), ("Shots off target",), ("Penalty",), ("Red card", "Yellow->red card"),
              ("Ball out of play",), ("Throw-in",), ("Foul",), ("Indirect free-kick",), ("Clearance",), ("Corner",),
              ("Substitution",), ("Kick-off",), ("Direct free-kick",), ("Offside",), ("Yellow card",))
PESO_AUX = 0.5


@dataclass
class TempoEmb:
    jogo: str
    numero: int
    emb: np.ndarray
    eventos: list
    todos: list = field(default_factory=list)  # todos os eventos anotados (t, rótulo), para os alvos auxiliares

    @property
    def n_passos(self):
        return len(self.emb)


def _atributos_cp3(jogo, numero):
    """Atributos do gradient boosting do CP3 (passo de 0,5 s) levados a 1 s e normalizados no próprio tempo."""
    from cp3.conjunto import normalizar_robusto
    from pretreinados.extrair import RAIZ

    x = np.load(RAIZ / "classico_atrib" / jogo / f"{numero}.npy")
    x = x[: len(x) // 2 * 2].reshape(-1, 2, x.shape[1]).mean(axis=1)
    return normalizar_robusto(x)


def _emb(nome, jogo, numero, raiz_emb):
    """"whisper_large_g4@2" é só o bloco 2 (de 0 a 3) do embedding por blocos de camadas."""
    from pretreinados.extrair import caminho_emb

    nome, _, bloco = nome.partition("@")
    x = np.load(caminho_emb(nome, jogo, numero, raiz_emb))
    if not bloco:
        return x
    grupos = int(re.search(r"_g(\d+)$", nome)[1])
    return np.ascontiguousarray(x.reshape(len(x), grupos, -1)[:, int(bloco)])


def carregar_tempo_emb(encoder, jogo, numero, raiz_emb, anotacoes=None):
    from cp3.conjunto import _origem, anotacoes_soccernet
    from cp3.rotulos import eventos_alvo
    from ouvindo_o_gol import dedupe_events

    anotacoes = anotacoes if anotacoes is not None else anotacoes_soccernet()
    # "a+b" concatena os embeddings de dois encoders (mesmo passo de 1 s); "cp3" são os atributos do CP3
    partes = [_atributos_cp3(jogo, numero) if nome == "cp3" else _emb(nome, jogo, numero, raiz_emb)
              for nome in encoder.split("+")]
    n = min(len(x) for x in partes)
    emb = partes[0] if len(partes) == 1 else np.concatenate([x[:n] for x in partes], axis=1)
    origem = _origem(anotacoes, jogo, numero)
    eventos = eventos_alvo(anotacoes, origem, jogo, numero)
    todos = dedupe_events([(e["position_ms"] / 1000, e["label"]) for e in anotacoes[origem][f"{jogo}/{numero}_224p.mkv"]])
    return TempoEmb(jogo, numero, emb, eventos, todos)


class Rede(nn.Module):
    def __init__(self, entrada, d=192, camadas=2, cabecas=4, dropout=0.2, contexto=CONTEXTO, saidas=1, grupos=1):
        super().__init__()
        # grupos > 1: a entrada são N blocos de camadas do encoder; a rede aprende um peso por bloco (softmax)
        # e usa a soma ponderada dos blocos normalizados
        self.grupos = grupos
        if grupos > 1:
            entrada //= grupos
            self.mistura = nn.Parameter(torch.zeros(grupos))
            self.norma_grupos = nn.LayerNorm(entrada, elementwise_affine=False)
        self.entrada = nn.Sequential(nn.LayerNorm(entrada), nn.Dropout(dropout), nn.Linear(entrada, d))
        self.convs = nn.ModuleList(nn.Conv1d(d, d, 5, padding=2) for _ in range(2))
        self.normas = nn.ModuleList(nn.LayerNorm(d) for _ in range(2))
        self.posicao = nn.Parameter(torch.zeros(1, contexto, d))
        camada = nn.TransformerEncoderLayer(d, cabecas, 2 * d, dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(camada, camadas, enable_nested_tensor=False)
        self.saida = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, saidas))

    def forward(self, x):  # (lote, passos, entrada) → logits (lote, passos, saídas); a saída 0 é a principal
        if self.grupos > 1:
            x = self.norma_grupos(x.reshape(*x.shape[:2], self.grupos, -1))
            x = (torch.softmax(self.mistura, 0)[:, None] * x).sum(dim=2)
        h = self.entrada(x)
        for conv, norma in zip(self.convs, self.normas):
            h = h + F.gelu(conv(norma(h).transpose(1, 2))).transpose(1, 2)
        h = self.transformer(h + self.posicao[:, :h.shape[1]])
        return self.saida(h)


def _pesos_janela(n):
    return np.hanning(n + 2)[1:-1].astype(np.float32)


def nome_modelo(encoder, auxiliares=False, sementes=1, ponderar=1):
    return (f"cabeca_{encoder}" + (f"_pond{ponderar}" if ponderar > 1 else "") + ("_aux" if auxiliares else "")
            + (f"_s{sementes}" if sementes > 1 else ""))


def de_nome(nome):
    """Inverso de nome_modelo: (encoder, CabecaTemporal configurada)."""
    m = re.fullmatch(r"cabeca_(.+?)(?:_pond(\d+))?(_aux)?(?:_s(\d+))?", nome)
    return m[1], CabecaTemporal(auxiliares=bool(m[3]), sementes=int(m[4] or 1), grupos=int(m[2] or 1))


class CabecaTemporal:
    def __init__(self, dispositivo=None, max_epocas=40, paciencia=6, passos_por_epoca=150, lote=64, lr=3e-4,
                 semente=2026, auxiliares=False, sementes=1, **arquitetura):
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_epocas, self.paciencia = max_epocas, paciencia
        self.passos_por_epoca, self.lote, self.lr = passos_por_epoca, lote, lr
        self.semente, self.sementes = semente, sementes
        self.auxiliares = auxiliares
        self.arquitetura = dict(arquitetura, saidas=1 + len(GRUPOS_AUX) * auxiliares)
        self.historico = []

    def _dados(self, tempos, sigma_s):
        dados = []
        for t in tempos:
            alvos = [alvo_gaussiano([e for e, _ in t.eventos], t.n_passos, PASSO_S, sigma_s)]
            if self.auxiliares:
                alvos += [alvo_gaussiano([e for e, r in t.todos if r in grupo], t.n_passos, PASSO_S, sigma_s)
                          for grupo in GRUPOS_AUX]
            dados.append((torch.from_numpy(np.ascontiguousarray(t.emb)).to(self.dispositivo),
                          torch.from_numpy(np.stack(alvos, axis=1)).to(self.dispositivo)))
        return dados

    def _lote(self, dados, rng):
        xs, ys = [], []
        for i in rng.integers(0, len(dados), self.lote):
            x, y = dados[i]
            inicio = int(rng.integers(0, len(y) - CONTEXTO + 1))
            xs.append(x[inicio:inicio + CONTEXTO])
            ys.append(y[inicio:inicio + CONTEXTO])
        return torch.stack(xs).float(), torch.stack(ys)

    @staticmethod
    def _perda(logits, alvo, peso):
        """Perda da saída principal (a do early stopping) mais, se houver, a média das auxiliares × PESO_AUX."""
        principal = F.binary_cross_entropy_with_logits(logits[..., 0], alvo[..., 0], pos_weight=peso[0])
        if alvo.shape[-1] == 1:
            return principal
        return principal + PESO_AUX * F.binary_cross_entropy_with_logits(logits[..., 1:], alvo[..., 1:],
                                                                           pos_weight=peso[1:])

    def treinar(self, treino, validacao, sigma_s):
        if self.sementes == 1:
            return self._treinar_uma(treino, validacao, sigma_s, self.semente)
        redes, historicos = nn.ModuleList(), []
        for k in range(self.sementes):
            redes.append(self._treinar_uma(treino, validacao, sigma_s, self.semente + k))
            historicos.append(self.historico)
        self.historico = historicos
        return redes.eval()

    def _treinar_uma(self, treino, validacao, sigma_s, semente):
        torch.manual_seed(semente)
        rng = np.random.default_rng(semente)
        dados, dados_val = self._dados(treino, sigma_s), self._dados(validacao, sigma_s)
        media = torch.cat([y for _, y in dados]).mean(dim=0).double().cpu().numpy()
        peso = torch.tensor(np.clip((1 - media) / np.maximum(media, 1e-6), 1, 100), dtype=torch.float32,
                            device=self.dispositivo)
        rede = Rede(treino[0].emb.shape[1], **self.arquitetura).to(self.dispositivo)
        otimizador = torch.optim.AdamW(rede.parameters(), lr=self.lr, weight_decay=0.05)
        melhor, melhor_estado, sem_melhora = float("inf"), None, 0
        self.historico = []
        for epoca in range(self.max_epocas):
            rede.train()
            perdas = []
            for _ in range(self.passos_por_epoca):
                x, y = self._lote(dados, rng)
                perda = self._perda(rede(x), y, peso)
                otimizador.zero_grad()
                perda.backward()
                nn.utils.clip_grad_norm_(rede.parameters(), 1.0)
                otimizador.step()
                perdas.append(perda.item())
            perda_val = self._perda_validacao(rede, dados_val, peso)
            self.historico.append((epoca, float(np.mean(perdas)), perda_val))
            if perda_val < melhor - 1e-4:
                melhor, sem_melhora = perda_val, 0
                melhor_estado = copy.deepcopy({k: v.detach().cpu() for k, v in rede.state_dict().items()})
            else:
                sem_melhora += 1
                if sem_melhora >= self.paciencia:
                    break
        rede.load_state_dict(melhor_estado)
        return rede.eval()

    @torch.no_grad()
    def _logits_tempo(self, rede, x):
        """Janelas de 2 min a cada 30 s; as sobreposições são combinadas com peso de Hann (centro vale mais)."""
        n = len(x)
        if n < CONTEXTO:
            raise ValueError(f"Tempo com {n} passos, menos que o contexto de {CONTEXTO}.")
        inicios = list(range(0, n - CONTEXTO + 1, SALTO_PREVISAO))
        if inicios[-1] != n - CONTEXTO:
            inicios.append(n - CONTEXTO)
        janelas = torch.stack([x[i:i + CONTEXTO] for i in inicios]).float()
        logits = torch.cat([rede(janelas[k:k + 64])[..., 0] for k in range(0, len(janelas), 64)]).cpu().numpy()
        pesos = _pesos_janela(CONTEXTO)
        soma, total = np.zeros(n, np.float64), np.zeros(n, np.float64)
        for inicio, valores in zip(inicios, logits):
            soma[inicio:inicio + CONTEXTO] += pesos * valores
            total[inicio:inicio + CONTEXTO] += pesos
        return soma / np.maximum(total, 1e-9)

    @torch.no_grad()
    def _perda_validacao(self, rede, dados_val, peso):
        rede.eval()
        perdas = []
        for x, y in dados_val:
            logits = torch.from_numpy(self._logits_tempo(rede, x)).float().to(self.dispositivo)
            perdas.append(F.binary_cross_entropy_with_logits(logits, y[:, 0], pos_weight=peso[0]).item())
        return float(np.mean(perdas))

    @torch.no_grad()
    def prever(self, estado, t):
        estado = estado.to(self.dispositivo).eval()
        x = torch.from_numpy(np.ascontiguousarray(t.emb)).to(self.dispositivo)
        redes = estado if isinstance(estado, nn.ModuleList) else [estado]
        return np.mean([1 / (1 + np.exp(-self._logits_tempo(r, x))) for r in redes], axis=0).astype(np.float32)

    def salvar(self, estado, base):
        torch.save(estado.state_dict(), base.with_suffix(".pt"))
        base.with_suffix(".historico.json").write_text(json.dumps(self.historico) + "\n", encoding="utf-8")

    def carregar(self, base, entrada):
        rede = Rede(entrada, **self.arquitetura)
        if self.sementes > 1:
            rede = nn.ModuleList(Rede(entrada, **self.arquitetura) for _ in range(self.sementes))
        rede.load_state_dict(torch.load(base.with_suffix(".pt"), map_location="cpu", weights_only=True))
        return rede.to(self.dispositivo).eval()


PERCENTIS = (90, 93, 95, 97, 98, 99, 99.5)  # passo de 1 s: metade dos passos do CP3, grade estendida para baixo
DS = (10, 20, 30)
SIGMAS = (2, 4, 6)


def escolher_operacao(nome, tempos, passo_s, caminho_curva, saida, sigmas=SIGMAS, percentis=PERCENTIS, ds=DS):
    """Como cp3.cv.escolher_operacao, mas com o passo como parâmetro. Só usa previsões fora da dobra do treino."""
    from avaliar_alternativas_checkpoint2 import measure
    from cp3.cv import melhor_linha
    from cp3.posproc import picos, suavizar

    linhas = []
    for sigma in sigmas:
        curvas = [suavizar(np.load(caminho_curva(sigma, t)), passo_s) for t in tempos]
        for percentil in percentis:
            for d in ds:
                previsoes = [(t.jogo, t.numero, t.eventos, picos(p, passo_s, percentil, d)) for t, p in zip(tempos, curvas)]
                metricas, *_ = measure(previsoes)
                linhas.append(dict(sigma=sigma, percentil=percentil, d=d, **metricas))
    escolhida = melhor_linha(linhas)
    saida = Path(saida)
    saida.mkdir(parents=True, exist_ok=True)
    with (saida / f"calibracao_{nome}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*linhas[0], "selecionado"])
        writer.writeheader()
        for linha in linhas:
            writer.writerow(dict(linha, selecionado=linha is escolhida))
    config = {chave: escolhida[chave] for chave in ("sigma", "percentil", "d", "f1", "alertas")}
    (saida / f"config_{nome}.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    return config
