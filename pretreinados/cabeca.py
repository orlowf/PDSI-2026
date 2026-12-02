"""Cabeça temporal (convoluções 1D + Transformer pequeno) sobre embeddings congelados, passo de 1 s.

Segue a interface de modelo de cp3.cv (treinar, prever, salvar, carregar), para reaproveitar a
validação cruzada por jogo do CP3. Alvo gaussiano e pós-processamento de picos são os do CP3.
"""

import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cp3.rotulos import alvo_gaussiano

PASSO_S = 1.0
CONTEXTO = 120  # 2 min
SALTO_PREVISAO = 30


@dataclass
class TempoEmb:
    jogo: str
    numero: int
    emb: np.ndarray
    eventos: list

    @property
    def n_passos(self):
        return len(self.emb)


def carregar_tempo_emb(encoder, jogo, numero, raiz_emb, anotacoes=None):
    from cp3.conjunto import _origem, anotacoes_soccernet
    from cp3.rotulos import eventos_alvo
    from pretreinados.extrair import caminho_emb

    anotacoes = anotacoes if anotacoes is not None else anotacoes_soccernet()
    # "a+b" concatena os embeddings de dois encoders (mesmo passo de 1 s)
    partes = [np.load(caminho_emb(nome, jogo, numero, raiz_emb)) for nome in encoder.split("+")]
    n = min(len(x) for x in partes)
    emb = partes[0] if len(partes) == 1 else np.concatenate([x[:n] for x in partes], axis=1)
    eventos = eventos_alvo(anotacoes, _origem(anotacoes, jogo, numero), jogo, numero)
    return TempoEmb(jogo, numero, emb, eventos)


class Rede(nn.Module):
    def __init__(self, entrada, d=192, camadas=2, cabecas=4, dropout=0.2, contexto=CONTEXTO):
        super().__init__()
        self.entrada = nn.Sequential(nn.LayerNorm(entrada), nn.Dropout(dropout), nn.Linear(entrada, d))
        self.convs = nn.ModuleList(nn.Conv1d(d, d, 5, padding=2) for _ in range(2))
        self.normas = nn.ModuleList(nn.LayerNorm(d) for _ in range(2))
        self.posicao = nn.Parameter(torch.zeros(1, contexto, d))
        camada = nn.TransformerEncoderLayer(d, cabecas, 2 * d, dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(camada, camadas, enable_nested_tensor=False)
        self.saida = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x):  # (lote, passos, entrada) → logits (lote, passos)
        h = self.entrada(x)
        for conv, norma in zip(self.convs, self.normas):
            h = h + F.gelu(conv(norma(h).transpose(1, 2))).transpose(1, 2)
        h = self.transformer(h + self.posicao[:, :h.shape[1]])
        return self.saida(h)[..., 0]


def _pesos_janela(n):
    return np.hanning(n + 2)[1:-1].astype(np.float32)


class CabecaTemporal:
    def __init__(self, dispositivo=None, max_epocas=40, paciencia=6, passos_por_epoca=150, lote=64, lr=3e-4,
                 semente=2026, **arquitetura):
        self.dispositivo = dispositivo or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_epocas, self.paciencia = max_epocas, paciencia
        self.passos_por_epoca, self.lote, self.lr = passos_por_epoca, lote, lr
        self.semente = semente
        self.arquitetura = arquitetura
        self.historico = []

    def _dados(self, tempos, sigma_s):
        return [(torch.from_numpy(np.ascontiguousarray(t.emb)).to(self.dispositivo),
                 torch.from_numpy(alvo_gaussiano([e for e, _ in t.eventos], t.n_passos, PASSO_S, sigma_s))
                 .to(self.dispositivo)) for t in tempos]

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
        return F.binary_cross_entropy_with_logits(logits, alvo, pos_weight=peso)

    def treinar(self, treino, validacao, sigma_s):
        torch.manual_seed(self.semente)
        rng = np.random.default_rng(self.semente)
        dados, dados_val = self._dados(treino, sigma_s), self._dados(validacao, sigma_s)
        media = float(torch.cat([y for _, y in dados]).mean())
        peso = torch.tensor(float(np.clip((1 - media) / max(media, 1e-6), 1, 100)), device=self.dispositivo)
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
        logits = torch.cat([rede(janelas[k:k + 64]) for k in range(0, len(janelas), 64)]).cpu().numpy()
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
            perdas.append(self._perda(logits, y, peso).item())
        return float(np.mean(perdas))

    @torch.no_grad()
    def prever(self, estado, t):
        estado = estado.to(self.dispositivo).eval()
        x = torch.from_numpy(np.ascontiguousarray(t.emb)).to(self.dispositivo)
        return (1 / (1 + np.exp(-self._logits_tempo(estado, x)))).astype(np.float32)

    def salvar(self, estado, base):
        torch.save(estado.state_dict(), base.with_suffix(".pt"))
        base.with_suffix(".historico.json").write_text(json.dumps(self.historico) + "\n", encoding="utf-8")

    def carregar(self, base, entrada):
        rede = Rede(entrada, **self.arquitetura)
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
