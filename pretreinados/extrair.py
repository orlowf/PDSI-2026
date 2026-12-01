"""Por jogo: obtém o áudio, calcula os atributos do CP3 e os embeddings dos encoders, e só então apaga o WAV.

Tudo fica em .cache/pretreinados (NDA do SoccerNet). O registro com tempos e tamanhos vai para
outputs/pretreinados/extracao.csv. Nada aqui escreve em .cache/checkpoint-3 ou outputs/checkpoint-3.
Não rode duas extrações ao mesmo tempo: cada uma limpa a pasta de transferências ao começar.
"""

import argparse
import csv
import hashlib
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

RAIZ = Path(".cache/pretreinados")
RAIZ_CP3 = RAIZ / "cp3_atributos"
RAIZ_EMB = RAIZ / "emb"
RAIZ_MIDIA = RAIZ / "midia"
REGISTRO = Path("outputs/pretreinados/extracao.csv")
LIVRE_MINIMO = 15 * 10**9
CAMPOS = ("jogo", "estado", "origem", "s_audio", "s_cp3", "s_encoders", "mb_wav", "mb_cp3", "mb_emb", "motivo")


def caminho_emb(encoder, jogo, numero, raiz=RAIZ_EMB):
    return Path(raiz) / encoder / jogo / f"{numero}.npy"


def emb_pronto(encoder, jogo, numero, raiz=RAIZ_EMB):
    try:
        x = np.load(caminho_emb(encoder, jogo, numero, raiz), mmap_mode="r")
    except (OSError, ValueError):
        return False
    return x.ndim == 2 and len(x) > 60 and bool(np.isfinite(x[:: max(1, len(x) // 50)]).all())


class Encoders:
    """Carrega cada encoder uma vez, sob demanda."""

    def __init__(self, nomes, dispositivo="cuda"):
        self.nomes = list(nomes)
        self.dispositivo = dispositivo
        self._modelos = {}

    def calcular(self, nome, y):
        if nome == "panns":
            from pretreinados import panns

            if nome not in self._modelos:
                self._modelos[nome] = panns.carregar(dispositivo=self.dispositivo)
            return panns.embeddings(self._modelos[nome], y, dispositivo=self.dispositivo)
        if nome in ("ast", "wavlm"):
            from pretreinados.hf_encoders import EncoderAST, EncoderWavLM

            if nome not in self._modelos:
                self._modelos[nome] = (EncoderAST if nome == "ast" else EncoderWavLM)(self.dispositivo)
            return self._modelos[nome](y)
        raise ValueError(f"Encoder desconhecido: {nome}")


def _mb(caminhos):
    return sum(p.stat().st_size for p in caminhos if p.is_file()) / 1e6


def _gravar_npy(destino, x):
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_name(f".{destino.name}.tmp")
    with temporario.open("wb") as stream:
        np.save(stream, x)
    temporario.replace(destino)


def processar_jogo(jogo, encoders, revisao, faixas, raiz_cp3=RAIZ_CP3, raiz_emb=RAIZ_EMB, raiz_midia=RAIZ_MIDIA,
                   recuperar=False):
    from cp3.extrair import extrair_tempo, tempo_pronto
    from executar_checkpoint2_integral import cached_wavs

    linha = dict(jogo=jogo.path)
    falta_cp3 = [t for t in (1, 2) if not tempo_pronto(Path(raiz_cp3) / jogo.path / str(t))]
    falta_emb = [(nome, t) for nome in encoders.nomes for t in (1, 2) if not emb_pronto(nome, jogo.path, t, raiz_emb)]
    if not falta_cp3 and not falta_emb:
        return dict(linha, estado="ja_existia")

    inicio = time.monotonic()
    wavs = cached_wavs(jogo)
    baixado = wavs is None
    pasta_baixada = Path(raiz_midia) / "audio" / jogo.path
    try:
        if baixado:
            from adquirir_midias_checkpoint2_integral import acquire_game

            wavs = acquire_game(jogo.path, jogo.source, jogo.annotations, Path(raiz_midia), revisao, faixas,
                                recovery=recuperar)
        linha.update(origem="baixado" if baixado else "local", s_audio=f"{time.monotonic() - inicio:.1f}",
                     mb_wav=f"{_mb(wavs):.1f}")

        inicio = time.monotonic()
        for t in falta_cp3:
            extrair_tempo(wavs[t - 1], Path(raiz_cp3) / jogo.path / str(t))
        linha["s_cp3"] = f"{time.monotonic() - inicio:.1f}"

        tempos_enc = {}
        for t in sorted({t for _, t in falta_emb}):
            y, sr = sf.read(wavs[t - 1], dtype="float32", always_2d=True)
            if sr != 16000:
                raise ValueError(f"Taxa de amostragem {sr} Hz; esperado 16000 Hz.")
            y = y.mean(axis=1)
            for nome in [n for n, tt in falta_emb if tt == t]:
                comeco = time.monotonic()
                x = encoders.calcular(nome, y)
                if len(x) != int(len(y) // 16000) or not np.isfinite(x).all():
                    raise ValueError(f"{nome}: embedding inválido ({x.shape}).")
                _gravar_npy(caminho_emb(nome, jogo.path, t, raiz_emb), x)
                tempos_enc[nome] = tempos_enc.get(nome, 0.0) + time.monotonic() - comeco
        linha["s_encoders"] = ";".join(f"{n}={s:.1f}" for n, s in tempos_enc.items())
    finally:
        if baixado:
            shutil.rmtree(pasta_baixada, ignore_errors=True)
    linha["mb_cp3"] = f"{_mb(list((Path(raiz_cp3) / jogo.path).rglob('*'))):.1f}"
    linha["mb_emb"] = f"{_mb([caminho_emb(n, jogo.path, t, raiz_emb) for n in encoders.nomes for t in (1, 2)]):.1f}"
    return dict(linha, estado="pronto")


def _registrar(registro, linha):
    registro = Path(registro)
    registro.parent.mkdir(parents=True, exist_ok=True)
    novo = not registro.exists()
    with registro.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CAMPOS)
        if novo:
            writer.writeheader()
        writer.writerow({c: linha.get(c, "") for c in CAMPOS})


def ordem_treino(divisao):
    """Jogos de treino alternando as dobras (ordem fixa por hash), para que qualquer prefixo fique equilibrado."""
    por_dobra = {}
    for jogo in sorted(divisao["treino"], key=lambda j: hashlib.sha256(f"pretreinados|{j}".encode()).hexdigest()):
        por_dobra.setdefault(divisao["dobras"][jogo], []).append(jogo)
    ordem = []
    for i in range(max(len(v) for v in por_dobra.values())):
        ordem += [por_dobra[d][i] for d in sorted(por_dobra) if i < len(por_dobra[d])]
    return ordem


def catalogo():
    from executar_checkpoint2_integral import games_from_annotations
    from ouvindo_o_gol import ANNOTATIONS_DIR

    return {jogo.path: jogo for jogo in games_from_annotations(ANNOTATIONS_DIR)}


def main(argv=None):
    from cp3.divisao import ler_divisao

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, help="os N primeiros jogos de treino da ordem equilibrada por dobra")
    parser.add_argument("--jogos", nargs="+", help="jogos explícitos (caminho competição/temporada/jogo)")
    parser.add_argument("--encoders", default="panns")
    parser.add_argument("--faixas", type=int, default=8)
    parser.add_argument("--recuperar", action="store_true", help="modo de recuperação HQ do CP2")
    parser.add_argument("--teste", action="store_true", help="permite jogos do teste (só na avaliação final)")
    parser.add_argument("--registro", type=Path, default=REGISTRO)
    args = parser.parse_args(argv)

    divisao = ler_divisao()
    nomes = args.jogos or ordem_treino(divisao)[:args.n]
    proibidos = sorted(set(nomes) & set(divisao["teste"]))
    if proibidos and not args.teste:
        sys.exit(f"{len(proibidos)} jogo(s) do teste pedidos sem --teste; o teste só é aberto no final.")
    fora = sorted(set(nomes) - set(divisao["treino"]) - set(divisao["teste"]))
    if fora:
        sys.exit(f"Jogos fora da divisão: {fora[:3]}")
    jogos = [catalogo()[j] for j in nomes]

    revisao = None
    encoders = Encoders(args.encoders.split(","))
    shutil.rmtree(RAIZ_MIDIA / "transferencias", ignore_errors=True)
    for jogo in jogos:
        RAIZ.mkdir(parents=True, exist_ok=True)
        livre = shutil.disk_usage(RAIZ).free
        if livre < LIVRE_MINIMO:
            _registrar(args.registro, dict(jogo=jogo.path, estado="parado", motivo=f"disco com {livre / 1e9:.1f} GB"))
            return 1
        try:
            from executar_checkpoint2_integral import cached_wavs

            if revisao is None and cached_wavs(jogo) is None:
                from adquirir_midias_checkpoint2_integral import resolve_revision

                revisao = resolve_revision()
            linha = processar_jogo(jogo, encoders, revisao, args.faixas, recuperar=args.recuperar)
        except Exception as exc:  # um jogo ruim não interrompe a fila
            linha = dict(jogo=jogo.path, estado="falha", motivo=f"{type(exc).__name__}: {str(exc)[:300]}")
            if type(exc).__name__ == "AccessError":
                _registrar(args.registro, dict(linha, estado="parado"))
                return 1
        _registrar(args.registro, linha)
        print(f"{linha['estado']:10s} {linha.get('s_audio', '-'):>7s}s áudio {linha.get('s_cp3', '-'):>6s}s cp3 "
              f"{linha.get('s_encoders', '-')}  {jogo.path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
