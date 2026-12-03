"""Quanto vídeo é preciso ver: cortes de ±15 s em volta de cada alerta, unidos quando se sobrepõem.

Só nos jogos de treino, com as previsões fora da dobra da cabeça do Whisper (a configuração do teste). Compara com
um sorteio do mesmo número de alertas por tempo de jogo. Uso: python -m pretreinados.tempo_assistido
"""

import csv
import json
from pathlib import Path

import numpy as np

from avaliar_alternativas_checkpoint2 import measure
from cp3.conjunto import _origem, anotacoes_soccernet
from cp3.divisao import ler_divisao
from cp3.posproc import picos, suavizar
from cp3.rotulos import eventos_alvo

EXP = Path("outputs/pretreinados/treino393")
NOME = "cabeca_whisper_large"
PERCENTIS = (99, 97, 95, 90)
SORTEIOS = 20
MEIO_CORTE_S = 15


def _minutos(alertas, duracao):
    coberto = np.zeros(duracao + 1, bool)
    for t in alertas:
        coberto[max(0, int(t - MEIO_CORTE_S)):int(t + MEIO_CORTE_S)] = True
    return coberto.sum() / 60


def _linha(rotulo, previsoes, minutos, n_jogos):
    m, acertos, anotados, _ = measure(previsoes)
    return dict(metodo=rotulo, minutos_por_jogo=minutos / n_jogos, alertas_por_jogo=m["alertas"] / n_jogos,
                precisao=m["precisao"], revocacao=m["revocacao"], recall_gol=acertos["gol"] / anotados["gol"])


def main():
    cfg = json.loads((EXP / f"config_{NOME}.json").read_text(encoding="utf-8"))
    jogos = list(json.loads((EXP / "jogos.json").read_text(encoding="utf-8"))["dobras"])
    if set(jogos) & set(ler_divisao()["teste"]):
        raise SystemExit("Só jogos de treino.")
    raiz = Path(".cache/pretreinados/cv/treino393/oof") / NOME / f"sigma{cfg['sigma']}"
    anot = anotacoes_soccernet()
    tempos = []
    for j in jogos:
        for n in (1, 2):
            p = suavizar(np.load(raiz / j / f"{n}.npy"), 1.0)
            tempos.append((j, n, eventos_alvo(anot, _origem(anot, j, n), j, n), p))
    duracao = sum(len(p) for *_, p in tempos) / 60
    linhas = [dict(metodo="jogo inteiro", minutos_por_jogo=duracao / len(jogos), revocacao=1.0, recall_gol=1.0)]
    for perc in PERCENTIS:
        prev = [(j, n, ev, picos(p, 1.0, perc, cfg["d"])) for j, n, ev, p in tempos]
        minutos = sum(_minutos([t for t, _ in al], len(p)) for (*_, al), (*_, p) in zip(prev, tempos))
        rotulo = f"Whisper, percentil {perc}" + (" (configuração do teste)" if perc == cfg["percentil"] else "")
        linhas.append(_linha(rotulo, prev, minutos, len(jogos)))
        if perc == cfg["percentil"]:
            rng = np.random.default_rng(0)
            sorteios = []
            for _ in range(SORTEIOS):
                sp, minutos = [], 0.0
                for (j, n, ev, al), (*_, p) in zip(prev, tempos):
                    ts = np.sort(rng.uniform(0, len(p), len(al)))
                    sp.append((j, n, ev, [(float(t), 1.0) for t in ts]))
                    minutos += _minutos(ts, len(p))
                sorteios.append(_linha("sorteio", sp, minutos, len(jogos)))
            linhas.append({k: (np.mean([s[k] for s in sorteios]) if k != "metodo" else
                               f"sorteio, mesmo nº de alertas (média de {SORTEIOS})") for k in sorteios[0]})
    with (EXP / "tempo_assistido.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[1]))
        w.writeheader()
        w.writerows(linhas)
    for linha in linhas:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in linha.items()})


if __name__ == "__main__":
    main()
