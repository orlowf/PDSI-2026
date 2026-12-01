"""Piloto de ponta a ponta com 2 jogos de treino: extração, cabeça temporal e gradient boosting do CP3.

É um teste de fumaça e de tempo, não um resultado: treina num jogo, avalia no outro e vice-versa,
com ponto de operação fixo (sem escolha). Nenhum jogo do teste é tocado.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from avaliar_alternativas_checkpoint2 import measure
from cp3.posproc import picos, suavizar

SAIDA = Path("outputs/pretreinados/piloto.json")
JOGOS_PADRAO = (
    "spain_laliga/2015-2016/2016-03-20 - 22-30 Real Madrid 4 - 0 Sevilla",
    "italy_serie-a/2016-2017/2017-04-02 - 21-45 Napoli 1 - 1 Juventus",
)


def _avaliar(previsoes):
    metricas, acertos, anotados, _ = measure(previsoes)
    return dict(metricas, por_classe={k: [acertos[k], anotados[k]] for k in anotados})


def main(argv=None):
    from cp3.classico import Classico
    from cp3.conjunto import PASSO_S as PASSO_CP3, carregar_tempo
    from cp3.divisao import ler_divisao
    from pretreinados.cabeca import PASSO_S, CabecaTemporal, carregar_tempo_emb
    from pretreinados.extrair import RAIZ, RAIZ_CP3, RAIZ_EMB
    from pretreinados.extrair import main as extrair

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jogos", nargs=2, default=JOGOS_PADRAO)
    parser.add_argument("--encoder", default="panns")
    args = parser.parse_args(argv)
    divisao = ler_divisao()
    assert all(j in divisao["treino"] for j in args.jogos), "o piloto usa só jogos de treino"

    inicio = time.monotonic()
    extrair(["--jogos", *args.jogos, "--encoders", args.encoder])
    resultado = dict(jogos=list(args.jogos), s_extracao_total=round(time.monotonic() - inicio, 1))

    cp3 = {j: [carregar_tempo(j, n, raiz=RAIZ_CP3) for n in (1, 2)] for j in args.jogos}
    emb = {j: [carregar_tempo_emb(args.encoder, j, n, RAIZ_EMB) for n in (1, 2)] for j in args.jogos}
    a, b = args.jogos
    modelos = {
        "cabeca": (CabecaTemporal(), emb, PASSO_S, 98),
        "classico": (Classico(cache=RAIZ / "piloto_classico"), cp3, PASSO_CP3, 99),
    }
    for nome, (modelo, tempos, passo, percentil) in modelos.items():
        previsoes, segundos = [], 0.0
        for treino, alvo in ((a, b), (b, a)):
            comeco = time.monotonic()
            estado = modelo.treinar([tempos[treino][0]], [tempos[treino][1]], sigma_s=2)
            segundos += time.monotonic() - comeco
            for t in tempos[alvo]:
                p = suavizar(modelo.prever(estado, t), passo)
                previsoes.append((t.jogo, t.numero, t.eventos, picos(p, passo, percentil, 10)))
        resultado[nome] = dict(s_treino_2_ajustes=round(segundos, 1), percentil=percentil, d=10,
                               **_avaliar(previsoes))
        if nome == "cabeca":
            resultado[nome]["epocas_ultimo_ajuste"] = len(modelo.historico)
        print(nome, json.dumps(resultado[nome], ensure_ascii=False), flush=True)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(resultado, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
