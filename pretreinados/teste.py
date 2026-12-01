"""Avaliação no teste (100 jogos) do experimento com encoders pré-treinados, com a configuração congelada.

O teste do CP3 já foi aberto uma vez (outputs/checkpoint-3/teste/trava.json). Esta é uma avaliação
POSTERIOR à primeira, e fica registrada como tal em trava.json e metricas.csv. Só roda com
--confirmo-avaliacao-posterior, depois do OK do responsável. Cada método usa a média dos 5 modelos das
dobras, com σ, percentil e distância escolhidos fora da dobra no treino.
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from cp3.posproc import picos, suavizar, top_k

NOTA = "avaliação posterior à primeira: o teste do CP3 foi aberto antes; configuração escolhida só no treino"


def _hash(arquivos):
    resumo = sha256()
    for arquivo in arquivos:
        resumo.update(arquivo.name.encode())
        resumo.update(arquivo.read_bytes())
    return resumo.hexdigest()


def _travar(destino, hash_atual):
    trava = destino / "trava.json"
    if trava.is_file():
        if json.loads(trava.read_text(encoding="utf-8"))["hash"] != hash_atual:
            sys.exit("A configuração mudou depois da avaliação no teste; o teste não é reaberto.")
        return
    trava.write_text(json.dumps(dict(hash=hash_atual, data=datetime.now().isoformat(timespec="seconds"), nota=NOTA),
                                ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main(argv=None):
    from cp3.classico import Classico
    from cp3.conjunto import PASSO_S as PASSO_CP3, carregar_tempo
    from cp3.cv import N_DOBRAS, base_modelo
    from cp3.divisao import ler_divisao
    from pretreinados.cabeca import PASSO_S, CabecaTemporal, carregar_tempo_emb
    from pretreinados.cv import SAIDA, _linha
    from pretreinados.extrair import RAIZ, RAIZ_CP3, RAIZ_EMB

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimento", required=True)
    parser.add_argument("--encoders", default="panns,wavlm")
    parser.add_argument("--confirmo-avaliacao-posterior", action="store_true")
    args = parser.parse_args(argv)
    if not args.confirmo_avaliacao_posterior:
        sys.exit("O teste só é aberto com --confirmo-avaliacao-posterior, depois do OK do responsável.")

    divisao = ler_divisao()
    saida, raiz = SAIDA / args.experimento, RAIZ / "cv" / args.experimento
    if json.loads((saida / "jogos.json").read_text(encoding="utf-8"))["modo"] != "divisao":
        sys.exit("O teste só é avaliado com modelos treinados nas dobras de divisao.json.")
    nomes = ["classico", *(f"cabeca_{e}" for e in args.encoders.split(","))]
    configs = {n: json.loads((saida / f"config_{n}.json").read_text(encoding="utf-8")) for n in nomes}
    destino = saida / "teste"
    destino.mkdir(parents=True, exist_ok=True)
    _travar(destino, _hash([Path("outputs/checkpoint-3/divisao.json"), saida / "jogos.json",
                            *(saida / f"config_{n}.json" for n in nomes)]))

    previsoes = {}
    for nome in nomes:
        config = configs[nome]
        if nome == "classico":
            modelo, passo = Classico(cache=RAIZ / "classico_atrib"), PASSO_CP3
            tempos = [carregar_tempo(j, n, raiz=RAIZ_CP3) for j in divisao["teste"] for n in (1, 2)]
            estados = [modelo.carregar(base_modelo(raiz, nome, config["sigma"], d)) for d in range(N_DOBRAS)]
        else:
            encoder = nome.removeprefix("cabeca_")
            modelo, passo = CabecaTemporal(), PASSO_S
            tempos = [carregar_tempo_emb(encoder, j, n, RAIZ_EMB) for j in divisao["teste"] for n in (1, 2)]
            estados = [modelo.carregar(base_modelo(raiz, nome, config["sigma"], d), tempos[0].emb.shape[1])
                       for d in range(N_DOBRAS)]
        curvas = [suavizar(np.mean([modelo.prever(e, t) for e in estados], axis=0), passo) for t in tempos]
        previsoes[nome] = (tempos, curvas, passo)

    linhas = []
    k_gb = None
    for nome, (tempos, curvas, passo) in previsoes.items():
        config = configs[nome]
        alertas = [(t.jogo, t.numero, t.eventos, picos(p, passo, config["percentil"], config["d"]))
                   for t, p in zip(tempos, curvas)]
        linhas.append(dict(_linha(nome, "melhor F1 (escolhido no treino)", alertas), nota=NOTA))
        if nome == "classico":
            k_gb = {(j, n): len(a) for j, n, _, a in alertas}
        else:
            mesmo_k = [(t.jogo, t.numero, t.eventos, top_k(p, passo, k_gb[(t.jogo, t.numero)], config["d"]))
                       for t, p in zip(tempos, curvas)]
            linhas.append(dict(_linha(nome, "mesmo nº de alertas do GB", mesmo_k), nota=NOTA))
    campos = list(dict.fromkeys(c for linha in linhas for c in linha))
    with (destino / "metricas.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas)
    for linha in linhas:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in linha.items() if k != "nota"},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
