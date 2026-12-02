"""Combinação (média ponderada de curvas) do gradient boosting do CP3 e das cabeças temporais.

Cada curva é levada ao passo de 1 s (o gradient boosting, de 0,5 s, pela média de pares), padronizada dentro
do tempo de jogo (média 0, desvio 1) e somada com pesos. Pesos, percentil e distância são escolhidos pelo F1
fora da dobra nos 393 jogos de treino; a grade inclui cada modelo sozinho. Depois vêm a suavização e os
picos do CP3, com o mesmo pareamento de ±15 s.

Com --teste --confirmo-avaliacao-posterior, aplica a configuração congelada aos 100 jogos de teste (média
dos 5 modelos das dobras de cada componente). É a TERCEIRA abertura do teste, e fica registrada como tal.
"""

import argparse
import csv
import itertools
import json
import sys
from datetime import datetime
from hashlib import sha256
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cp3.posproc import picos, suavizar, top_k

PASSO = 1.0
MODELOS = ("classico", "cabeca_whisper_large", "cabeca_wavlm", "cabeca_whisper_large+wavlm")
PERCENTIS = (90, 93, 95, 97, 98, 99, 99.5)
DS = (10, 20, 30)
PASSO_PESO = 0.25
NOTA = ("terceira abertura do teste (1ª no CP3, 2ª para GB/PANNs/WavLM); configuração escolhida só fora da dobra "
        "no treino")


def grade_pesos(n, passo=PASSO_PESO):
    k = round(1 / passo)
    return [tuple(c / k for c in comb) for comb in itertools.product(range(k + 1), repeat=n) if sum(comb) == k]


def para_1s(p, nome):
    p = np.asarray(p, dtype=np.float64)
    if nome == "classico":  # 0,5 s → 1 s
        p = p[: len(p) // 2 * 2].reshape(-1, 2).mean(axis=1)
    return p


def padronizar(p):
    return (p - p.mean()) / (p.std() + 1e-9)


def fundir(curvas, pesos):
    n = min(len(c) for c in curvas)
    return sum(w * c[:n] for w, c in zip(pesos, curvas) if w)


def _eventos(jogo, numero):
    from cp3.conjunto import _origem, anotacoes_soccernet
    from cp3.rotulos import eventos_alvo

    anotacoes = anotacoes_soccernet()
    return eventos_alvo(anotacoes, _origem(anotacoes, jogo, numero), jogo, numero)


_CTX = {}


def _avaliar_pesos(pesos):
    from avaliar_alternativas_checkpoint2 import measure

    chaves, eventos, curvas = _CTX["chaves"], _CTX["eventos"], _CTX["curvas"]
    fundidas = [suavizar(fundir(cs, pesos), PASSO) for cs in curvas]
    linhas = []
    for percentil in PERCENTIS:
        for d in DS:
            prev = [(j, n, ev, picos(p, PASSO, percentil, d)) for (j, n), ev, p in zip(chaves, eventos, fundidas)]
            metricas, *_ = measure(prev)
            linhas.append(dict(pesos=list(pesos), percentil=percentil, d=d,
                               **{k: metricas[k] for k in ("alertas", "acertos", "precisao", "revocacao", "f1")}))
    return linhas


def _previsoes(chaves, eventos, curvas, pesos, percentil, d, k_por_tempo=None):
    prev = []
    for (j, n), ev, cs in zip(chaves, eventos, curvas):
        p = suavizar(fundir(cs, pesos), PASSO)
        alertas = top_k(p, PASSO, k_por_tempo[(j, n)], d) if k_por_tempo else picos(p, PASSO, percentil, d)
        prev.append((j, n, ev, alertas))
    return prev


def _curvas_teste(nome, sigma, jogos, raiz):
    from cp3.classico import Classico
    from cp3.conjunto import carregar_tempo
    from cp3.cv import N_DOBRAS, base_modelo
    from pretreinados.cabeca import CabecaTemporal, carregar_tempo_emb
    from pretreinados.extrair import RAIZ, RAIZ_CP3, RAIZ_EMB

    if nome == "classico":
        modelo = Classico(cache=RAIZ / "classico_atrib")
        tempos = [carregar_tempo(j, n, raiz=RAIZ_CP3) for j in jogos for n in (1, 2)]
        estados = [modelo.carregar(base_modelo(raiz, nome, sigma, d)) for d in range(N_DOBRAS)]
    else:
        modelo = CabecaTemporal()
        tempos = [carregar_tempo_emb(nome.removeprefix("cabeca_"), j, n, RAIZ_EMB) for j in jogos for n in (1, 2)]
        estados = [modelo.carregar(base_modelo(raiz, nome, sigma, d), tempos[0].emb.shape[1]) for d in range(N_DOBRAS)]
    return {(t.jogo, t.numero): np.mean([modelo.prever(e, t) for e in estados], axis=0) for t in tempos}


def main(argv=None):
    from cp3.cv import caminho_oof
    from cp3.divisao import ler_divisao
    from pretreinados.cv import SAIDA, _linha
    from pretreinados.extrair import RAIZ

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimento", default="treino393")
    parser.add_argument("--modelos", default=",".join(MODELOS))
    parser.add_argument("--teste", action="store_true")
    parser.add_argument("--confirmo-avaliacao-posterior", action="store_true")
    args = parser.parse_args(argv)
    if args.teste and not args.confirmo_avaliacao_posterior:
        sys.exit("O teste só é aberto com --confirmo-avaliacao-posterior, depois do OK do responsável.")

    divisao = ler_divisao()
    saida, raiz = SAIDA / args.experimento, RAIZ / "cv" / args.experimento
    nomes = args.modelos.split(",")
    configs = {n: json.loads((saida / f"config_{n}.json").read_text(encoding="utf-8")) for n in nomes}

    if not args.teste:
        jogos = sorted(json.loads((saida / "jogos.json").read_text(encoding="utf-8"))["dobras"])
        chaves = [(j, n) for j in jogos for n in (1, 2)]
        _CTX["chaves"] = chaves
        _CTX["eventos"] = [_eventos(j, n) for j, n in chaves]
        _CTX["curvas"] = [[padronizar(para_1s(np.load(caminho_oof(raiz, m, configs[m]["sigma"], j, n)), m))
                           for m in nomes] for j, n in chaves]
        grade = grade_pesos(len(nomes))
        print(f"{len(chaves)} tempos, {len(grade)} combinações de pesos × {len(PERCENTIS) * len(DS)} pontos", flush=True)
        with Pool(12) as pool:
            linhas = [linha for bloco in pool.map(_avaliar_pesos, grade) for linha in bloco]
        escolhida = max(linhas, key=lambda l: (l["f1"], -l["alertas"]))
        with (saida / "calibracao_combinacao.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*linhas[0], "selecionado"])
            writer.writeheader()
            writer.writerows(dict(l, selecionado=l is escolhida) for l in linhas)
        config = dict(modelos=nomes, sigmas={m: configs[m]["sigma"] for m in nomes}, **{
            k: escolhida[k] for k in ("pesos", "percentil", "d", "f1", "alertas")})
        (saida / "config_combinacao.json").write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n",
                                                      encoding="utf-8")
        melhor_sozinho = max((l for l in linhas if max(l["pesos"]) == 1.0), key=lambda l: l["f1"])
        print("melhor modelo sozinho:", json.dumps(melhor_sozinho), flush=True)
        print("combinação escolhida:", json.dumps(config, ensure_ascii=False), flush=True)
        return

    config = json.loads((saida / "config_combinacao.json").read_text(encoding="utf-8"))
    if config["modelos"] != nomes:
        sys.exit("Os modelos pedidos não são os da combinação congelada.")
    destino = saida / "teste_combinacao"
    destino.mkdir(parents=True, exist_ok=True)
    resumo = sha256()
    for arquivo in [Path("outputs/checkpoint-3/divisao.json"), saida / "config_combinacao.json",
                    *(saida / f"config_{m}.json" for m in nomes)]:
        resumo.update(arquivo.name.encode())
        resumo.update(arquivo.read_bytes())
    trava = destino / "trava.json"
    if trava.is_file() and json.loads(trava.read_text(encoding="utf-8"))["hash"] != resumo.hexdigest():
        sys.exit("A configuração mudou depois da avaliação no teste; o teste não é reaberto.")
    if not trava.is_file():
        trava.write_text(json.dumps(dict(hash=resumo.hexdigest(), data=datetime.now().isoformat(timespec="seconds"),
                                         nota=NOTA), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    jogos = divisao["teste"]
    chaves = [(j, n) for j in jogos for n in (1, 2)]
    eventos = [_eventos(j, n) for j, n in chaves]
    brutas = {m: _curvas_teste(m, config["sigmas"][m], jogos, raiz) for m in nomes}
    curvas = [[padronizar(para_1s(brutas[m][c], m)) for m in nomes] for c in chaves]
    linhas = []
    gb = nomes.index("classico")
    um = [0.0] * len(nomes)
    um[gb] = 1.0
    cfg_gb = configs["classico"]
    # o gradient boosting no passo de 0,5 s original, como no CP3, define o nº de alertas de referência
    from cp3.conjunto import PASSO_S as PASSO_CP3
    prev_gb = [(j, n, ev, picos(suavizar(brutas["classico"][(j, n)], PASSO_CP3), PASSO_CP3, cfg_gb["percentil"], cfg_gb["d"]))
               for (j, n), ev in zip(chaves, eventos)]
    k_gb = {(j, n): len(a) for j, n, _, a in prev_gb}
    linhas.append(dict(_linha("classico", "melhor F1 (escolhido no treino)", prev_gb), nota=NOTA))
    for m in nomes:
        if m == "classico":
            continue
        cfg = configs[m]
        prev = [(j, n, ev, picos(suavizar(brutas[m][(j, n)], PASSO), PASSO, cfg["percentil"], cfg["d"]))
                for (j, n), ev in zip(chaves, eventos)]
        linhas.append(dict(_linha(m, "melhor F1 (escolhido no treino)", prev), nota=NOTA))
    linhas.append(dict(_linha("combinação", "melhor F1 (escolhido no treino)",
                              _previsoes(chaves, eventos, curvas, config["pesos"], config["percentil"], config["d"])),
                       nota=NOTA))
    linhas.append(dict(_linha("combinação", "mesmo nº de alertas do GB",
                              _previsoes(chaves, eventos, curvas, config["pesos"], None, config["d"], k_gb)), nota=NOTA))
    campos = list(dict.fromkeys(c for l in linhas for c in l))
    with (destino / "metricas.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas)
    for l in linhas:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in l.items() if k != "nota"},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
