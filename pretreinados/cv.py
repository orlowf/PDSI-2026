"""Validação cruzada por jogo: cabeça temporal sobre embeddings × gradient boosting do CP3, nos mesmos jogos.

Os dois modelos usam a mesma separação por jogo e escolhem σ, percentil e distância de supressão pelo F1
fora da dobra, como no CP3. Saídas em outputs/pretreinados/<experimento>/. Nenhum jogo do teste entra.
"""

import argparse
import csv
import json
from pathlib import Path

from avaliar_alternativas_checkpoint2 import measure

SAIDA = Path("outputs/pretreinados")


def _dobras(jogos, divisao, modo):
    if modo == "divisao":
        return {j: divisao["dobras"][j] for j in jogos}
    if len(jogos) != 5:
        raise SystemExit("--dobras jogo (uma dobra por jogo) só funciona com 5 jogos, o número de dobras do CP3.")
    return {j: i for i, j in enumerate(sorted(jogos))}


def _previsoes(tempos, curvas, passo, escolha, k_por_tempo=None):
    from cp3.posproc import picos, suavizar, top_k

    previsoes = []
    for t, p in zip(tempos, curvas):
        p = suavizar(p, passo)
        alertas = (top_k(p, passo, k_por_tempo[(t.jogo, t.numero)], escolha["d"]) if k_por_tempo
                   else picos(p, passo, escolha["percentil"], escolha["d"]))
        previsoes.append((t.jogo, t.numero, t.eventos, alertas))
    return previsoes


def _linha(metodo, ponto, previsoes):
    metricas, acertos, anotados, _ = measure(previsoes)
    linha = dict(metodo=metodo, ponto=ponto, **{k: metricas[k] for k in
                 ("alertas", "acertos", "anotados", "precisao", "revocacao", "f1")})
    linha["alertas_por_tempo"] = metricas["alertas"] / len(previsoes)
    for familia in sorted(anotados):
        linha[f"recall_{familia}"] = acertos[familia] / anotados[familia] if anotados[familia] else float("nan")
        linha[f"n_{familia}"] = anotados[familia]
    return linha


def main(argv=None):
    import numpy as np

    from cp3.classico import Classico
    from cp3.conjunto import PASSO_S as PASSO_CP3, carregar_tempo
    from cp3.cv import caminho_oof, escolher_operacao as escolher_cp3, rodar_cv
    from cp3.divisao import ler_divisao
    from pretreinados.cabeca import PASSO_S, CabecaTemporal, carregar_tempo_emb, escolher_operacao, nome_modelo
    from pretreinados.extrair import RAIZ, RAIZ_CP3, RAIZ_EMB, emb_pronto

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experimento", required=True)
    parser.add_argument("--encoder", default="panns")
    parser.add_argument("--jogos", nargs="+", help="padrão: todos os jogos de treino com embeddings prontos")
    parser.add_argument("--dobras", choices=("divisao", "jogo"), default="divisao")
    parser.add_argument("--auxiliares", action="store_true", help="alvos auxiliares: classes e demais eventos")
    parser.add_argument("--sementes", type=int, default=1, help="média de N cabeças com sementes diferentes")
    parser.add_argument("--ponderar", type=int, default=1,
                        help="N blocos de camadas na entrada: a cabeça aprende um peso por bloco")
    args = parser.parse_args(argv)

    divisao = ler_divisao()
    jogos = args.jogos or [j for j in divisao["treino"] if all(emb_pronto(e.partition("@")[0], j, t) for e in args.encoder.split("+") if e != "cp3"
                                                        for t in (1, 2))]
    if set(jogos) & set(divisao["teste"]):
        raise SystemExit("Jogos do teste não entram na validação cruzada.")
    dobras = _dobras(jogos, divisao, args.dobras)
    raiz = RAIZ / "cv" / args.experimento
    saida = SAIDA / args.experimento
    saida.mkdir(parents=True, exist_ok=True)
    # jogos.json entra no hash da trava do teste: só é reescrito se os jogos ou as dobras mudarem
    arquivo_jogos = saida / "jogos.json"
    anterior = json.loads(arquivo_jogos.read_text(encoding="utf-8")) if arquivo_jogos.is_file() else {}
    if (anterior.get("dobras"), anterior.get("modo")) != (dobras, args.dobras):
        arquivo_jogos.write_text(json.dumps(dict(dobras=dobras, modo=args.dobras, encoder=args.encoder),
                                            ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(jogos)} jogos, {len(set(dobras.values()))} dobras ({args.dobras})", flush=True)

    tempos_cp3 = [carregar_tempo(j, n, raiz=RAIZ_CP3) for j in jogos for n in (1, 2)]
    rodar_cv("classico", Classico(cache=RAIZ / "classico_atrib"), tempos_cp3, dobras, raiz=raiz)
    escolha_gb = escolher_cp3("classico", tempos_cp3, raiz=raiz, saida=saida)

    nome = nome_modelo(args.encoder, args.auxiliares, args.sementes, args.ponderar)
    tempos_emb = [carregar_tempo_emb(args.encoder, j, n, RAIZ_EMB) for j in jogos for n in (1, 2)]
    rodar_cv(nome, CabecaTemporal(auxiliares=args.auxiliares, sementes=args.sementes, grupos=args.ponderar), tempos_emb, dobras, raiz=raiz)
    escolha_cab = escolher_operacao(nome, tempos_emb, PASSO_S,
                                    lambda s, t: caminho_oof(raiz, nome, s, t.jogo, t.numero), saida)

    curvas_gb = [np.load(caminho_oof(raiz, "classico", escolha_gb["sigma"], t.jogo, t.numero)) for t in tempos_cp3]
    curvas_cab = [np.load(caminho_oof(raiz, nome, escolha_cab["sigma"], t.jogo, t.numero)) for t in tempos_emb]
    prev_gb = _previsoes(tempos_cp3, curvas_gb, PASSO_CP3, escolha_gb)
    prev_cab = _previsoes(tempos_emb, curvas_cab, PASSO_S, escolha_cab)
    k_gb = {(j, n): len(a) for j, n, _, a in prev_gb}
    linhas = [_linha("gradient boosting (CP3)", "melhor F1", prev_gb),
              _linha(nome, "melhor F1", prev_cab),
              _linha(nome, "mesmo nº de alertas do GB", _previsoes(tempos_emb, curvas_cab, PASSO_S, escolha_cab, k_gb))]
    campos = list(dict.fromkeys(c for linha in linhas for c in linha))
    with (saida / f"resumo_{nome.removeprefix('cabeca_')}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=campos)
        writer.writeheader()
        writer.writerows(linhas)
    for linha in linhas:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in linha.items()},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
