from collections import Counter

import numpy as np
import pytest
import torch

from pretreinados import panns
from pretreinados.cabeca import de_nome, nome_modelo, CONTEXTO, CabecaTemporal, Rede, TempoEmb
from pretreinados.extrair import main as extrair, ordem_treino


def test_janelas_centradas_em_cada_segundo():
    y = np.arange(16000 * 5, dtype=np.float32)
    n, janelas = panns.janelas(y)
    janelas = list(janelas)
    assert n == 5 and all(len(j) == 32000 for j in janelas)
    # a janela do passo 2 cobre [1,5 s, 3,5 s): começa na amostra 24000
    assert janelas[2][0] == 24000 and janelas[2][-1] == 24000 + 31999
    assert janelas[0][:8000].sum() == 0  # zeros antes do início do tempo


def test_cnn14_forma_da_saida():
    torch.manual_seed(0)
    emb, p = panns.Cnn14().eval()(torch.randn(2, 32000))
    assert emb.shape == (2, 2048) and p.shape == (2, 527)


def _tempo(jogo, numero, n=400, eventos=(100.0, 250.0)):
    rng = np.random.default_rng(numero)
    x = rng.normal(size=(n, 16)).astype(np.float16)
    for e in eventos:
        x[int(e):int(e) + 5, 0] += 6  # sinal sintético logo depois do lance
    return TempoEmb(jogo, numero, x, [(e, "Goal") for e in eventos])


def test_cabeca_treina_e_preve_um_valor_por_passo():
    assert Rede(16)(torch.zeros(3, CONTEXTO, 16)).shape == (3, CONTEXTO, 1)
    modelo = CabecaTemporal(dispositivo="cpu", max_epocas=2, passos_por_epoca=3, lote=4, d=32, cabecas=2)
    estado = modelo.treinar([_tempo("a", 1), _tempo("a", 2)], [_tempo("b", 1)], sigma_s=2)
    p = modelo.prever(estado, _tempo("c", 1, n=333))
    assert p.shape == (333,) and np.all((p >= 0) & (p <= 1))
    assert len(modelo.historico) == 2


def test_cabeca_com_auxiliares_e_sementes_preve_so_a_saida_principal(tmp_path):
    modelo = CabecaTemporal(dispositivo="cpu", max_epocas=1, passos_por_epoca=2, lote=4, d=32, cabecas=2,
                            auxiliares=True, sementes=2)
    treino = [_tempo("a", 1), _tempo("a", 2)]
    for t in treino:
        t.todos = [(100.0, "Foul"), (200.0, "Corner"), *t.eventos]
    estado = modelo.treinar(treino, [_tempo("b", 1)], sigma_s=2)
    p = modelo.prever(estado, _tempo("c", 1, n=333))
    assert p.shape == (333,)
    modelo.salvar(estado, tmp_path / "m")
    assert np.allclose(modelo.prever(modelo.carregar(tmp_path / "m", 16), _tempo("c", 1, n=333)), p, atol=1e-6)
    assert de_nome(nome_modelo("whisper_large+cp3", True, 2))[0] == "whisper_large+cp3"


def test_ordem_treino_equilibra_qualquer_prefixo():
    divisao = {"treino": [f"j{i}" for i in range(50)], "dobras": {f"j{i}": i % 5 for i in range(50)}}
    ordem = ordem_treino(divisao)
    assert sorted(ordem) == sorted(divisao["treino"])
    assert set(Counter(divisao["dobras"][j] for j in ordem[:10]).values()) == {2}


@pytest.mark.lento
def test_extrair_recusa_jogo_do_teste():
    from cp3.divisao import ler_divisao

    with pytest.raises(SystemExit, match="teste"):
        extrair(["--jogos", ler_divisao()["teste"][0]])


def test_cabeca_pondera_blocos_de_camadas(tmp_path):
    rede = Rede(4 * 16, d=32, cabecas=2, grupos=4)
    assert rede(torch.zeros(2, CONTEXTO, 64)).shape == (2, CONTEXTO, 1)
    encoder, modelo = de_nome(nome_modelo("whisper_large_g4", ponderar=4, sementes=2))
    assert encoder == "whisper_large_g4" and modelo.arquitetura["grupos"] == 4 and modelo.sementes == 2


def test_bloco_de_camadas_e_uma_fatia_do_embedding(tmp_path, monkeypatch):
    from pretreinados import cabeca, extrair

    x = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 20)
    destino = extrair.caminho_emb("whisper_large_g4", "liga/jogo", 1, tmp_path)
    destino.parent.mkdir(parents=True)
    np.save(destino, x)
    assert np.array_equal(cabeca._emb("whisper_large_g4@2", "liga/jogo", 1, tmp_path), x[:, 10:15])
    assert np.array_equal(cabeca._emb("whisper_large_g4", "liga/jogo", 1, tmp_path), x)
