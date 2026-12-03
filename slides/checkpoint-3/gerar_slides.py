"""Gera slides/checkpoint-3/Signal-FC-Checkpoint-3.pptx no visual do Checkpoint 2.

Os números saem dos CSVs de outputs/, então basta rodar de novo quando houver resultado novo:

    PYTHONPATH=<pasta com python-pptx> python3 slides/checkpoint-3/gerar_slides.py

O python-pptx não está no .venv (que não tem lxml); instale-o num diretório à parte com
`pip install --target <pasta> python-pptx`. A capa (com o logo) vem do .pptx do CP2.
"""

import csv
import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

RAIZ = Path(__file__).resolve().parents[2]
MODELO = RAIZ / "slides/checkpoint-2/Signal-FC-Checkpoint-2.pptx"
SAIDA = RAIZ / "slides/checkpoint-3/Signal-FC-Checkpoint-3.pptx"
CP3_TESTE = RAIZ / "outputs/checkpoint-3/teste/metricas.csv"
PRE_TESTE = RAIZ / "outputs/pretreinados/treino393/teste/metricas.csv"
PRE_TESTE_COMB = RAIZ / "outputs/pretreinados/treino393/teste_combinacao/metricas.csv"
PRE_CV = RAIZ / "outputs/pretreinados/treino393"

# Paleta do CP2
ESCURO, PAINEL, LIMA = "0A0F1E", "151B2E", "C8F135"
CLARO_TXT, CLARO_SUAVE, CLARO_NUM = "EEF1F7", "C4CAD8", "9DA8BE"
FUNDO_CLARO, VERDE, TXT_SUAVE = "EDF0F5", "15763B", "35415C"
BRANCO, CAB_CLARA, BORDA_CLARA, DESTAQUE = "FFFFFF", "DDE4EF", "CBD3DF", "DCF0D6"
CAB_ESCURA, BORDA_ESCURA = "22283A", "37425A"

X0, LARGURA = 0.89, 11.57


# ---------- números ----------

def _ler(caminho):
    with open(caminho, newline="") as f:
        return list(csv.DictReader(f))


def _linha(linhas, metodo, ponto):
    for r in linhas:
        if (r["metodo"] == metodo or r["metodo"].startswith(metodo + " (")) and r["ponto"].startswith(ponto):
            return r
    raise KeyError(f"{metodo} / {ponto}")


def milhar(n):
    return f"{int(round(float(n))):,}".replace(",", ".")


def pct(x):
    return f"{100 * float(x):.1f}%".replace(".", ",")


def f1(x):
    return f"{float(x):.3f}".replace(".", ",")


def numeros():
    cp3 = _ler(CP3_TESTE)
    pre = _ler(PRE_TESTE_COMB)  # 3ª abertura: GB retreinado, WavLM e Whisper na mesma rodada
    panns = _linha(_ler(PRE_TESTE), "cabeca_panns", "melhor F1")
    teste = [
        ("Regra de volume e tom (CP1)", _linha(cp3, "vol+bonus tom", "cp2")),
        ("Fusão com o Wav2vec (CP2)", _linha(cp3, "fusao", "cp2")),
        ("CNN 2D", _linha(cp3, "cnn2d", "f1")),
        ("TCN 1D", _linha(cp3, "tcn", "f1")),
        ("Gradient boosting", _linha(cp3, "classico", "f1")),
        ("PANNs + cabeça", panns),
        ("WavLM + cabeça", _linha(pre, "cabeca_wavlm", "melhor F1")),
        ("Whisper + cabeça", _linha(pre, "cabeca_whisper_large", "melhor F1")),
    ]
    gb, wh = _linha(pre, "classico", "melhor F1"), _linha(pre, "cabeca_whisper_large", "melhor F1")
    classes = []
    for nome, chave in [("Gols", "gol"), ("Finalizações no alvo", "finalizacao no alvo"),
                        ("Finalizações para fora", "finalizacao para fora"), ("Pênaltis", "penalti"),
                        ("Expulsões", "expulsao")]:
        n = int(gb[f"n_{chave}"])
        acertos = [round(float(r[f"recall_{chave}"]) * n) for r in (gb, wh)]
        classes.append((nome, n, *acertos))

    def cv(nome):
        r = _linha(_ler(PRE_CV / f"resumo_{nome}.csv"), f"cabeca_{nome}", "melhor F1")
        return r

    oof = [
        ("Whisper, média das 32 camadas", cv("whisper_large")),
        ("Metas auxiliares por tipo de lance", cv("whisper_large_aux")),
        ("Junto com os atributos do CP3", cv("whisper_large+cp3")),
        ("3 sementes (média das cabeças)", cv("whisper_large_s3")),
        ("Camadas em 4 blocos de 8", cv("whisper_large_g4")),
        ("4 blocos + 3 sementes", cv("whisper_large_g4_s3")),
    ]
    gb_oof = _linha(_ler(PRE_CV / "resumo_whisper_large_g4_s3.csv"), "gradient boosting", "melhor F1")
    encoders = [
        ("Whisper (fala)", cv("whisper_large")),
        ("Dasheng (sons em geral)", cv("dasheng")),
        ("emotion2vec (emoção na fala)", cv("emotion2vec")),
        ("Whisper + Dasheng", cv("whisper_large+dasheng")),
        ("Whisper + emotion2vec", cv("whisper_large+emotion2vec")),
    ]
    return teste, classes, oof, gb_oof, encoders, int(_linha(cp3, "classico", "f1")["anotados"])


# ---------- desenho ----------

def _fundo(slide, cor):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor.from_string(cor)


def texto(slide, x, y, w, h, conteudo, tam, cor, negrito=False, alinhar=PP_ALIGN.LEFT, ancora=MSO_ANCHOR.TOP):
    caixa = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = caixa.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = ancora
    for i, linha in enumerate(conteudo.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = alinhar
        r = p.add_run()
        r.text = linha
        r.font.name, r.font.size, r.font.bold = "Arial", Pt(tam), negrito
        r.font.color.rgb = RGBColor.from_string(cor)
    return caixa


def painel(slide, x, y, w, h, cor):
    forma = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    forma.adjustments[0] = 0.05
    forma.fill.solid()
    forma.fill.fore_color.rgb = RGBColor.from_string(cor)
    forma.line.fill.background()
    forma.shadow.inherit = False
    return forma


class Deck:
    def __init__(self):
        self.prs = Presentation(MODELO)
        lista = self.prs.slides._sldIdLst
        for sld in list(lista)[1:]:  # mantém só a capa do CP2
            self.prs.part.drop_rel(sld.rId)
            lista.remove(sld)
        self.n = 1

    def capa(self, data):
        capa = self.prs.slides[0]
        for forma in capa.shapes:
            if forma.has_text_frame and forma.text_frame.text.startswith("Checkpoint"):
                forma.text_frame.paragraphs[0].runs[0].text = data

    def slide(self, escuro, rotulo, titulo):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[5])  # Blank
        self.n += 1
        _fundo(s, ESCURO if escuro else FUNDO_CLARO)
        texto(s, X0, 0.88, 11.54, 0.26, rotulo.upper(), 13, LIMA if escuro else VERDE, True)
        if titulo:
            texto(s, X0, 1.21, 11.67, 0.83, titulo, 35, CLARO_TXT if escuro else ESCURO, True)
        texto(s, 12.08, 6.88, 0.38, 0.26, str(self.n), 12, CLARO_NUM if escuro else TXT_SUAVE)
        s.escuro = escuro
        return s

    def tabela(self, s, x, y, larguras, linhas, alt=0.5, tam=17, destaques=(), negritos=()):
        """linhas[0] é o cabeçalho; destaques/negritos são índices de linha."""
        escuro = s.escuro
        forma = s.shapes.add_table(len(linhas), len(larguras), Inches(x), Inches(y),
                                   Inches(sum(larguras)), Inches(alt * len(linhas)))
        tab = forma.table
        tblPr = tab._tbl.tblPr
        for atrib in ("firstRow", "bandRow"):
            tblPr.set(atrib, "0")
        estilo = tblPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}tableStyleId")
        if estilo is not None:
            tblPr.remove(estilo)
        for j, w in enumerate(larguras):
            tab.columns[j].width = Inches(w)
        for i, linha in enumerate(linhas):
            tab.rows[i].height = Inches(alt)
            for j, valor in enumerate(linha):
                cel = tab.cell(i, j)
                if escuro:
                    fundo, cor = (CAB_ESCURA if i == 0 else PAINEL), CLARO_TXT
                else:
                    fundo = CAB_CLARA if i == 0 else (DESTAQUE if i in destaques else BRANCO)
                    cor = ESCURO
                cel.fill.solid()
                cel.fill.fore_color.rgb = RGBColor.from_string(fundo)
                cel.margin_left, cel.margin_right = Inches(0.11), Inches(0.07)
                cel.margin_top, cel.margin_bottom = Inches(0.05), Inches(0.04)
                cel.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cel.text_frame
                tf.text = ""
                r = tf.paragraphs[0].add_run()
                r.text = str(valor)
                r.font.name, r.font.size = "Arial", Pt(tam)
                r.font.bold = i == 0 or i in negritos or (not escuro and i in destaques)
                r.font.color.rgb = RGBColor.from_string(cor)
                _bordas(cel, BORDA_ESCURA if escuro else BORDA_CLARA)
        return tab

    def salvar(self):
        self.prs.save(SAIDA)


def _bordas(cel, cor):
    from pptx.oxml.ns import qn
    from lxml import etree

    tcPr = cel._tc.get_or_add_tcPr()
    for lado in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        antigo = tcPr.find(qn(lado))
        if antigo is not None:
            tcPr.remove(antigo)
        ln = etree.SubElement(tcPr, qn(lado), w="8890")
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val=cor)
    # o esquema pede as bordas antes do preenchimento
    for filho in list(tcPr):
        if filho.tag in (qn("a:solidFill"), qn("a:noFill")):
            tcPr.remove(filho)
            tcPr.append(filho)


# ---------- conteúdo ----------


# A história vai "de trás pra frente": primeiro o resultado final (com mais tempo), depois o CP3, o CP2 e o
# CP1, e por fim os objetivos propostos e a comparação com a literatura citada na Introdução.

def cartao_numero(s, x, y, w, numero, rotulo, escuro_cartao):
    painel(s, x, y, w, 1.75, ESCURO if escuro_cartao else PAINEL)
    texto(s, x + 0.28, y + 0.22, w - 0.5, 0.8, numero, 42, LIMA, True)
    texto(s, x + 0.28, y + 1.08, w - 0.5, 0.45, rotulo, 19, CLARO_TXT, True)


def montar():
    teste, classes, oof, gb_oof, encoders, anotados = numeros()
    d = Deck()
    d.capa("Checkpoint 3 e apresentação final · 04/12/2026")
    por_nome = dict(teste)
    whisper, gb = por_nome["Whisper + cabeça"], por_nome["Gradient boosting"]
    fusao, regra = por_nome["Fusão com o Wav2vec (CP2)"], por_nome["Regra de volume e tom (CP1)"]

    # ===== 1. resultado final =====
    s = d.slide(True, "Resultado final · 100 jogos de teste", "Quase 2 de cada 3 alertas são lances reais")
    for k, (num, rot) in enumerate([(pct(whisper["precisao"]), "precisão"), (pct(whisper["revocacao"]), "recall"),
                                    (f1(whisper["f1"]), "F1")]):
        cartao_numero(s, X0 + k * 3.92, 2.3, 3.73, num, rot, False)
    texto(s, X0, 4.45, LARGURA, 0.5, "Whisper large-v3 congelado + uma cabeça temporal treinada por nós.", 22,
          CLARO_TXT, True)
    texto(s, X0, 5.1, LARGURA, 1.0,
          f"Nos mesmos 100 jogos, a fusão do CP2 tinha {pct(fusao['precisao'])} de precisão e F1 de {f1(fusao['f1'])}. "
          f"São {milhar(anotados)} lances: gols, pênaltis, finalizações e expulsões.", 18, CLARO_SUAVE)

    tempo = _ler(PRE_CV / "tempo_assistido.csv")
    jogo = next(r for r in tempo if r["metodo"] == "jogo inteiro")
    usado = next(r for r in tempo if "configuração do teste" in r["metodo"])
    sorteio = next(r for r in tempo if r["metodo"].startswith("sorteio"))
    limiares = sorted((r for r in tempo if r["metodo"].startswith("Whisper")), key=lambda r: float(r["minutos_por_jogo"]))
    minutos = lambda r: f"{float(r['minutos_por_jogo']):.0f} min"
    s = d.slide(False, "Para quem assiste · 393 jogos de treino",
                f"De {minutos(jogo)} de jogo para {minutos(usado)} de cortes")
    painel(s, X0, 2.2, 5.72, 1.75, BRANCO)
    texto(s, 1.15, 2.38, 5.18, 0.74, minutos(jogo), 40, VERDE, True)
    texto(s, 1.17, 3.15, 5.15, 0.6, "Sem o modelo: o jogo inteiro, para achar todos os lances.", 17, TXT_SUAVE)
    painel(s, 6.74, 2.2, 5.72, 1.75, ESCURO)
    texto(s, 7.00, 2.38, 5.18, 0.74, minutos(usado), 40, LIMA, True)
    texto(s, 7.01, 3.15, 5.15, 0.6, f"Com o modelo: cortes de 30 s com {pct(usado['revocacao'])} dos lances "
          f"e {pct(usado['recall_gol'])} dos gols.", 17, CLARO_SUAVE)
    linhas = [("Cortes por jogo", "Lances achados", "Gols achados", "Alertas que são lances")]
    for r in limiares:
        linhas.append((minutos(r), pct(r["revocacao"]), pct(r["recall_gol"]), pct(r["precisao"])))
    d.tabela(s, X0, 4.2, [2.9, 2.9, 2.9, 2.87], linhas, alt=0.36, tam=14,
             negritos=(1 + limiares.index(usado),))
    texto(s, X0, 6.2, LARGURA, 0.6,
          f"Sorteando {minutos(sorteio)} de cortes, acharíamos {pct(sorteio['revocacao'])} dos lances e "
          f"{pct(sorteio['recall_gol'])} dos gols. Em negrito, o limiar usado no teste; os outros só mudam o corte.",
          14, TXT_SUAVE)

    s = d.slide(False, "Como funciona o modelo final", "Encoder pronto, cabeça treinada por nós")
    passos = [("Áudio", "Trilha da transmissão, mono, 16 kHz"),
              ("Encoder", "Whisper congelado: um vetor por segundo"),
              ("Cabeça", "Convolução + transformer sobre 120 s"),
              ("Alertas", "Picos da nota por segundo")]
    for k, (tit, desc) in enumerate(passos):
        x = X0 + k * 2.94
        painel(s, x, 2.3, 2.75, 1.95, ESCURO if k in (1, 2) else BRANCO)
        texto(s, x + 0.22, 2.5, 2.35, 0.3, f"PASSO {k + 1}", 13, LIMA if k in (1, 2) else VERDE, True)
        texto(s, x + 0.22, 2.85, 2.35, 0.45, tit, 22, CLARO_TXT if k in (1, 2) else ESCURO, True)
        texto(s, x + 0.22, 3.38, 2.35, 0.8, desc, 15, CLARO_SUAVE if k in (1, 2) else TXT_SUAVE)
    texto(s, X0, 4.6, LARGURA, 0.5, "Só a cabeça é treinada: o alvo sobe perto de cada lance anotado.", 21, ESCURO, True)
    texto(s, X0, 5.25, LARGURA, 1.0,
          "Testamos três encoders: PANNs (sons em geral), WavLM (fala) e Whisper (fala, só o encoder).\n"
          "Limiar, suavização e distância entre alertas foram escolhidos só nos jogos de treino.", 17, TXT_SUAVE)

    s = d.slide(False, "Divisão · 493 partidas do SoccerNet-v2", "Treino e teste em jogos separados")
    painel(s, X0, 2.26, 5.72, 2.12, BRANCO)
    texto(s, 1.15, 2.49, 5.18, 0.74, "393", 42, VERDE, True)
    texto(s, 1.17, 3.25, 5.15, 0.49, "jogos de treino", 24, ESCURO, True)
    texto(s, 1.18, 3.83, 5.10, 0.40, "Validação cruzada em 5 dobras, por jogo.", 17, TXT_SUAVE)
    painel(s, 6.74, 2.26, 5.72, 2.12, ESCURO)
    texto(s, 7.00, 2.49, 5.18, 0.74, "100", 42, LIMA, True)
    texto(s, 7.01, 3.25, 5.15, 0.49, "jogos de teste", 24, CLARO_TXT, True)
    texto(s, 7.03, 3.83, 5.10, 0.40, f"{milhar(anotados)} lances anotados.", 17, CLARO_SUAVE)
    texto(s, X0, 4.89, 11.54, 0.62, "Um acerto por lance, até 15 s da anotação", 25, ESCURO, True)
    texto(s, X0, 5.62, 11.53, 0.9,
          "Todos os métodos, do CP1 ao final, foram medidos nos mesmos 100 jogos de teste.", 18, TXT_SUAVE)

    s = d.slide(False, "Resultados no teste · 100 jogos", "Cada etapa subiu o F1 no mesmo teste")
    linhas = [("Método", "Alertas", "Acertos", "Precisão", "Recall", "F1")]
    for nome, r in teste:
        linhas.append((nome, milhar(r["alertas"]), milhar(r["acertos"]), pct(r["precisao"]),
                       pct(r["revocacao"]), f1(r["f1"])))
    d.tabela(s, X0, 2.15, [4.17, 1.48, 1.48, 1.48, 1.48, 1.48], linhas, alt=0.42, tam=15,
             destaques=(len(linhas) - 1,))
    texto(s, X0, 6.05, LARGURA, 0.7,
          "Tudo foi escolhido só no treino. O teste foi aberto mais de uma vez nesta comparação "
          "(uma no CP3 e duas para os pré-treinados), sempre com a configuração já fixada.", 14, TXT_SUAVE)

    s = d.slide(False, "Teste · por tipo de lance", "O ganho veio das finalizações")
    linhas = [("Tipo de lance", "Gradient boosting", "Whisper + cabeça")]
    for nome, n, a_gb, a_wh in classes:
        linhas.append((nome, f"{milhar(a_gb)} de {milhar(n)}", f"{milhar(a_wh)} de {milhar(n)}"))
    d.tabela(s, X0, 2.25, [4.77, 3.4, 3.4], linhas, alt=0.5, tam=18, destaques=(2, 3))
    fin = sum(c[3] - c[2] for c in classes[1:3])
    gol = classes[0][3] - classes[0][2]
    texto(s, X0, 5.4, LARGURA, 0.5,
          f"O Whisper acha {fin} finalizações a mais e {abs(gol)} gols a menos.", 19, ESCURO, True)
    texto(s, X0, 5.95, LARGURA, 0.7, "Gradient boosting retreinado nas mesmas dobras e avaliado junto com o Whisper. "
          "Pênaltis e expulsões são poucos no teste.", 15, TXT_SUAVE)

    s = d.slide(True, "Por que os gols caíram", "Gol e finalização no alvo chegam juntos")
    painel(s, X0, 2.35, LARGURA, 1.7, PAINEL)
    texto(s, 1.19, 2.6, 10.9, 0.3, "NOS 393 JOGOS DE TREINO", 13, LIMA, True)
    texto(s, 1.19, 3.0, 10.9, 0.9, "1.171 dos 1.284 gols têm uma finalização no alvo até 2 s antes.",
          26, CLARO_TXT, True)
    texto(s, X0, 4.5, LARGURA, 0.5, "Cada alerta só vale para um lance.", 22, CLARO_SUAVE)
    texto(s, X0, 5.15, LARGURA, 0.9, "Quando o alerta fica com a finalização, o gol conta como perdido, "
          "mesmo que o momento certo tenha sido encontrado.", 19, CLARO_SUAVE)

    s = d.slide(True, "Depois do teste · só nos jogos de treino", "Ajustes na cabeça do Whisper")
    linhas = [("Variação", "Precisão", "Recall", "F1")]
    for nome, r in oof:
        linhas.append((nome, pct(r["precisao"]), pct(r["revocacao"]), f1(r["f1"])))
    d.tabela(s, X0, 2.2, [6.37, 1.73, 1.73, 1.74], linhas, alt=0.47, tam=16, negritos=(len(linhas) - 1,))
    texto(s, X0, 5.75, LARGURA, 0.8,
          f"Validação cruzada nos 393 jogos de treino (gradient boosting: {f1(gb_oof['f1'])}). "
          "A melhor variação não foi medida no teste.", 16, CLARO_SUAVE)

    s = d.slide(True, "Depois do teste · outros encoders, só no treino", "Um encoder de sons em geral empata")
    linhas = [("Encoder (média das camadas, 1 semente)", "Precisão", "Recall", "Gols", "F1")]
    for nome, r in encoders:
        linhas.append((nome, pct(r["precisao"]), pct(r["revocacao"]), pct(r["recall_gol"]), f1(r["f1"])))
    d.tabela(s, X0, 2.2, [5.77, 1.45, 1.45, 1.45, 1.45], linhas, alt=0.47, tam=16, negritos=(2,))
    texto(s, X0, 5.2, LARGURA, 0.5, "O Dasheng acha mais gols; a emoção na voz sozinha não basta.", 19, CLARO_TXT, True)
    texto(s, X0, 5.8, LARGURA, 0.8,
          "Mesma cabeça e mesmas dobras do Whisper. Juntar dois encoders não ganhou de cada um sozinho. "
          "Paramos aqui: nenhum passou de 0,620, e o teste não foi aberto de novo.", 16, CLARO_SUAVE)

    # ===== 2. antes: CP3, CP2, CP1 =====
    s = d.slide(False, "Antes · Checkpoint 3 · modelos treinados do zero", "Só com o áudio, sem modelos prontos")
    linhas = [("Modelo", "O que ele recebe", "F1 no teste")]
    for nome, entrada in [("Gradient boosting", "235 medidas de timbre e volume, e quanto o som mudou em relação "
                                                "aos 30 s anteriores e aos 10 s seguintes"),
                          ("TCN 1D", "O espectrograma resumido a cada passo"),
                          ("CNN 2D", "Uma imagem do espectrograma de 20 s")]:
        linhas.append((nome, entrada, f1(por_nome[nome]["f1"])))
    d.tabela(s, X0, 2.3, [2.9, 6.97, 1.7], linhas, alt=0.62, tam=16, destaques=(1,))
    texto(s, X0, 5.15, LARGURA, 0.5, "As medidas prontas venceram as redes treinadas do zero.", 20, ESCURO, True)
    texto(s, X0, 5.75, LARGURA, 0.8, "As medidas que mais pesam no gradient boosting comparam o som de agora com o "
          "dos segundos em volta: o modelo olha a reação, não um instante isolado.", 16, TXT_SUAVE)

    s = d.slide(True, "Antes · Checkpoint 2 · 395 jogos da divisão anterior", "Volume, tom e emoção na voz")
    d.tabela(s, X0, 2.3, [5.17, 1.6, 1.6, 1.6, 1.6], [
        ("Método", "Alertas", "Precisão", "Recall", "F1"),
        ("Regra de volume e tom", "10.990", "29,2%", "31,8%", "0,305"),
        ("Wav2vec de emoção sozinho", "13.562", "31,7%", "42,4%", "0,363"),
        ("Fusão da regra com o Wav2vec", "21.054", "26,3%", "54,6%", "0,355"),
    ], alt=0.55, tam=17)
    texto(s, X0, 4.85, LARGURA, 0.5, "A fusão achava mais lances, mas 3 de cada 4 alertas eram falsos.", 21,
          CLARO_TXT, True)
    texto(s, X0, 5.5, LARGURA, 0.8, "O Wav2vec, ajustado para emoção na fala, já era um modelo pré-treinado. "
          "Os parâmetros foram escolhidos em 98 jogos de ajuste.", 17, CLARO_SUAVE)

    s = d.slide(False, "Antes · Checkpoint 1 · 12 jogos, só gols", "Uma regra sobre o volume e o tom")
    painel(s, X0, 2.26, 5.72, 2.12, BRANCO)
    texto(s, 1.15, 2.49, 5.18, 0.74, "36 de 55", 42, VERDE, True)
    texto(s, 1.17, 3.25, 5.15, 0.49, "gols encontrados", 24, ESCURO, True)
    texto(s, 1.18, 3.83, 5.10, 0.40, "Recall de 61% e 74% nos dois lotes.", 17, TXT_SUAVE)
    painel(s, 6.74, 2.26, 5.72, 2.12, ESCURO)
    texto(s, 7.00, 2.49, 5.18, 0.74, "226", 42, LIMA, True)
    texto(s, 7.01, 3.25, 5.15, 0.49, "alertas", 24, CLARO_TXT, True)
    texto(s, 7.03, 3.83, 5.10, 0.40, "Precisão de 19% e 13% nos dois lotes.", 17, CLARO_SUAVE)
    texto(s, X0, 4.89, 11.54, 0.62, "A meta passou a ser reduzir os alarmes falsos", 25, ESCURO, True)
    texto(s, X0, 5.62, 11.53, 0.9, "Filtro na faixa da voz, volume (RMS), tom (pYIN) e duração mínima de 2 s. "
          f"No teste final, a mesma regra faz F1 de {f1(regra['f1'])} nas 5 classes.", 17, TXT_SUAVE)

    # ===== 3. objetivos e literatura =====
    s = d.slide(False, "Objetivos da proposta", "O que propusemos e o que alcançamos")
    d.tabela(s, X0, 2.1, [4.1, 5.57, 1.9], [
        ("Objetivo inicial", "Resultado", "Situação"),
        ("Achar os lances pelo áudio", f"{pct(whisper['revocacao'])} dos lances, com {pct(whisper['precisao'])} "
                                       "de precisão no teste", "Alcançado"),
        ("Reduzir os alarmes falsos", f"Precisão de {pct(fusao['precisao'])} (CP2) para {pct(whisper['precisao'])}",
         "Alcançado"),
        ("Subir de nível só se o F1 subir", f"Regra {f1(regra['f1'])} → gradient boosting {f1(gb['f1'])} → "
                                            f"PANNs {f1(por_nome['PANNs + cabeça']['f1'])} → Whisper {f1(whisper['f1'])}",
         "Alcançado"),
        ("Transformer com fine-tuning", "Encoders usados congelados; só a cabeça foi treinada", "Parcial"),
        ("Cortes automáticos dos lances", "Cortes de 30 s em volta de cada alerta", "Alcançado"),
        ("Testar em outra transmissão", "Não fizemos o teste com a CazéTV", "Não feito"),
    ], alt=0.56, tam=14, destaques=(1, 2, 3, 5))
    texto(s, X0, 6.15, LARGURA, 0.5, "Objetivos da prévia de 06/11.", 14, TXT_SUAVE)

    s = d.slide(True, "Comparação com a literatura", "Medidas diferentes, mesma direção")
    d.tabela(s, X0, 2.05, [3.35, 3.6, 4.62], [
        ("Trabalho", "Dados e medida", "Resultado"),
        ("Xiong et al. (2003)", "1 jogo de futebol · trechos de torcida", "22 de 54 trechos achados; 15% dos "
                                                                            "alertas corretos"),
        ("Vanderplaetse e Dupont (2020)", "SoccerNet, 3 classes · mAP médio, 5–60 s",
         "Só áudio 31,0% · só vídeo 50,2% · juntos 56,0%"),
        ("Giancola e Ghanem (2021)", "SoccerNet-v2, 17 classes · mAP médio", "53,4% só com vídeo"),
        ("Este trabalho", f"SoccerNet-v2, 100 jogos, 5 classes · ±15 s",
         f"Só áudio: precisão {pct(whisper['precisao'])}, recall {pct(whisper['revocacao'])}"),
    ], alt=0.68, tam=14, negritos=(4,))
    texto(s, X0, 5.65, LARGURA, 0.9,
          "Os números não se comparam diretamente: classes, medida e tolerância mudam de um trabalho para outro. "
          "Xiong et al. chamam de precisão o que aqui chamamos de recall.", 15, CLARO_SUAVE)

    s = d.slide(True, "O que a literatura indicava", "O que confirmamos")
    pontos = [("A reação sonora marca o lance", "Xiong et al. (2003) usaram a torcida. Aqui, até a regra de volume "
                                                "acha a maioria dos gols."),
              ("O áudio é melhor para gols", "Em Vanderplaetse e Dupont (2020), o áudio rende mais em gols do que "
                                             "em cartões. Aqui, as expulsões são as mais difíceis."),
              ("Encoders grandes ajudam mais", "O PANNs (Kong et al., 2020), menor, quase empata com o gradient "
                                               "boosting. Whisper, de fala, e Dasheng, de sons gerais, ficam à frente.")]
    for k, (tit, desc) in enumerate(pontos):
        x = X0 + k * 3.92
        painel(s, x, 2.3, 3.73, 3.3, PAINEL)
        texto(s, x + 0.28, 2.55, 3.2, 0.9, tit, 21, LIMA, True)
        texto(s, x + 0.28, 3.55, 3.2, 1.9, desc, 16, CLARO_SUAVE)
    texto(s, X0, 5.95, LARGURA, 0.6, "Ainda não comparamos com o vídeo no mesmo protocolo.", 17, CLARO_SUAVE)

    s = d.slide(True, "Conclusão", None)
    painel(s, X0, 1.46, LARGURA, 1.49, PAINEL)
    texto(s, 1.18, 1.83, 10.96, 0.79, "Encoders pré-treinados grandes acharam mais lances.", 29, LIMA, True)
    texto(s, X0, 3.64, 5.69, 0.46, "O que mudou", 22, CLARO_TXT, True)
    texto(s, X0, 4.24, 5.54, 1.4,
          f"No mesmo teste, o F1 subiu de {f1(regra['f1'])} (CP1) e {f1(fusao['f1'])} (CP2) para "
          f"{f1(gb['f1'])} (CP3) e {f1(whisper['f1'])} com o Whisper.", 19, CLARO_SUAVE)
    texto(s, 6.74, 3.64, 5.69, 0.46, "Limites", 22, CLARO_TXT, True)
    texto(s, 6.74, 4.24, 5.54, 1.4, "Gols colados em finalizações, poucos pênaltis e expulsões, e nenhum teste "
          "fora do SoccerNet.", 19, CLARO_SUAVE)
    texto(s, X0, 6.17, LARGURA, 0.51, "Próximos passos · fine-tuning do encoder e teste em outra transmissão.", 17,
          CLARO_SUAVE)

    s = d.slide(False, "Referências", None)
    referencias = [
        "DELIÈGE, A. et al. SoccerNet-v2: a dataset and benchmarks for holistic understanding of broadcast soccer "
        "videos. CVPR Workshops, 2021.",
        "GIANCOLA, S.; GHANEM, B. Temporally-aware feature pooling for action spotting in soccer broadcasts. "
        "CVPR Workshops, 2021.",
        "KONG, Q. et al. PANNs: large-scale pretrained audio neural networks for audio pattern recognition. "
        "IEEE/ACM TASLP, 2020.",
        "MAUCH, M.; DIXON, S. pYIN: a fundamental frequency estimator using probabilistic threshold distributions. "
        "ICASSP, 2014.",
        "RADFORD, A. et al. Robust speech recognition via large-scale weak supervision (Whisper). ICML, 2023.",
        "DINKEL, H. et al. Scaling up masked audio encoder learning for general audio classification (Dasheng). "
        "Interspeech, 2024.",
        "MA, Z. et al. emotion2vec: self-supervised pre-training for speech emotion representation. arXiv, 2023.",
        "CHEN, S. et al. WavLM: large-scale self-supervised pre-training for full stack speech processing. "
        "IEEE JSTSP, 2022.",
        "VANDERPLAETSE, B.; DUPONT, S. Improved soccer action spotting using both audio and video streams. "
        "CVPR Workshops, 2020.",
        "WAGNER, J. et al. Dawn of the transformer era in speech emotion recognition: closing the valence gap. "
        "IEEE TPAMI, 2023.",
        "XIONG, Z. et al. Audio events detection based highlights extraction from baseball, golf and soccer games "
        "in a unified framework. ICME, 2003.",
    ]
    texto(s, X0, 1.25, LARGURA, 5.4, "\n".join(referencias), 13, TXT_SUAVE)
    for p in s.shapes[-1].text_frame.paragraphs:
        p.space_after = Pt(7)

    d.salvar()
    print(f"{SAIDA.relative_to(RAIZ)}: {d.n} slides")


if __name__ == "__main__":
    montar()
