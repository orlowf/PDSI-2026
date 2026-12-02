"""Encoders do Hugging Face congelados (AST e WavLM), reduzidos a um vetor por segundo.

AST: janelas de 10,24 s a cada 5 s; os tokens de patch são promediados na frequência e cada segundo recebe a
média dos patches cujo centro cai nele, somando as janelas que o cobrem.
WavLM: blocos de 20 s com 2 s de margem de cada lado; média das 12 camadas Transformer, depois média por segundo.
"""

import numpy as np
import torch

SR = 16000
AST = "MIT/ast-finetuned-audioset-10-10-0.4593"
WAVLM = "microsoft/wavlm-base-plus"


def _acumular(soma, contagem, segundos, valores):
    """Soma os valores de cada segundo. reduceat em vez de np.add.at, que é ~18× mais lento com 5 120 colunas."""
    validos = (segundos >= 0) & (segundos < len(soma))
    segundos, valores = segundos[validos], valores[validos]
    if not len(segundos):
        return
    ordem = np.argsort(segundos, kind="stable")
    segundos, valores = segundos[ordem], valores[ordem]
    unicos, inicios = np.unique(segundos, return_index=True)
    soma[unicos] += np.add.reduceat(valores, inicios, axis=0)
    contagem[unicos] += np.diff(np.append(inicios, len(segundos)))


def _media(soma, contagem):
    if (contagem == 0).any():
        raise ValueError(f"{int((contagem == 0).sum())} segundos sem embedding.")
    return (soma / contagem[:, None]).astype(np.float16)


class EncoderAST:
    JANELA_S = 10.24
    SALTO_S = 5.0

    def __init__(self, dispositivo="cuda"):
        from transformers import ASTFeatureExtractor, ASTModel

        self.extrator = ASTFeatureExtractor.from_pretrained(AST)
        self.modelo = ASTModel.from_pretrained(AST).to(dispositivo).eval()
        self.dispositivo = dispositivo
        cfg = self.modelo.config
        self.f_dim = (cfg.num_mel_bins - cfg.patch_size) // cfg.frequency_stride + 1
        self.t_dim = (cfg.max_length - cfg.patch_size) // cfg.time_stride + 1
        # centro de cada patch no tempo, em segundos desde o início da janela (quadros de 10 ms)
        self.centros = (np.arange(self.t_dim) * cfg.time_stride + cfg.patch_size / 2) * 0.01

    @torch.no_grad()
    def __call__(self, y, lote=16):
        n = int(len(y) // SR)
        largura = round(self.JANELA_S * SR)
        inicios = np.arange(0, max(1, len(y) - largura // 2), round(self.SALTO_S * SR))
        soma, contagem = np.zeros((n, self.modelo.config.hidden_size)), np.zeros(n)
        for k in range(0, len(inicios), lote):
            grupo = inicios[k:k + lote]
            trechos = [y[i:i + largura] for i in grupo]
            x = self.extrator(trechos, sampling_rate=SR, return_tensors="pt")["input_values"].to(self.dispositivo)
            h = self.modelo(input_values=x).last_hidden_state[:, 2:]  # tira os tokens CLS e de destilação
            h = h.reshape(len(grupo), self.f_dim, self.t_dim, -1).mean(dim=1).float().cpu().numpy()
            for inicio, trecho, valores in zip(grupo, trechos, h):
                uteis = self.centros < len(trecho) / SR  # padding além do fim do tempo não conta
                segundos = np.floor(inicio / SR + self.centros[uteis]).astype(int)
                _acumular(soma, contagem, segundos, valores[uteis])
        return _media(soma, contagem)


WHISPER = {"whisper_small": "openai/whisper-small", "whisper_medium": "openai/whisper-medium",
           "whisper_large": "openai/whisper-large-v3"}


class EncoderWhisper:
    """Só o encoder do Whisper (nada é transcrito). Entrada fixa de 30 s: blocos de 26 s com 2 s de margem.

    Sufixo _gN (ex.: whisper_large_g4): em vez da média de todas as camadas, guarda a média de cada um de N blocos
    consecutivos de camadas, concatenadas (N × d por segundo). A média dos N blocos é o embedding sem sufixo.
    """

    BLOCO_S = 26
    MARGEM_S = 2
    LOTE = 8

    def __init__(self, nome, dispositivo="cuda"):
        from transformers import WhisperFeatureExtractor, WhisperModel

        base, _, grupos = nome.partition("_g")
        self.grupos = int(grupos or 1)
        self.extrator = WhisperFeatureExtractor.from_pretrained(WHISPER[base])
        modelo = WhisperModel.from_pretrained(WHISPER[base], torch_dtype=torch.float16)
        self.encoder = modelo.get_encoder().to(dispositivo).eval()
        del modelo
        self.dispositivo = dispositivo

    @torch.no_grad()
    def __call__(self, y):
        n = int(len(y) // SR)
        soma, contagem = np.zeros((n, self.grupos * self.encoder.config.d_model)), np.zeros(n)
        comecos = list(range(0, n, self.BLOCO_S))
        for k in range(0, len(comecos), self.LOTE):
            grupo = comecos[k:k + self.LOTE]
            inicios = [max(0, (c - self.MARGEM_S) * SR) for c in grupo]
            trechos = [y[a:a + 30 * SR] for a in inicios]
            x = self.extrator(trechos, sampling_rate=SR, return_tensors="pt", device=self.dispositivo)["input_features"]
            saidas = self.encoder(x.to(self.dispositivo, torch.float16), output_hidden_states=True).hidden_states[1:]
            camadas = torch.stack(saidas)  # (camadas, lote, 1500, d): 20 ms por quadro
            blocos = camadas.reshape(self.grupos, -1, *camadas.shape[1:]).float().mean(dim=1)  # (N, lote, 1500, d)
            h = blocos.permute(1, 2, 0, 3).reshape(*blocos.shape[1:3], -1).cpu().numpy()  # (lote, 1500, N × d)
            for c, a, trecho, valores in zip(grupo, inicios, trechos, h):
                tempos = a / SR + (np.arange(len(valores)) + 0.5) * 0.02
                segundos = np.floor(tempos).astype(int)
                dentro = (segundos >= c) & (segundos < c + self.BLOCO_S) & (tempos < (a + len(trecho)) / SR)
                _acumular(soma, contagem, segundos[dentro], valores[dentro])
        return _media(soma, contagem)


class EncoderWavLM:
    BLOCO_S = 20
    MARGEM_S = 2

    def __init__(self, dispositivo="cuda"):
        from transformers import AutoFeatureExtractor, WavLMModel

        self.extrator = AutoFeatureExtractor.from_pretrained(WAVLM)
        self.modelo = WavLMModel.from_pretrained(WAVLM).to(dispositivo).eval()
        self.dispositivo = dispositivo

    @torch.no_grad()
    def __call__(self, y):
        n = int(len(y) // SR)
        soma, contagem = np.zeros((n, self.modelo.config.hidden_size)), np.zeros(n)
        for comeco in range(0, n, self.BLOCO_S):
            a = max(0, (comeco - self.MARGEM_S) * SR)
            b = min(len(y), (comeco + self.BLOCO_S + self.MARGEM_S) * SR)
            x = self.extrator(y[a:b], sampling_rate=SR, return_tensors="pt")["input_values"].to(self.dispositivo)
            saidas = self.modelo(input_values=x, output_hidden_states=True).hidden_states[1:]
            h = torch.stack(saidas).mean(dim=0)[0].float().cpu().numpy()  # (quadros, 768), 20 ms por quadro
            tempos = a / SR + (np.arange(len(h)) + 0.5) * (b - a) / SR / len(h)
            segundos = np.floor(tempos).astype(int)
            dentro = (segundos >= comeco) & (segundos < comeco + self.BLOCO_S)
            _acumular(soma, contagem, segundos[dentro], h[dentro])
        return _media(soma, contagem)
