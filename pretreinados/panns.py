"""PANNs CNN14 16 kHz (Kong et al., 2020) congelado, como extrator de embeddings de 2048 dimensões.

A STFT e o banco mel usam os pesos gravados no próprio checkpoint (torchlibrosa), para reproduzir
exatamente o pré-processamento do treino original sem depender do pacote panns_inference.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PESOS = Path(".cache/pesos/panns/Cnn14_16k.pth")
MD5 = "362fc5ff18f1d6ad2f6d464b45893f2c"  # Zenodo 3987831, Cnn14_16k_mAP=0.438.pth
SR = 16000
N_FFT = 512
HOP = 160
AMIN = 1e-10
DIMENSAO = 2048


class _Bloco(nn.Module):
    def __init__(self, entrada, saida):
        super().__init__()
        self.conv1 = nn.Conv2d(entrada, saida, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(saida, saida, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(saida)
        self.bn2 = nn.BatchNorm2d(saida)

    def forward(self, x, pool):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, pool)


class Cnn14(nn.Module):
    def __init__(self):
        super().__init__()
        self.stft_real = nn.Parameter(torch.zeros(N_FFT // 2 + 1, 1, N_FFT), requires_grad=False)
        self.stft_imag = nn.Parameter(torch.zeros(N_FFT // 2 + 1, 1, N_FFT), requires_grad=False)
        self.melW = nn.Parameter(torch.zeros(N_FFT // 2 + 1, 64), requires_grad=False)
        self.bn0 = nn.BatchNorm2d(64)
        canais = [1, 64, 128, 256, 512, 1024, 2048]
        self.blocos = nn.ModuleList(_Bloco(a, b) for a, b in zip(canais, canais[1:]))
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, 527)

    def logmel(self, onda):
        x = F.pad(onda[:, None], (N_FFT // 2, N_FFT // 2), mode="reflect")
        potencia = F.conv1d(x, self.stft_real, stride=HOP) ** 2 + F.conv1d(x, self.stft_imag, stride=HOP) ** 2
        mel = torch.matmul(potencia.transpose(1, 2), self.melW)  # (lote, quadros, 64)
        return 10 * torch.log10(torch.clamp(mel, min=AMIN))

    def forward(self, onda):
        """onda: (lote, amostras) a 16 kHz → (embedding 2048, probabilidades AudioSet 527)."""
        x = self.logmel(onda)[:, None]  # (lote, 1, quadros, 64)
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i, bloco in enumerate(self.blocos):
            x = bloco(x, (1, 1) if i == len(self.blocos) - 1 else (2, 2))
        x = x.mean(dim=3)
        x = x.max(dim=2).values + x.mean(dim=2)
        embedding = F.relu(self.fc1(x))
        return embedding, torch.sigmoid(self.fc_audioset(embedding))


def _ler_checkpoint(caminho):
    import numpy._core.multiarray as multiarray

    seguros = [(multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
               (multiarray.scalar, "numpy.core.multiarray.scalar"), np.ndarray, np.dtype,
               np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(seguros):
        return torch.load(caminho, map_location="cpu", weights_only=True)["model"]


def carregar(caminho=PESOS, dispositivo="cuda"):
    original = _ler_checkpoint(caminho)
    estado = {}
    for chave, valor in original.items():
        chave = (chave.replace("spectrogram_extractor.stft.conv_real.weight", "stft_real")
                 .replace("spectrogram_extractor.stft.conv_imag.weight", "stft_imag")
                 .replace("logmel_extractor.melW", "melW"))
        if chave.startswith("conv_block"):
            numero, resto = chave[len("conv_block"):].split(".", 1)
            chave = f"blocos.{int(numero) - 1}.{resto}"
        estado[chave] = valor
    modelo = Cnn14()
    modelo.load_state_dict(estado, strict=True)
    return modelo.to(dispositivo).eval()


def janelas(y, passo_s=1.0, janela_s=2.0, sr=SR):
    """Janelas de `janela_s` centradas em (i + 0,5)·passo_s, com zeros além das bordas do tempo."""
    n = int(len(y) / sr // passo_s)
    largura = round(janela_s * sr)
    meia = largura // 2
    preenchido = np.concatenate([np.zeros(meia, np.float32), y.astype(np.float32), np.zeros(largura, np.float32)])
    centros = np.round((np.arange(n) + 0.5) * passo_s * sr).astype(int)
    return n, (preenchido[c:c + largura] for c in centros)


@torch.no_grad()
def embeddings(modelo, y, lote=256, dispositivo="cuda", **opcoes):
    """Um embedding de 2048 dimensões por passo de 1 s (float16), para um tempo de jogo inteiro."""
    n, geradora = janelas(y, **opcoes)
    saida = np.empty((n, DIMENSAO), np.float16)
    buffer, inicio = [], 0
    for janela in geradora:
        buffer.append(janela)
        if len(buffer) == lote:
            saida[inicio:inicio + lote] = _rodar(modelo, buffer, dispositivo)
            inicio += lote
            buffer = []
    if buffer:
        saida[inicio:inicio + len(buffer)] = _rodar(modelo, buffer, dispositivo)
    return saida


def _rodar(modelo, buffer, dispositivo):
    embedding, _ = modelo(torch.from_numpy(np.stack(buffer)).to(dispositivo))
    return embedding.cpu().numpy().astype(np.float16)
