"""Encoders congelados da rodada de 02/12: emotion2vec+ large (emoção na fala) e Dasheng 0.6B (áudio geral).

Os dois saem num vetor por segundo, como os demais, em blocos de 20 s com 2 s de margem de cada lado, com
autocast bf16 na GPU (em fp32 a GPU ficava em 98% com ~43 s por jogo só no emotion2vec).

emotion2vec+ large: data2vec treinado para emoção na fala (pacote funasr, instalado sem dependências); a
saída do último bloco, 50 quadros/s e 1024 dimensões. Cada bloco é normalizado (layer norm da onda), como no
modelo original.
Dasheng 0.6B: encoder geral de som, fala e música (272 mil horas), 25 quadros/s e 1280 dimensões. O pacote
dasheng usa o torchaudio só para o espectrograma mel; como não há torchaudio para o torch desta máquina,
_torchaudio_minimo reproduz as duas transformações usadas (MelSpectrogram e AmplitudeToDB).
"""

import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pretreinados.hf_encoders import SR, _acumular, _media

PESOS_E2V = Path(".cache/pesos/emotion2vec/plus_large")
PESOS_DASHENG = Path(".cache/pesos/dasheng/dasheng_06b.pt")


def _por_segundo(y, funcao, d, bloco_s=20, margem_s=2):
    """Aplica `funcao` (onda → quadros × d) em blocos com margem; cada quadro vai para o segundo do seu centro."""
    n = int(len(y) // SR)
    soma, contagem = np.zeros((n, d)), np.zeros(n)
    for comeco in range(0, n, bloco_s):
        a = max(0, (comeco - margem_s) * SR)
        b = min(len(y), (comeco + bloco_s + margem_s) * SR)
        h = funcao(y[a:b])
        tempos = a / SR + (np.arange(len(h)) + 0.5) * (b - a) / SR / len(h)
        segundos = np.floor(tempos).astype(int)
        dentro = (segundos >= comeco) & (segundos < comeco + bloco_s)
        _acumular(soma, contagem, segundos[dentro], h[dentro])
    return _media(soma, contagem)


class EncoderEmotion2vec:
    def __init__(self, dispositivo="cuda"):
        import yaml
        from funasr.models.emotion2vec.model import Emotion2vec

        cfg = yaml.safe_load((PESOS_E2V / "config.yaml").read_text())
        estado = torch.load(PESOS_E2V / "estado.pt", map_location="cpu", weights_only=True)
        self.modelo = Emotion2vec(model_conf=cfg["model_conf"], vocab_size=estado["proj.weight"].shape[0])
        faltando, sobrando = self.modelo.load_state_dict(estado, strict=False)
        faltando = [k for k in faltando if ".decoder." not in k]  # decodificador do pré-treino, não usado aqui
        if faltando or sobrando:
            raise RuntimeError(f"emotion2vec: chaves faltando {faltando[:5]}, sobrando {sobrando[:5]}")
        self.modelo = self.modelo.to(dispositivo).eval()
        self.dispositivo = dispositivo
        self.d = cfg["model_conf"]["embed_dim"]

    @torch.no_grad()
    def _quadros(self, trecho):
        x = torch.from_numpy(np.ascontiguousarray(trecho)).to(self.dispositivo).float()
        x = F.layer_norm(x, x.shape).view(1, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dispositivo == "cuda"):
            h = self.modelo.extract_features(x, padding_mask=None)["x"][0]
        return h.float().cpu().numpy()

    def __call__(self, y):
        return _por_segundo(y, self._quadros, self.d)


def _torchaudio_minimo():
    """Módulo torchaudio.transforms com MelSpectrogram e AmplitudeToDB equivalentes aos do torchaudio."""
    if "torchaudio.transforms" in sys.modules:
        return

    def _hz_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def _fbanks(n_freqs, f_min, f_max, n_mels, sample_rate):  # torchaudio.functional.melscale_fbanks, htk, sem norma
        freqs = torch.linspace(0, sample_rate // 2, n_freqs)
        m_pts = torch.linspace(_hz_mel(f_min), _hz_mel(f_max), n_mels + 2)
        f_pts = 700.0 * (10 ** (m_pts / 2595.0) - 1.0)
        f_diff = f_pts[1:] - f_pts[:-1]
        slopes = f_pts.unsqueeze(0) - freqs.unsqueeze(1)
        down = -slopes[:, :-2] / f_diff[:-1]
        up = slopes[:, 2:] / f_diff[1:]
        return torch.max(torch.zeros(1), torch.min(down, up))

    class Spectrogram(nn.Module):
        def __init__(self, n_fft, win_length, hop_length):
            super().__init__()
            self.n_fft, self.win_length, self.hop_length = n_fft, win_length, hop_length
            self.register_buffer("window", torch.hann_window(win_length))

        def forward(self, x):
            forma = x.shape
            x = x.reshape(-1, forma[-1])
            s = torch.stft(x, self.n_fft, self.hop_length, self.win_length, self.window, center=True,
                           pad_mode="reflect", normalized=False, onesided=True, return_complex=True).abs().pow(2)
            return s.reshape(*forma[:-1], *s.shape[-2:])

    class MelScale(nn.Module):
        def __init__(self, n_mels, sample_rate, f_min, f_max, n_stft):
            super().__init__()
            self.register_buffer("fb", _fbanks(n_stft, f_min, f_max, n_mels, sample_rate))

        def forward(self, s):
            return torch.matmul(s.transpose(-1, -2), self.fb).transpose(-1, -2)

    class MelSpectrogram(nn.Module):
        def __init__(self, sample_rate=16000, n_fft=400, win_length=None, hop_length=None, f_min=0.0, f_max=None,
                     n_mels=128, **_):
            super().__init__()
            win_length = win_length or n_fft
            self.spectrogram = Spectrogram(n_fft, win_length, hop_length or win_length // 2)
            self.mel_scale = MelScale(n_mels, sample_rate, f_min, f_max or sample_rate / 2, n_fft // 2 + 1)

        def forward(self, x):
            return self.mel_scale(self.spectrogram(x))

    class AmplitudeToDB(nn.Module):  # torchaudio.functional.amplitude_to_DB, potência, ref 1
        def __init__(self, stype="power", top_db=None):
            super().__init__()
            self.multiplicador = 10.0 if stype == "power" else 20.0
            self.top_db = top_db

        def forward(self, x):
            x_db = self.multiplicador * torch.log10(torch.clamp(x, min=1e-10))
            if self.top_db is not None:
                forma = x_db.size()
                canais = forma[-3] if x_db.dim() > 2 else 1
                x_db = x_db.reshape(-1, canais, forma[-2], forma[-1])
                x_db = torch.max(x_db, (x_db.amax(dim=(-3, -2, -1)) - self.top_db).view(-1, 1, 1, 1))
                x_db = x_db.reshape(forma)
            return x_db

    transforms = types.ModuleType("torchaudio.transforms")
    transforms.MelSpectrogram, transforms.AmplitudeToDB = MelSpectrogram, AmplitudeToDB
    raiz = types.ModuleType("torchaudio")
    raiz.transforms = transforms
    sys.modules.setdefault("torchaudio", raiz)
    sys.modules["torchaudio.transforms"] = transforms


class EncoderDasheng:
    def __init__(self, dispositivo="cuda"):
        _torchaudio_minimo()
        from dasheng.pretrained.pretrained import Dasheng
        from dasheng.train.models import AudioTransformerMAE_Encoder

        dump = torch.load(PESOS_DASHENG, map_location="cpu", weights_only=True)
        # como dasheng.dasheng_06B → Dasheng.from_pretrained, mas do arquivo local (weights_only)
        modelo = Dasheng(**{**dump["config"], "embed_dim": 1280, "depth": 32, "num_heads": 16})
        # os buffers do mel calculados aqui têm de bater com os do checkpoint (que os carrega por cima)
        for chave, valor in modelo.state_dict().items():
            if chave.startswith("front_end.") and chave in dump["model"]:
                if not torch.allclose(valor.float(), dump["model"][chave].float(), atol=1e-5):
                    raise RuntimeError(f"Dasheng: {chave} difere do torchaudio original")
        modelo.load_state_dict(dump["model"], strict=True)  # o load_state_dict do Dasheng não devolve as chaves
        assert isinstance(modelo, AudioTransformerMAE_Encoder)
        self.modelo = modelo.to(dispositivo).eval()
        self.dispositivo = dispositivo
        self.d = modelo.embed_dim

    @torch.no_grad()
    def _quadros(self, trecho):
        x = torch.from_numpy(np.ascontiguousarray(trecho)).to(self.dispositivo).float().view(1, -1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dispositivo == "cuda"):
            h = self.modelo(x)[0]
        return h.float().cpu().numpy()

    def __call__(self, y):
        return _por_segundo(y, self._quadros, self.d)
