"""
Calcul des MFCC, étape par étape, en NumPy.
Ces paramètres DOIVENT être identiques sur le STM32 (on les recopiera en C).

Audio 1 s @ 16 kHz (16000 échantillons)
  -> 49 trames de 640 échantillons (40 ms), pas de 320 (20 ms), sans padding
  -> fenêtre de Hann
  -> FFT 1024 points -> 513 énergies
  -> 40 bandes mel (20 Hz - 4000 Hz)
  -> log
  -> DCT -> on garde 10 coefficients
Sortie : (49, 10)
"""
import numpy as np
from scipy.fft import dct

SAMPLE_RATE = 16000
CLIP_LEN    = 16000        # 1 s
FRAME_LEN   = 640          # 40 ms
FRAME_STEP  = 320          # 20 ms
FFT_LEN     = 1024
N_MEL       = 40
N_MFCC      = 10
F_MIN, F_MAX = 20.0, 4000.0
LOG_EPS     = 1e-6

N_FRAMES = (CLIP_LEN - FRAME_LEN) // FRAME_STEP + 1   # = 49
N_BINS   = FFT_LEN // 2 + 1                            # = 513


def hann_window(n=FRAME_LEN):
    """Fenêtre de Hann 'périodique' : w[k] = 0.5 - 0.5 cos(2*pi*k/n)."""
    k = np.arange(n)
    return (0.5 - 0.5 * np.cos(2 * np.pi * k / n)).astype(np.float32)


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank():
    """Matrice (N_BINS, N_MEL) de filtres triangulaires sur l'échelle mel."""
    # N_MEL + 2 points régulièrement espacés en mel (bords inclus)
    mel_pts = np.linspace(hz_to_mel(F_MIN), hz_to_mel(F_MAX), N_MEL + 2)
    hz_pts = mel_to_hz(mel_pts)
    bin_freqs = np.arange(N_BINS) * SAMPLE_RATE / FFT_LEN   # fréquence de chaque case FFT

    fb = np.zeros((N_BINS, N_MEL), dtype=np.float32)
    for m in range(N_MEL):
        left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        rising  = (bin_freqs - left) / (center - left)
        falling = (right - bin_freqs) / (right - center)
        fb[:, m] = np.maximum(0.0, np.minimum(rising, falling))
    return fb


WINDOW = hann_window()
MEL_FB = mel_filterbank()


def mfcc(audio):
    """
    audio : (16000,) int16 ou float
    retour : (49, 10) float32
    """
    x = audio.astype(np.float32)
    if audio.dtype == np.int16:
        x = x / 32768.0                                   # -> [-1, 1]

    # 1. Découpage en trames : (49, 640)
    idx = np.arange(FRAME_LEN)[None, :] + FRAME_STEP * np.arange(N_FRAMES)[:, None]
    frames = x[idx]

    # 2. Fenêtrage
    frames = frames * WINDOW

    # 3. FFT (complète les 640 échantillons par des zéros jusqu'à 1024) -> énergie : (49, 513)
    power = np.abs(np.fft.rfft(frames, n=FFT_LEN)) ** 2

    # 4. Bandes mel : (49, 40)
    mel = power @ MEL_FB

    # 5. Logarithme
    log_mel = np.log(mel + LOG_EPS)

    # 6. DCT-II (normalisation orthonormée), on garde les 10 premiers : (49, 10)
    return dct(log_mel, type=2, axis=-1, norm="ortho")[:, :N_MFCC].astype(np.float32)


def mfcc_batch(audios):
    """(N, 16000) -> (N, 49, 10)"""
    return np.stack([mfcc(a) for a in audios])
