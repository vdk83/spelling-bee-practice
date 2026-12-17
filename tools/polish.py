"""Audio polish for the built-in voice, so it sounds more like a person recorded with a microphone.

polish(a, sr, level): level 1 = clean-up only; 2 = + warm EQ, softer "s" sounds, gentle compression;
3 = + a small, natural room sound.
"""
import numpy as np
from scipy.signal import fftconvolve, lfilter


def _biquad(kind, f0, sr, gain_db=0.0, q=0.707):
    """RBJ audio-EQ-cookbook filter coefficients."""
    A = 10 ** (gain_db / 40); w0 = 2 * np.pi * f0 / sr; c, s = np.cos(w0), np.sin(w0)
    alpha = s / (2 * q)
    if kind == "hp":
        b = [(1 + c) / 2, -(1 + c), (1 + c) / 2]; a = [1 + alpha, -2 * c, 1 - alpha]
    elif kind == "peak":
        b = [1 + alpha * A, -2 * c, 1 - alpha * A]; a = [1 + alpha / A, -2 * c, 1 - alpha / A]
    elif kind in ("lowshelf", "highshelf"):
        sq = 2 * np.sqrt(A) * alpha; sg = 1 if kind == "lowshelf" else -1
        b = [A * ((A + 1) - sg * (A - 1) * c + sq), sg * 2 * A * ((A - 1) - sg * (A + 1) * c), A * ((A + 1) - sg * (A - 1) * c - sq)]
        a = [(A + 1) + sg * (A - 1) * c + sq, -sg * 2 * ((A - 1) + sg * (A + 1) * c), (A + 1) + sg * (A - 1) * c - sq]
    b, a = np.array(b), np.array(a)
    return b / a[0], a / a[0]


def _eq(x, sr, kind, f0, gain_db=0.0, q=0.707):
    b, a = _biquad(kind, f0, sr, gain_db, q)
    return lfilter(b, a, x)


def _compress(x, sr, threshold_db=-24.0, ratio=2.5, attack=0.005, release=0.08):
    """Gentle compressor: evens out loud and quiet syllables."""
    env = np.sqrt(lfilter([1 - np.exp(-1 / (sr * 0.01))], [1, -np.exp(-1 / (sr * 0.01))], x ** 2) + 1e-12)
    lvl = 20 * np.log10(env)
    gr = np.minimum(0.0, (threshold_db - lvl) * (1 - 1 / ratio))   # gain reduction in dB
    out = np.empty_like(gr); g = 0.0
    ka, kr = np.exp(-1 / (sr * attack)), np.exp(-1 / (sr * release))
    for i, t in enumerate(gr):          # smooth the gain (fast down, slow up)
        k = ka if t < g else kr
        g = k * g + (1 - k) * t; out[i] = g
    return x * 10 ** (out / 20)


def _room(x, sr, wet=0.07, rt=0.22, seed=1):
    """A small, soft room: a few early reflections plus a short, dark decay."""
    rng = np.random.default_rng(seed)
    n = int(sr * rt * 1.5); t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt)
    ir = _eq(ir, sr, "highshelf", 3000, -9)                  # rooms absorb highs
    for d, g in ((0.011, 0.5), (0.017, 0.35), (0.023, 0.25)):  # early reflections
        ir[int(d * sr)] += g * np.abs(ir).max()
    ir[: int(0.004 * sr)] = 0
    ir /= np.sqrt(np.sum(ir ** 2))
    tail = fftconvolve(x, ir)                                 # length len(x) + n - 1
    dry = np.concatenate([x, np.zeros(n - 1)])
    return (1 - wet) * dry + wet * tail * (np.sqrt(np.mean(x ** 2)) / max(1e-9, np.sqrt(np.mean(tail ** 2))))


def polish(a, sr, level=3):
    x = _eq(a.astype(np.float64), sr, "hp", 70)                    # remove rumble
    if level >= 2:
        x = _eq(x, sr, "lowshelf", 220, +2.5)                       # warmth
        x = _eq(x, sr, "peak", 3200, -2.0, q=1.2)                   # less nasal/harsh
        x = _eq(x, sr, "highshelf", 6500, -4.0)                     # softer s/sh/t
        x = _eq(x, sr, "peak", 7500, -3.0, q=2.0)                   # tame metallic hiss
        x = x / max(1e-9, np.abs(x).max())
        x = _compress(x, sr)
    if level >= 3:
        x = _room(x, sr)
    voiced = x[np.abs(x) > 0.02 * np.abs(x).max()]
    rms = np.sqrt(np.mean(voiced ** 2)) if len(voiced) else 1e-6
    x = x * (0.12 / rms)                                            # same loudness for every clip
    x = np.tanh(x / 0.9) * 0.9                                      # soft limiter
    f = int(sr * 0.015)
    x[:f] *= np.linspace(0, 1, f) ** 2; x[-f:] *= np.linspace(1, 0, f) ** 2
    pad = np.zeros(int(sr * 0.1))
    return np.concatenate([pad, x, pad]).astype(np.float32)
