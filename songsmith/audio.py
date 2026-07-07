"""Shared audio DSP helpers: WAV I/O, pitch estimation, pitch shifting, time stretching."""
import math

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SR = 22050


def note_to_freq(midi):
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


def write_wav(path, x, sr=SR):
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > 1e-9:
        x = x * (0.9 / max(peak, 0.9))
    wavfile.write(str(path), sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def read_wav(path):
    sr, data = wavfile.read(str(path))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        data = data / 32768.0
    elif data.dtype == np.int32:
        data = data / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float64) - 128.0) / 128.0
    return sr, data.astype(np.float64)


def to_sr(x, sr_from, sr_to=SR):
    if sr_from == sr_to:
        return x
    g = math.gcd(int(sr_from), int(sr_to))
    return resample_poly(x, sr_to // g, sr_from // g)


def trim_silence(x, thresh=0.03):
    if len(x) == 0:
        return x
    env = np.abs(x)
    peak = float(env.max())
    if peak < 1e-6:
        return x
    idx = np.where(env > thresh * peak)[0]
    if len(idx) == 0:
        return x
    pad = int(0.005 * SR)
    lo = max(0, idx[0] - pad)
    hi = min(len(x), idx[-1] + pad)
    return x[lo:hi]


def estimate_f0(x, sr, fmin=65, fmax=420):
    """Rough fundamental-frequency estimate via autocorrelation. Returns 0 if unvoiced."""
    if len(x) < int(0.05 * sr):
        return 0.0
    w = min(len(x) // 2, 2048)
    mid = len(x) // 2
    seg = x[mid - w:mid + w].astype(np.float64)
    seg = seg - seg.mean()
    if np.max(np.abs(seg)) < 1e-6:
        return 0.0
    ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
    lag_min = int(sr / fmax)
    lag_max = min(int(sr / fmin), len(ac) - 1)
    if lag_max <= lag_min:
        return 0.0
    lag = lag_min + int(np.argmax(ac[lag_min:lag_max]))
    if ac[lag] < 0.15 * ac[0]:
        return 0.0
    return sr / lag


def pitch_shift(x, ratio):
    """Shift pitch up by `ratio` (also shortens duration by the same factor)."""
    if abs(ratio - 1.0) < 0.01 or len(x) < 32:
        return x
    down = max(1, int(round(1000 * ratio)))
    return resample_poly(x, 1000, down)


def ola_stretch(x, factor, sr=SR):
    """Time-stretch by `factor` (output length = input length * factor) without pitch change."""
    if len(x) < 512 or abs(factor - 1.0) < 0.02:
        return x
    grain = int(0.06 * sr)
    grain -= grain % 2
    hop_out = grain // 2
    hop_in = max(1, int(round(hop_out / factor)))
    n_out = int(len(x) * factor) + grain
    win = np.hanning(grain)
    out = np.zeros(n_out)
    norm = np.zeros(n_out)
    pos_in, pos_out = 0, 0
    while pos_in + grain <= len(x) and pos_out + grain <= n_out:
        out[pos_out:pos_out + grain] += x[pos_in:pos_in + grain] * win
        norm[pos_out:pos_out + grain] += win
        pos_in += hop_in
        pos_out += hop_out
    norm[norm < 1e-6] = 1.0
    y = out / norm
    return y[:max(1, int(len(x) * factor))]


def fit_to_length(x, n):
    """Pad with zeros or truncate with a short fade so len(x) == n."""
    if len(x) >= n:
        y = x[:n].copy()
        fade = min(n, int(0.02 * SR))
        if fade > 1:
            y[-fade:] *= np.linspace(1, 0, fade)
        return y
    return np.concatenate([x, np.zeros(n - len(x))])


def fade_env(n, sr=SR, attack=0.015, release=0.04):
    env = np.ones(n)
    a = min(n // 2, int(attack * sr))
    r = min(n // 2, int(release * sr))
    if a > 0:
        env[:a] = np.linspace(0, 1, a)
    if r > 0:
        env[-r:] *= np.linspace(1, 0, r)
    return env


def reverb(x, sr=SR, amount=0.4):
    taps = ((0.071, 0.50), (0.113, 0.33), (0.167, 0.20), (0.229, 0.12))
    tail = int(0.3 * sr)
    out = np.zeros(len(x) + tail)
    out[:len(x)] += x
    for delay_s, gain in taps:
        d = int(delay_s * sr)
        end = min(len(out), d + len(x))
        out[d:end] += x[:end - d] * gain * amount
    return out
