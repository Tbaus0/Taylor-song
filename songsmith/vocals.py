"""Turns the vocal melody into sung audio: renders each word with the Windows
TTS voice, then pitch-shifts and time-stretches it onto its melody note."""
import hashlib
import math
from pathlib import Path

import numpy as np

from .audio import (SR, estimate_f0, fade_env, fit_to_length, note_to_freq,
                    ola_stretch, pitch_shift, read_wav, reverb, to_sr,
                    trim_silence)


def _cache_path(cache_dir, word):
    digest = hashlib.md5(word.encode("utf-8")).hexdigest()[:16]
    return Path(cache_dir) / f"{digest}.wav"


def _render_missing_words(words, cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [w for w in words if not _cache_path(cache_dir, w).exists()]
    if not missing:
        return
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty("rate", 130)
    for w in missing:
        engine.save_to_file(w, str(_cache_path(cache_dir, w)))
    engine.runAndWait()
    try:
        engine.stop()
    except Exception:
        pass


def _load_word_bank(words, cache_dir):
    bank = {}
    for w in words:
        path = _cache_path(cache_dir, w)
        if not path.exists():
            continue
        sr, x = read_wav(path)
        x = to_sr(x, sr)
        x = trim_silence(x)
        peak = float(np.max(np.abs(x))) if len(x) else 0.0
        if peak < 1e-5:
            continue
        x = x * (0.5 / peak)
        bank[w] = (x, estimate_f0(x, SR))
    return bank


def render_vocals(events, n_samples, cache_dir):
    unique_words = sorted({e["word"] for e in events})
    _render_missing_words(unique_words, cache_dir)
    bank = _load_word_bank(unique_words, cache_dir)
    if not bank:
        raise SystemExit("TTS produced no usable word audio - cannot sing.")

    voiced = [f0 for _, f0 in bank.values() if f0 > 0]
    f0_med = float(np.median(voiced)) if voiced else 140.0

    # transpose the whole melody by octaves so it sits in the TTS voice's range
    melody_med = float(np.median([note_to_freq(e["midi"]) for e in events]))
    octave_shift = round(math.log2(f0_med / melody_med))

    track = np.zeros(n_samples)
    for e in events:
        if e["word"] not in bank:
            continue
        x, f0 = bank[e["word"]]
        target = note_to_freq(e["midi"]) * (2.0 ** octave_shift)
        base = f0 if f0 > 0 else f0_med
        ratio = min(2.2, max(0.5, target / base))
        y = pitch_shift(x, ratio)

        want = max(1, int(e["dur"] * SR))
        factor = want / max(1, len(y))
        y = ola_stretch(y, min(3.5, max(0.3, factor)))
        y = fit_to_length(y, want)
        y *= fade_env(len(y))

        start = int(e["t"] * SR)
        end = min(n_samples, start + len(y))
        if end > start:
            track[start:end] += y[:end - start]

    wet = reverb(track, amount=0.45)
    return wet[:n_samples]
