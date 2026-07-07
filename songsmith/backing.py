"""Synthesizes the instrumental backing track: chord pad, bass, and drums."""
import numpy as np

from .audio import SR, note_to_freq, fade_env


def _pad_chord(freqs, dur, sr=SR):
    n = int(dur * sr)
    tvec = np.arange(n) / sr
    out = np.zeros(n)
    for f in freqs:
        for h in range(1, 5):
            out += np.sin(2 * np.pi * f * h * tvec) / (h * h)
    out *= fade_env(n, sr, attack=0.03, release=0.15)
    return out * (0.25 / max(1, len(freqs)))


def _bass(freq, dur, sr=SR):
    n = int(dur * sr)
    tvec = np.arange(n) / sr
    out = np.sin(2 * np.pi * freq * tvec) + 0.4 * np.sin(2 * np.pi * freq * 2 * tvec)
    out *= np.exp(-tvec * 2.5)
    return out * 0.5


def _kick(sr=SR):
    n = int(0.09 * sr)
    tvec = np.arange(n) / sr
    freq_sweep = 110 * np.exp(-tvec * 28) + 45
    phase = 2 * np.pi * np.cumsum(freq_sweep) / sr
    return np.sin(phase) * np.exp(-tvec * 22) * 0.9


def _snare(rng, sr=SR):
    n = int(0.12 * sr)
    tvec = np.arange(n) / sr
    noise = rng.standard_normal(n)
    tone = np.sin(2 * np.pi * 190 * tvec)
    return (0.7 * noise + 0.4 * tone) * np.exp(-tvec * 28) * 0.45


def _hat(rng, sr=SR):
    n = int(0.04 * sr)
    tvec = np.arange(n) / sr
    noise = rng.standard_normal(n)
    noise = np.diff(noise, prepend=0.0)  # crude high-pass for a metallic hiss
    return noise * np.exp(-tvec * 60) * 0.25


def _add(track, clip, start_sample):
    end = min(len(track), start_sample + len(clip))
    if end > start_sample >= 0:
        track[start_sample:end] += clip[:end - start_sample]


def render_backing(bars, beat, n_samples, seed=0):
    rng = np.random.default_rng(seed)
    pad_track = np.zeros(n_samples)
    bass_track = np.zeros(n_samples)
    drum_track = np.zeros(n_samples)

    kick, snare, hat = _kick(), _snare(rng), _hat(rng)

    for bar_info in bars:
        start = int(bar_info["t"] * SR)
        chord_freqs = [note_to_freq(m) for m in bar_info["chord_midis"]]
        _add(pad_track, _pad_chord(chord_freqs, bar_info["dur"]), start)

        root_freq = note_to_freq(bar_info["root_midi"] - 12)
        half = bar_info["dur"] / 2
        for offset in (0.0, half):
            _add(bass_track, _bass(root_freq, half), start + int(offset * SR))

        for b in range(4):
            beat_start = start + int(b * beat * SR)
            _add(drum_track, kick if b % 2 == 0 else snare, beat_start)
            _add(drum_track, hat, beat_start)
            _add(drum_track, hat * 0.6, beat_start + int(0.5 * beat * SR))

    return pad_track * 0.55 + bass_track * 0.5 + drum_track * 0.6
