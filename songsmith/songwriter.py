"""Orchestrates the whole pipeline: lyrics -> melody -> vocals + backing -> WAV."""
import random
import re
from pathlib import Path

import numpy as np

from .audio import SR, write_wav
from .backing import render_backing
from .lyrics_model import LyricsModel
from .melody import compose
from .structure import build_song, song_text
from .vocals import render_vocals

PROJECT_DIR = Path(__file__).resolve().parent.parent
LYRICS_DIR = PROJECT_DIR / "training_lyrics"
MODEL_PATH = PROJECT_DIR / "model.json"
OUTPUT_DIR = PROJECT_DIR / "output"
TTS_CACHE = PROJECT_DIR / ".tts_cache"


def train(lyrics_dir=None):
    model = LyricsModel()
    stats = model.train(lyrics_dir or LYRICS_DIR)
    model.save(MODEL_PATH)
    print(f"Trained on {stats['files']} file(s): "
          f"{stats['lines']} lines, {stats['words']} words.")
    print(f"Model saved to {MODEL_PATH}")


def generate(seed=None, bpm=None):
    rng = random.Random(seed)
    bpm = bpm or rng.randint(92, 116)

    model = LyricsModel.load(MODEL_PATH)
    song = build_song(model, rng)
    comp = compose(song, bpm, rng)

    print(f'Writing "{song["title"]}" '
          f'(key of {comp["key_name"]}, {bpm} BPM, {comp["total"]:.0f}s)...')

    n_samples = int(comp["total"] * SR)
    print("  singing the vocals...")
    vocals = render_vocals(comp["events"], n_samples, TTS_CACHE)
    print("  playing the band...")
    backing = render_backing(comp["bars"], comp["beat"], n_samples,
                             seed=seed if seed is not None else 0)
    mix = vocals * 1.0 + backing

    OUTPUT_DIR.mkdir(exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "_", song["title"].lower()).strip("_") or "song"
    wav_path = OUTPUT_DIR / f"{slug}.wav"
    txt_path = OUTPUT_DIR / f"{slug}.txt"

    write_wav(wav_path, mix)
    text = song_text(song, bpm=bpm, key_name=comp["key_name"])
    txt_path.write_text(text, encoding="utf-8")

    print()
    print(text)
    print(f"Audio:  {wav_path}")
    print(f"Lyrics: {txt_path}")
    return wav_path, txt_path
