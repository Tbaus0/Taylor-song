# Songsmith

A fun little song generator that **trains on lyrics you give it** and writes
complete original pop songs — printed lyrics plus a sung WAV file with a
synthesized voice, chords, bass, and drums.

It's a toy, not Suno: the lyrics model is a Markov chain (it learns word
patterns from your training files), the melody is composed algorithmically in
a pop chord progression, and the vocals are the Windows text-to-speech voice
pitch-shifted onto the melody. Expect charmingly robotic, occasionally
hilarious results.

## How to use

Everything runs in the `songsmith` conda environment (already set up).

1. **Add training lyrics.** Drop `.txt` files into `training_lyrics/`
   (one lyric line per line of the file; blank lines are fine). Three starter
   files of original pop lyrics are included so it works out of the box.
2. **Train** — double-click `train.bat` (or run `python -m songsmith train`).
   Takes about a second.
3. **Generate** — double-click `make_song.bat` (or `python -m songsmith generate`).
   The finished song lands in `output/` as a `.wav` and matching `.txt`,
   and the lyrics are printed to the screen.

From a terminal you can also do:

```
conda activate songsmith
cd "C:\Users\tobau\Claude Code\songsmith"
python -m songsmith generate --seed 7 --bpm 104
```

`--seed` makes the same song reproducible; `--bpm` sets the tempo
(default is a random 92–116).

## How it works

| Stage | File | What it does |
|---|---|---|
| Lyrics model | `songsmith/lyrics_model.py` | Order-2 word Markov chain trained on your files; learns line openers, word transitions, natural line endings, and attempts rhymes |
| Song structure | `songsmith/structure.py` | Assembles verse 1 / chorus / verse 2 / chorus / bridge / chorus, repeats the hook, titles the song |
| Composer | `songsmith/melody.py` | Picks a key and pop chord progressions (vi–IV–I–V verses, I–V–vi–IV choruses), then writes a syllable-timed melody note per word |
| Band | `songsmith/backing.py` | Synthesizes the chord pad, bass line, kick/snare/hi-hats from scratch with numpy |
| Singer | `songsmith/vocals.py` | Renders each word with the Windows TTS voice, detects its pitch, then pitch-shifts and time-stretches it onto its melody note, plus reverb |

`model.json` is the trained model; `.tts_cache/` holds rendered word audio so
repeat generations are fast. Both are safe to delete (they regenerate).

## Notes

- Retrain any time you add/remove files in `training_lyrics/` — new vocabulary
  won't appear until you do.
- More training lyrics = more coherent lines. A few hundred lines is the sweet
  spot for a corpus this style.
- The singing voice is your system's default TTS voice, deliberately generic —
  this project doesn't clone any real person's voice.
- Personal fun project; don't publish output trained on copyrighted lyrics.
