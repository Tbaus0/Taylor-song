"""Composes chords and a syllable-timed vocal melody for a generated song."""
from .lyrics_model import syllables

MAJOR = [0, 2, 4, 5, 7, 9, 11]
KEY_NAMES = {57: "A", 59: "B", 60: "C", 62: "D", 64: "E"}

# chord progressions per section type, as scale degrees (1-based)
PROGRESSIONS = {
    "verse": [6, 4, 1, 5],
    "chorus": [1, 5, 6, 4],
    "bridge": [4, 5],
}


def _degree_to_midi(deg, key_root):
    return key_root + MAJOR[deg % 7] + 12 * (deg // 7)


def _chord_degree_indices(chord_degree):
    """Scale-degree indices (0-based) of the chord's root, third and fifth."""
    root = chord_degree - 1
    return [root, root + 2, root + 4]


def _line_melody(words, chord_degree, prev_deg, rng):
    """Pick one scale-degree note per word: chord tones on strong spots,
    stepwise motion elsewhere."""
    chord_idxs = _chord_degree_indices(chord_degree)
    notes = []
    deg = prev_deg
    for i in range(len(words)):
        if i == 0 or rng.random() < 0.45:
            # snap to the chord tone closest to where the melody currently sits
            candidates = []
            for base in chord_idxs:
                for octave in (-7, 0, 7):
                    candidates.append(base + octave)
            deg = min(candidates, key=lambda c: abs(c - deg))
        else:
            deg = deg + rng.choice([-2, -1, -1, 0, 1, 1, 2])
        deg = max(0, min(14, deg))
        notes.append(deg)
    return notes


def compose(song, bpm, rng, key_root=None):
    if key_root is None:
        key_root = rng.choice(list(KEY_NAMES))
    beat = 60.0 / bpm
    bar = 4 * beat

    events = []   # vocal notes: {word, midi, t, dur}
    bars = []     # chord bars: {t, dur, chord_midis, root_midi}
    t = 0.0

    def add_bar(chord_degree):
        nonlocal t
        root = _degree_to_midi(chord_degree - 1, key_root)
        chord = [_degree_to_midi(d, key_root) for d in _chord_degree_indices(chord_degree)]
        bars.append({"t": t, "dur": bar, "chord_midis": chord, "root_midi": root})
        t += bar

    # intro: two instrumental bars
    intro_prog = PROGRESSIONS["chorus"]
    for deg in intro_prog[:2]:
        add_bar(deg)

    chorus_melody_cache = {}
    prev_deg = 7  # start the melody around the upper tonic

    for label, kind, lines in song["sections"]:
        prog = PROGRESSIONS[kind]
        for li, words in enumerate(lines):
            chord_degree = prog[li % len(prog)]
            bar_start = t
            add_bar(chord_degree)

            if kind == "chorus" and li in chorus_melody_cache:
                notes = chorus_melody_cache[li]
            else:
                notes = _line_melody(words, chord_degree, prev_deg, rng)
                if kind == "chorus":
                    chorus_melody_cache[li] = notes
            prev_deg = notes[-1]

            syls = [syllables(w) for w in words]
            total_syl = sum(syls)
            sing_beats = 3.6  # leave a breath at the end of each bar
            wt = bar_start
            for word, note_deg, s in zip(words, notes, syls):
                dur = sing_beats * beat * (s / total_syl)
                events.append({
                    "word": word,
                    "midi": _degree_to_midi(note_deg, key_root),
                    "t": wt,
                    "dur": dur * 0.92,
                })
                wt += dur

    # outro: plagal cadence, two bars
    for deg in (4, 1):
        add_bar(deg)

    return {
        "events": events,
        "bars": bars,
        "beat": beat,
        "total": t + 1.5,  # room for the reverb tail
        "key_name": KEY_NAMES[key_root],
    }
