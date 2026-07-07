"""Builds a full song (verses, choruses, bridge) from the trained lyrics model."""


def _stanza(model, rng, n_lines, min_w, max_w):
    lines = []
    for i in range(n_lines):
        rhyme = None
        if i == 3 and len(lines) >= 2:
            rhyme = lines[1][-1]  # ABCB: line 4 rhymes with line 2
        lines.append(model.generate_line(rng, min_w, max_w, rhyme_with=rhyme))
    return lines


def build_song(model, rng):
    chorus = _stanza(model, rng, 4, 4, 7)
    if rng.random() < 0.6:
        chorus[3] = list(chorus[0])  # repeat the hook line
    verse1 = _stanza(model, rng, 4, 5, 9)
    verse2 = _stanza(model, rng, 4, 5, 9)
    bridge = _stanza(model, rng, 2, 4, 7)

    hook = chorus[0]
    title_words = hook[:3] if len(hook) >= 3 else hook
    title = " ".join(w.capitalize() for w in title_words)

    sections = [
        ("Verse 1", "verse", verse1),
        ("Chorus", "chorus", chorus),
        ("Verse 2", "verse", verse2),
        ("Chorus", "chorus", chorus),
        ("Bridge", "bridge", bridge),
        ("Chorus", "chorus", chorus),
    ]
    return {"title": title, "sections": sections}


def song_text(song, bpm=None, key_name=None):
    out = [song["title"].upper()]
    meta = []
    if key_name:
        meta.append(f"Key of {key_name}")
    if bpm:
        meta.append(f"{bpm} BPM")
    if meta:
        out.append("(" + ", ".join(meta) + ")")
    out.append("")
    for label, _, lines in song["sections"]:
        out.append(f"[{label}]")
        for words in lines:
            line = " ".join(words)
            out.append(line[0].upper() + line[1:])
        out.append("")
    return "\n".join(out)
