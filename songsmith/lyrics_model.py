"""Word-level Markov chain lyrics model, trained on plain-text lyrics files."""
import json
import re
from collections import Counter
from pathlib import Path

WORD_RE = re.compile(r"[a-z']+")


def tokenize_line(line):
    return WORD_RE.findall(line.lower())


def syllables(word):
    groups = re.findall(r"[aeiouy]+", word)
    n = len(groups)
    if n > 1 and word.endswith("e") and not word.endswith(("le", "ee", "ye", "oe")):
        n -= 1
    return max(1, n)


def rhyme_key(word):
    w = word.strip("'")
    m = re.search(r"[aeiouy]+[^aeiouy']*$", w)
    return m.group(0) if m else w[-2:]


class LyricsModel:
    def __init__(self):
        self.starts = []            # list of (w1, w2) line openers
        self.chain2 = {}            # (w1, w2) -> Counter of next words
        self.chain1 = {}            # w -> Counter of next words
        self.enders = Counter()     # words that ended a line in training
        self.stats = {"lines": 0, "words": 0, "files": 0}

    def train(self, lyrics_dir):
        files = sorted(Path(lyrics_dir).glob("*.txt"))
        if not files:
            raise SystemExit(f"No .txt files found in {lyrics_dir}")
        for f in files:
            text = f.read_text(encoding="utf-8", errors="ignore")
            for raw in text.splitlines():
                words = tokenize_line(raw)
                if len(words) < 2:
                    continue
                self.stats["lines"] += 1
                self.stats["words"] += len(words)
                self.starts.append((words[0], words[1]))
                self.enders[words[-1]] += 1
                for i in range(len(words) - 1):
                    self.chain1.setdefault(words[i], Counter())[words[i + 1]] += 1
                    if i < len(words) - 2:
                        key = (words[i], words[i + 1])
                        self.chain2.setdefault(key, Counter())[words[i + 2]] += 1
            self.stats["files"] += 1
        if not self.starts:
            raise SystemExit("Training files contained no usable lyric lines.")
        return self.stats

    def save(self, path):
        data = {
            "starts": [list(s) for s in self.starts],
            "chain2": {" ".join(k): dict(v) for k, v in self.chain2.items()},
            "chain1": {k: dict(v) for k, v in self.chain1.items()},
            "enders": dict(self.enders),
            "stats": self.stats,
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path):
        path = Path(path)
        if not path.exists():
            raise SystemExit(
                f"No trained model at {path}. Run:  python -m songsmith train"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        m = cls()
        m.starts = [tuple(s) for s in data["starts"]]
        m.chain2 = {tuple(k.split(" ")): Counter(v) for k, v in data["chain2"].items()}
        m.chain1 = {k: Counter(v) for k, v in data["chain1"].items()}
        m.enders = Counter(data.get("enders", {}))
        m.stats = data.get("stats", {})
        return m

    def _weighted_choice(self, counter, rng):
        total = sum(counter.values())
        r = rng.uniform(0, total)
        acc = 0.0
        for word, count in counter.items():
            acc += count
            if r <= acc:
                return word
        return next(iter(counter))

    def _next_word(self, w1, w2, rng):
        c = self.chain2.get((w1, w2))
        if c:
            return self._weighted_choice(c, rng)
        c = self.chain1.get(w2)
        if c:
            return self._weighted_choice(c, rng)
        return None

    def generate_line(self, rng, min_words=4, max_words=8, rhyme_with=None, tries=40):
        """Generate one lyric line (list of words). If rhyme_with is given,
        prefer a line whose last word rhymes with it."""
        best = None
        for _ in range(tries):
            n_target = rng.randint(min_words, max_words)
            words = list(rng.choice(self.starts))
            while len(words) < max_words:
                nxt = self._next_word(words[-2], words[-1], rng)
                if nxt is None:
                    break
                words.append(nxt)
                # once long enough, stop early on a natural line-ending word
                if len(words) >= n_target and self.enders.get(nxt, 0) > 0:
                    break
            # trim back to the last natural ending if we overshot mid-phrase
            if self.enders.get(words[-1], 0) == 0:
                for cut in range(len(words) - 1, min_words - 1, -1):
                    if self.enders.get(words[cut - 1], 0) > 0:
                        words = words[:cut]
                        break
            if len(words) < min_words:
                continue
            ends_naturally = self.enders.get(words[-1], 0) > 0
            if best is None or (ends_naturally and
                                self.enders.get(best[-1], 0) == 0):
                best = words
            if rhyme_with is None and ends_naturally:
                return words
            if rhyme_with is None:
                return words
            last = words[-1]
            if last != rhyme_with and rhyme_key(last) == rhyme_key(rhyme_with):
                return words
        return best or list(rng.choice(self.starts))
