"""
Text -> phonemes -> phoneme trigrams, for the phonetic lyric model (B+).

Each word is looked up in the CMU Pronouncing Dictionary (first pronunciation, stress digits
removed, since a misheard lyric keeps the sounds but not the stress). Words the dictionary lacks
are skipped. Lookup order for a word:
  1. as written, apostrophes kept ("don't");
  2. apostrophe dropped/restored ("dont" -> "don't", "im" -> "i'm");
  3. stretched letters squeezed ("alriiight" -> "alright", "oooo" -> "o").

Trigrams run across word boundaries, because misheard lyrics often split words differently from
the real ones ("osama" vs "oh some a"). Skipped words are simply left out of the phoneme stream.

Usage:
  uv run phonemes.py "Oooo...osama~ I am here on my own~"   # show one conversion
  uv run phonemes.py                                         # coverage over the query lyric spans
"""

import argparse
import re
import sys
from collections import Counter
from functools import lru_cache

import cmudict

WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")
CURLY_APOSTROPHE_RE = re.compile(r"[’‘`]")
STRETCH_RE = re.compile(r"(.)\1{2,}")      # a letter repeated 3+ times
STRESS_RE = re.compile(r"\d")

# Contractions typed without the apostrophe that collide with a different CMU word.
NO_APOSTROPHE = {"im": "i'm"}

CMU: dict[str, list[list[str]]] = cmudict.dict()
# "dont" -> "don't" for apostrophe-free spellings that are not words of their own.
UNAPOSTROPHED = {w.replace("'", ""): w for w in CMU if "'" in w}


def words(text: str) -> list[str]:
    """Lowercased words, straight apostrophes kept inside words ("don't"), digits dropped."""
    return WORD_RE.findall(CURLY_APOSTROPHE_RE.sub("'", text.lower()))


def _lookup(word: str) -> str | None:
    """The dictionary key to use for word, or None."""
    if word in NO_APOSTROPHE:
        return NO_APOSTROPHE[word]
    if word in CMU:
        return word
    if "'" in word and word.replace("'", "") in CMU:
        return word.replace("'", "")
    return UNAPOSTROPHED.get(word)


@lru_cache(maxsize=1_000_000)
def word_phonemes(word: str) -> tuple[tuple[str, ...] | None, str]:
    """(phonemes, how) with how in {"cmu", "squeezed", "unknown"}; phonemes is None when unknown."""
    key = _lookup(word)
    how = "cmu"
    if key is None:
        for squeezed in (STRETCH_RE.sub(r"\1\1", word), STRETCH_RE.sub(r"\1", word)):
            if squeezed != word and (key := _lookup(squeezed)):
                how = "squeezed"
                break
    if key is None:
        return None, "unknown"
    return tuple(STRESS_RE.sub("", p) for p in CMU[key][0]), how


def phonemes(text: str) -> list[str]:
    """The text's phoneme stream, unknown words skipped."""
    return [p for w in words(text) if (ph := word_phonemes(w)[0]) for p in ph]


def trigrams(phones: list[str]) -> list[str]:
    """Overlapping phoneme trigrams as tokens like "D_OW_N"."""
    return ["_".join(phones[i:i + 3]) for i in range(len(phones) - 2)]


def phoneme_trigrams(text: str) -> list[str]:
    return trigrams(phonemes(text))


def coverage(texts) -> Counter:
    """Word counts by lookup outcome (cmu / squeezed / unknown), plus the unknown words themselves."""
    outcome, unknown = Counter(), Counter()
    for text in texts:
        for w in words(text):
            how = word_phonemes(w)[1]
            outcome[how] += 1
            if how == "unknown":
                unknown[w] += 1
    return outcome, unknown


def show(text: str):
    print(text)
    for w in words(text):
        ph, how = word_phonemes(w)
        print(f"  {w:<14} {' '.join(ph) if ph else '-':<24} {how}")
    print("  trigrams:", " ".join(phoneme_trigrams(text)))


def main():
    parser = argparse.ArgumentParser(description="CMU phoneme conversion and trigram tokens.")
    parser.add_argument("text", nargs="?", help="text to convert; omit for query coverage")
    args = parser.parse_args()
    if args.text:
        show(args.text)
        return

    from bm25_baselines import lyric_queries
    queries = {qid: text for qid, text in lyric_queries().items() if text}
    outcome, unknown = coverage(queries.values())
    total = sum(outcome.values())
    print(f"query lyric words: {total} over {len(queries)} queries")
    for how in ("cmu", "squeezed", "unknown"):
        print(f"  {how:<9} {outcome[how]:5}  {outcome[how] / total:6.1%}")
    print("unknown:", ", ".join(f"{w}×{n}" if n > 1 else w for w, n in unknown.most_common()))


if __name__ == "__main__":
    sys.exit(main())
