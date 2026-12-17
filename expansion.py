"""
Query expansion: maps the words people use for genre and era onto what the corpus has (five Genius
tags and a year).

- Genre: TAG_TERMS lists the descriptive terms for each Genius tag ("screamo" under rock, "disco"
  under pop and r&b). A clue's terms are matched longest first ("pop punk" before "pop"), and their tags are pooled.
  A negated clue's tags are penalised instead, and are dropped from the boosted ones.
- Era: each era clue's text is parsed into a year range: explicit years and ranges, decades with
  early/mid/late (ERA_PARTS), "post"/"before" a year, vague terms ("old" → before 2000), and
  relative ones ("recent", "5 years back"), measured from the post's year. All mentions in one
  clue are merged into one span ("80s or early 90s" → 1980–1993); "older" opens its start.

The expanded clues replace the hand-segmented era ranges and genre clues; boost() reads them as
before. `expanded_segments(parts)` can expand only genre or only era, for ablations.

Usage:
  uv run expansion.py                        # print each query's clues and their expansion
"""

import json
import re
from collections.abc import Collection
from datetime import datetime, timezone

from bm25_baselines import QUERIES, SEGMENTS

TAG_TERMS = {
    "rap": ["rap", "hip hop", "hiphop", "trap", "drill", "grime", "boom bap", "gangsta", "mumble",
            "crunk"],
    "pop": ["pop", "electronic", "electro", "electropop", "edm", "dance", "house", "techno", "trance",
            "dubstep", "rave", "club", "eurodance", "synth", "synthpop", "synthwave", "k pop", "kpop",
            "j pop", "bubblegum", "boy band", "girl group", "hyperpop", "disco", "new wave",
            "acoustic", "singer songwriter", "ballad"],
    "rock": ["rock", "metal", "metalcore", "nu metal", "punk", "pop punk", "emo", "screamo",
             "hardcore", "post hardcore", "grunge", "alternative", "alt", "indie", "shoegaze",
             "garage", "psychedelic", "prog", "new wave", "goth", "ska", "surf", "folk", "acoustic",
             "singer songwriter", "ballad"],
    "r&b": ["r&b", "rnb", "r and b", "soul", "neo soul", "funk", "motown", "gospel", "doo wop",
            "new jack swing", "slow jam", "disco", "ballad"],
    "country": ["country", "bluegrass", "americana", "western", "honky tonk", "folk", "acoustic",
                "singer songwriter", "ballad"],
}
GENRE_TAGS: dict[str, set[str]] = {}
for tag, terms in TAG_TERMS.items():
    for term in terms:
        GENRE_TAGS.setdefault(term, set()).add(tag)
GENRE_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(GENRE_TAGS, key=len, reverse=True)) + r")\b")

ERA_PARTS = {None: (0, 9), "early": (0, 3), "mid": (3, 6), "late": (6, 9)}
VAGUE_COUNTS = {"a few": 3, "few": 3, "a couple of": 2, "a couple": 2, "couple of": 2}
RECENT_YEARS = 5
YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d\d)\s*(?:-|–|to)\s*((?:19|20)\d\d)\b")
DECADE_RE = re.compile(r"\b(early|mid|late)?[\s-]*(?:((?:19|20)\d)0|(\d)0)'?s\b")
YEAR_RE = re.compile(r"\b(post|after|since|before|pre|until)?\s*((?:19|20)\d\d)\b")
AGO_RE = re.compile(r"\b(\d+|a few|few|a couple of|a couple|couple of) years? (?:back|ago)\b")
RECENT_RE = re.compile(r"\b(recent|recently|new)\b")
OLD_RE = re.compile(r"\b(old|older|oldie|oldies)\b")


def normalise(text: str) -> str:
    return re.sub(r"[’‘`�]", "'", text.lower()).replace("_", " ")


def genre_tags(text: str) -> set[str]:
    return set().union(*(GENRE_TAGS[m] for m in GENRE_RE.findall(normalise(text).replace("-", " "))))


def expand_genre(clues: list[dict]) -> list[dict]:
    """Genre clues as Genius tag names, negation winning over a boost for the same tag."""
    boosted = set().union(*(genre_tags(g["text"]) for g in clues if not g.get("negated")))
    negated = set().union(*(genre_tags(g["text"]) for g in clues if g.get("negated")))
    return ([{"text": t, "negated": False} for t in sorted(boosted - negated)]
            + [{"text": t, "negated": True} for t in sorted(negated)])


def era_range(text: str, posted: int) -> tuple[int | None, int | None] | None:
    """One year range (either end open) covering every era mention in the text, or None."""
    text = normalise(text)
    spans = []
    for m in YEAR_RANGE_RE.finditer(text):
        spans.append((int(m[1]), int(m[2])))
    text = YEAR_RANGE_RE.sub(" ", text)
    for m in DECADE_RE.finditer(text):
        decade = int(m[2]) * 10 if m[2] else (1900 if int(m[3]) >= 3 else 2000) + int(m[3]) * 10
        first, last = ERA_PARTS[m[1]]
        spans.append((decade + first, decade + last))
    text = DECADE_RE.sub(" ", text)
    for m in YEAR_RE.finditer(text):
        year = int(m[2])
        spans.append({"post": (year, None), "after": (year, None), "since": (year, None),
                      "before": (None, year), "pre": (None, year), "until": (None, year)}.get(m[1], (year, year)))
    for m in AGO_RE.finditer(text):
        year = posted - (int(m[1]) if m[1].isdigit() else VAGUE_COUNTS[m[1]])
        spans.append((year, year))
    if RECENT_RE.search(text):
        spans.append((posted - RECENT_YEARS, posted))
    older = bool(OLD_RE.search(text))
    if not spans:
        return (None, 1999) if older else None
    starts, ends = [s for s, _ in spans], [e for _, e in spans]
    return (None if older or None in starts else min(starts)), (None if None in ends else max(ends))


def expand_era(clues: list[dict], posted: int) -> list[dict]:
    expanded = []
    for e in clues:
        if (span := era_range(e["text"], posted)) is not None and span != (None, None):
            expanded.append({"text": e["text"], "start": span[0], "end": span[1]})
    return expanded


def posted_years() -> dict[str, int]:
    records = map(json.loads, QUERIES.read_text(encoding="utf-8").splitlines())
    return {r["id"]: datetime.fromtimestamp(r["created_utc"], timezone.utc).year for r in records}


def expanded_segments(parts: Collection[str] = ("genre", "era")) -> dict[str, dict]:
    """Each query's hand segments, with the genre and/or era clues replaced by their expansion."""
    posted = posted_years()
    segments = {}
    for r in json.loads(SEGMENTS.read_text(encoding="utf-8")):
        s = dict(r["segments"])
        if "genre" in parts:
            s["genre"] = expand_genre(s["genre"])
        if "era" in parts:
            s["era"] = expand_era(s["era"], posted[r["id"]])
        segments[r["id"]] = s
    return segments


def main():
    hand = {r["id"]: r["segments"] for r in json.loads(SEGMENTS.read_text(encoding="utf-8"))}
    show = lambda clues: ", ".join(("not " if g.get("negated") else "") + g["text"] for g in clues)
    span = lambda e: f"{e['start'] or '…'}–{e['end'] or '…'}"
    for qid, s in expanded_segments().items():
        if hand[qid]["genre"]:
            print(f"{qid:8} genre  {show(hand[qid]['genre'])!r} → {show(s['genre']) or '(none)'}")
        for h in hand[qid]["era"]:
            e = next((e for e in s["era"] if e["text"] == h["text"]), None)
            print(f"{qid:8} era    {h['text']!r}: hand {span(h)}, expanded {span(e) if e else '(none)'}")


if __name__ == "__main__":
    main()
