"""
Query expansion: maps the words people use for genre and era onto what the corpus has (five Genius
tags and a year).

- Genre: TAG_TERMS lists the descriptive terms for each Genius tag. A term is listed under every tag
  that carries at least 20% of the corpus songs by well-known artists of that style ("folk" under
  rock and pop, "gospel" under pop and r&b). A clue's terms are matched longest first ("pop punk"
  before "pop"), and their tags are pooled. A negated clue's tags are penalised instead, and are
  dropped from the boosted ones. Styles with no lyrics or no tag of their own (classical,
  instrumental, soundtrack, ambient) are left out.
- Era: each era clue's text is parsed into a year range: years and ranges ("2012-14"), decades with
  early/mid/late ("early-mid 2000s", "70/80s", "the eighties"), "before"/"after" a year or decade,
  vague terms ("old" → before 2000, "oldies" → before 1980), and relative ones ("recent", "five
  years ago", "the last few years"), measured from the post's year. All mentions in one clue are
  merged into one span ("80s or early 90s" → 1980–1993); "or older" opens its start, "no older
  than" its end.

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
    "rap": ["rap", "rapper", "rapping", "hip hop", "hiphop", "trap", "drill", "grime", "boom bap",
            "gangsta", "mumble", "crunk", "phonk", "emo rap", "cloud rap", "lofi", "lo fi", "dubstep",
            "trip hop", "dancehall", "reggaeton", "latin"],
    "pop": ["pop", "electronic", "electronica", "electro", "electropop", "edm", "dance", "house",
            "techno", "trance", "hardstyle", "eurobeat", "eurodance", "dubstep", "drum and bass",
            "dnb", "jungle", "trip hop", "rave", "club", "synth", "synthpop", "synthwave", "vaporwave",
            "nightcore", "k pop", "kpop", "j pop", "jpop", "bubblegum", "boy band", "girl group",
            "hyperpop", "disco", "funk", "funky", "new wave", "dream pop", "soft rock", "power ballad",
            "acoustic", "singer songwriter", "folk", "surf", "garage", "ska", "doo wop", "jazz",
            "swing", "big band", "blues", "gospel", "christian", "worship", "reggae", "dancehall",
            "reggaeton", "latin", "lofi", "lo fi"],
    "rock": ["rock", "metal", "metalcore", "nu metal", "punk", "pop punk", "emo", "screamo",
             "hardcore", "post hardcore", "grunge", "alternative", "alt", "indie", "shoegaze",
             "dream pop", "garage", "surf", "psychedelic", "prog", "progressive", "goth", "gothic",
             "industrial", "ska", "new wave", "soft rock", "power ballad", "acoustic",
             "singer songwriter", "folk", "americana", "bluegrass", "rockabilly", "drum and bass",
             "dnb", "jungle", "trip hop", "disco", "funk", "funky", "blues", "reggae", "christian",
             "worship"],
    "r&b": ["r&b", "rnb", "r and b", "soul", "neo soul", "motown", "new jack swing", "slow jam",
            "funk", "funky", "disco", "gospel", "blues", "jazz", "swing", "big band", "reggae"],
    "country": ["country", "bluegrass", "americana", "western", "honky tonk", "outlaw", "rockabilly"],
}
GENRE_TAGS: dict[str, set[str]] = {}
for tag, terms in TAG_TERMS.items():
    for term in terms:
        GENRE_TAGS.setdefault(term, set()).add(tag)
GENRE_RE = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(GENRE_TAGS, key=len, reverse=True)) + r")\b")

ERA_PARTS = {"early": (0, 3), "mid": (3, 6), "late": (6, 9)}
SPELLED_DECADES = {"fifties": "50s", "sixties": "60s", "seventies": "70s", "eighties": "80s",
                   "nineties": "90s", "noughties": "00s"}
COUNTS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
          "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20,
          "a couple of": 2, "a couple": 2, "couple of": 2, "couple": 2, "a few": 3, "few": 3,
          "several": 5}
RECENT_YEARS = 5
OLD_END, OLDIES_END = 1999, 1979
BEFORE, AFTER, SINCE = ("before", "pre", "until"), ("after", "post"), ("since",)
COUNT = r"(\d+|" + "|".join(sorted(COUNTS, key=len, reverse=True)) + r")"
PREFIX = r"(?:(before|pre|until|after|post|since)[\s-]*(?:the\s+)?)?"
SPELLED_RE = re.compile(r"\b(" + "|".join(SPELLED_DECADES) + r")\b")
DECADE_PAIR_RE = re.compile(r"\b((?:19|20)?\d0)\s*([/-])\s*(?='?(?:19|20)?\d0'?s\b)")
YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d\d)\s*(?:-|–|to)\s*((?:19|20)?\d\d)\b")
DECADE_RE = re.compile(PREFIX + r"\b(early|mid|late)?(?:\s*[-/]\s*(early|mid|late))?[\s-]*'?"
                       r"(?:((?:19|20)\d)0|(\d)0)'?s\b")
YEAR_RE = re.compile(PREFIX + r"\b((?:19|20)\d\d)\b")
AGO_RE = re.compile(rf"\b{COUNT}(?:\s*(?:-|to)\s*{COUNT})?\s*\+?\s*years? (?:back|ago)\b")
LAST_RE = re.compile(rf"\b(?:last|past)\s+{COUNT}\s+years\b")
THIS_YEAR_RE = re.compile(r"\b(this|last|past) year\b")
RECENT_RE = re.compile(r"\b(recent|recently|new|newer|newish)\b")
NO_OLDER_RE = re.compile(r"\b(?:not|no) older than\b|\bor newer\b")
OLD_RE = re.compile(r"\b(old|older|oldie|oldies)\b")


def normalise(text: str) -> str:
    return re.sub(r"[’‘`\ufffd]", "'", text.lower()).replace("_", " ")


def genre_tags(text: str) -> set[str]:
    return set().union(*(GENRE_TAGS[m] for m in GENRE_RE.findall(normalise(text).replace("-", " "))))


def expand_genre(clues: list[dict]) -> list[dict]:
    """Genre clues as Genius tag names, negation winning over a boost for the same tag."""
    boosted = set().union(*(genre_tags(g["text"]) for g in clues if not g.get("negated")))
    negated = set().union(*(genre_tags(g["text"]) for g in clues if g.get("negated")))
    return ([{"text": t, "negated": False} for t in sorted(boosted - negated)]
            + [{"text": t, "negated": True} for t in sorted(negated)])


def count(word: str) -> int:
    return int(word) if word.isdigit() else COUNTS[word]


def bounded(prefix: str | None, start: int, end: int) -> tuple[int | None, int | None]:
    if prefix in BEFORE:
        return None, start - 1
    if prefix in AFTER:
        return end + 1, None
    if prefix in SINCE:
        return start, None
    return start, end


def era_range(text: str, posted: int) -> tuple[int | None, int | None] | None:
    """One year range (either end open) covering every era mention in the text, or None."""
    text = SPELLED_RE.sub(lambda m: SPELLED_DECADES[m[1]], normalise(text))
    text = DECADE_PAIR_RE.sub(r"\1s \2 ", text)
    spans = []
    for m in YEAR_RANGE_RE.finditer(text):
        start = int(m[1])
        end = int(m[2]) if len(m[2]) == 4 else start // 100 * 100 + int(m[2])
        spans.append((start, end))
    text = YEAR_RANGE_RE.sub(" ", text)
    for m in DECADE_RE.finditer(text):
        decade = int(m[4]) * 10 if m[4] else (1900 if int(m[5]) >= 3 else 2000) + int(m[5]) * 10
        first = ERA_PARTS[m[2]][0] if m[2] else 0
        last = ERA_PARTS[m[3] or m[2]][1] if m[2] else 9
        spans.append(bounded(m[1], decade + first, decade + last))
    text = DECADE_RE.sub(" ", text)
    for m in YEAR_RE.finditer(text):
        year = int(m[2])
        spans.append(bounded(m[1], year, year) if m[1] not in AFTER else (year, None))
    for m in AGO_RE.finditer(text):
        nearest, furthest = count(m[1]), count(m[2] or m[1])
        spans.append((posted - furthest, posted - nearest))
    for m in LAST_RE.finditer(text):
        spans.append((posted - count(m[1]), posted))
    for m in THIS_YEAR_RE.finditer(text):
        spans.append((posted, posted) if m[1] == "this" else (posted - 1, posted))
    if RECENT_RE.search(text):
        spans.append((posted - RECENT_YEARS, posted))
    newer = bool(NO_OLDER_RE.search(text))
    old = OLD_RE.search(NO_OLDER_RE.sub(" ", text))
    if not spans:
        return (None, OLDIES_END if old[1] == "oldies" else OLD_END) if old else None
    starts, ends = [s for s, _ in spans], [e for _, e in spans]
    return ((None if old or None in starts else min(starts)),
            (None if newer or None in ends else max(ends)))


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
