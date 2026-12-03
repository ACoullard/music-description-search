"""
Ask an LLM for its top-10 songs for each hand-segmented query.

The model only sees the segmented clues, never the answer.
Output is one JSON line per query; re-runs skip ids already in the output file.
Each suggestion carries the corpus id it matches by title and artist, or null.

Usage:
  python llm_rank.py --dry-run               # print the first rendered prompt
  python llm_rank.py                         # all queries
  python llm_rank.py --ids 1hqrw9j 1hqstu9   # a subset

Requires OPENAI_API_KEY in .env (OPENAI_MODEL optional).
"""

import argparse
import csv
import json
import os
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

QUERIES = Path("labels/segmentation_baseline.json")
PROMPT = Path("prompts/llm_rank.md")
OUT = Path("runs/llm_top10.jsonl")
CORPUS = Path("song_data/corpus_400k.csv")
DEFAULT_MODEL = "gpt-5-mini"
K = 10

# Each song's "reason" precedes its title so the model justifies before naming it; rank() discards it.
RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["songs"],
    "properties": {
        "songs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["reason", "title", "artist"],
                "properties": {"reason": {"type": "string"},
                               "title": {"type": "string"},
                               "artist": {"type": "string"}},
            },
        }
    },
}


FEAT_RE = re.compile(r"\s*[(\[]?\b(?:feat\.?|ft\.|featuring)\s.*$", re.I)
PAREN_RE = re.compile(r"[(\[]([^)\]]*)[)\]]")
ARTIST_SEP_RE = re.compile(r"\s*(?:,|&|\+|/|\band\b|\bx\b|\bwith\b|\bvs\.?)\s*", re.I)
MIN_AFFIX = 4


def keys(text: str) -> set[str]:
    """Alphanumeric keys of `text`. Genius drops punctuation and sometimes non-ASCII letters
    ("Cline Dion"), so both the accent-folded and the non-ASCII-dropped forms are kept."""
    text = re.sub(r"^the\s+", "", unicodedata.normalize("NFKC", text).lower().strip())
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    dropped = text.encode("ascii", "ignore").decode()
    return {k for k in (re.sub(r"[^a-z0-9]", "", folded), re.sub(r"[^a-z0-9]", "", dropped)) if k}


def title_keys(title: str) -> set[str]:
    title = FEAT_RE.sub("", title)
    variants = [title, PAREN_RE.sub(" ", title), *PAREN_RE.findall(title)]
    return set().union(*map(keys, variants))


def artist_keys(artist: str) -> set[str]:
    lead = FEAT_RE.sub("", artist)
    return set().union(*map(keys, [artist, lead, *ARTIST_SEP_RE.split(lead)]))


def load_corpus_index(path: Path = CORPUS) -> dict[str, list[tuple]]:
    """Artist key -> [(title keys, id, views)] over the corpus."""
    csv.field_size_limit(2**31 - 1)
    index = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            song = (title_keys(row["title"]), row["id"], int(row["views"] or 0))
            for k in artist_keys(row["artist"]):
                index.setdefault(k, []).append(song)
    return index


def title_distance(llm: set[str], corpus: set[str]) -> int | None:
    """0 for the same title. Otherwise, when one title is a prefix or suffix covering at least
    half of the other (Genius flattens "Orinoco Flow (Sail Away)" into one string), the
    number of extra characters. None when the titles don't match."""
    if llm & corpus:
        return 0
    extras = [len(long_) - len(short)
              for a in llm for b in corpus
              for short, long_ in [sorted((a, b), key=len)]
              if len(short) >= MIN_AFFIX and 2 * len(short) >= len(long_)
              and (long_.startswith(short) or long_.endswith(short))]
    return min(extras, default=None)


def match_song(index: dict, title: str, artist: str) -> str | None:
    """Corpus id of the song by this artist whose title matches most closely, then most viewed."""
    tk = title_keys(title)
    candidates = {song[1]: song for k in artist_keys(artist) for song in index.get(k, ())}
    scored = [(dist, -views, sid) for tks, sid, views in candidates.values()
              if (dist := title_distance(tk, tks)) is not None]
    return min(scored)[2] if scored else None


def with_corpus_ids(index: dict, ranking: list[dict]) -> list[dict]:
    """Adds each suggestion's corpus id. A version missing from the corpus (e.g. an acoustic
    take) falls back to the original, so an id already used higher up becomes null."""
    seen, out = set(), []
    for s in ranking:
        sid = match_song(index, s["title"], s["artist"])
        out.append({**s, "corpus_id": None if sid in seen else sid})
        seen.add(sid)
    return out


def render_prompt(template: str, record: dict) -> str:
    clues = {field: items for field, items in record["segments"].items() if items}
    return template.replace("{{query}}", json.dumps(clues, indent=2, ensure_ascii=False))


def rank(client: OpenAI, model: str, prompt: str) -> list[dict]:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "song_ranking", "strict": True,
                                         "schema": RESPONSE_SCHEMA}},
    )
    songs = json.loads(resp.choices[0].message.content)["songs"]
    return [{"rank": i, "title": s["title"], "artist": s["artist"]} for i, s in enumerate(songs[:K], 1)]


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line}


def main():
    parser = argparse.ArgumentParser(description="LLM top-10 song suggestions per segmented query.")
    parser.add_argument("--ids", nargs="+", help="only these query ids")
    parser.add_argument("--model", help=f"overrides OPENAI_MODEL (default {DEFAULT_MODEL})")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--dry-run", action="store_true", help="print the first prompt and exit")
    args = parser.parse_args()

    load_dotenv()
    model = args.model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
    template = PROMPT.read_text(encoding="utf-8")
    records = json.loads(QUERIES.read_text(encoding="utf-8"))
    if args.ids:
        records = [r for r in records if r["id"] in set(args.ids)]

    if args.dry_run:
        print(render_prompt(template, records[0]))
        return

    skip = done_ids(args.out)
    todo = [r for r in records if r["id"] not in skip]
    print(f"{len(todo)} queries to run with {model} ({len(records) - len(todo)} already in {args.out})")

    client = OpenAI()
    index = load_corpus_index()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        for r in todo:
            try:
                ranking = with_corpus_ids(index, rank(client, model, render_prompt(template, r)))
            except Exception as e:
                print(f"  {r['id']}: failed ({e})", file=sys.stderr)
                continue
            if len(ranking) < K:
                print(f"  {r['id']}: only {len(ranking)} songs returned", file=sys.stderr)
            f.write(json.dumps({"id": r["id"], "model": model,
                                "run_utc": datetime.now(timezone.utc).isoformat(),
                                "ranking": ranking}, ensure_ascii=False) + "\n")
            f.flush()
            matched = sum(s["corpus_id"] is not None for s in ranking)
            print(f"  {r['id']}: {ranking[0]['title']} - {ranking[0]['artist']} ... ({matched} in corpus)")


if __name__ == "__main__":
    main()
