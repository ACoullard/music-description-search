"""
BM25 baselines, one run file per system:
  raw:    the post title + body as written, over title + artist + lyrics
  lyrics: the hand-segmented lyric spans (with alternatives), over lyrics only;
          queries without lyric clues get an empty ranking

Indexes are built once into indexes/ and reused; pass --rebuild after the corpus changes.

Usage:
  uv run bm25_baselines.py [--depth 100] [--rebuild]
"""

import argparse
import json
import re
from pathlib import Path

import bm25s
import pandas as pd

CORPUS = Path("song_data/corpus_400k.csv")
QUERIES = Path("tot_data/queries_35.jsonl")
SEGMENTS = Path("labels/segmentation_baseline.json")
INDEXES = Path("indexes")
RUNS = Path("runs")
K1, B = 1.2, 0.75

TOKEN_RE = re.compile(r"\w+")
APOSTROPHE_RE = re.compile(r"['’‘`]")


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens, with apostrophes removed so "don't" and "dont" agree.
    No stopword removal"""
    return TOKEN_RE.findall(APOSTROPHE_RE.sub("", text.lower()))


def build_indexes():
    corpus = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    songs = corpus[["id", "title", "artist"]].to_dict("records")
    meta = corpus["title"] + "\n" + corpus["artist"]
    for name, texts in {"raw": meta + "\n" + corpus["lyrics"], "lyrics": corpus["lyrics"]}.items():
        tokenizer = bm25s.tokenization.Tokenizer(splitter=tokenize, stopwords=None, lower=False)
        retriever = bm25s.BM25(method="lucene", k1=K1, b=B)
        retriever.index(tokenizer.tokenize(texts.tolist(), return_as="tuple"))
        retriever.save(INDEXES / name, corpus=songs)
        print(f"indexed {name}: {len(songs):,} songs, {len(retriever.vocab_dict):,} terms")


def raw_queries() -> dict[str, str]:
    records = map(json.loads, QUERIES.read_text(encoding="utf-8").splitlines())
    return {r["id"]: f"{r['title']}\n{r['selftext']}" for r in records}


def lyric_queries() -> dict[str, str]:
    return {r["id"]: "\n".join(text
                               for lyric in r["segments"]["lyrics"]
                               for text in [lyric["text"], *lyric.get("alternatives", [])])
            for r in json.loads(SEGMENTS.read_text(encoding="utf-8"))}


def search(retriever: bm25s.BM25, text: str, depth: int) -> list[tuple[dict, float]]:
    """Top-depth (song, score) pairs, best first; songs sharing no term with the query are dropped."""
    tokens = tokenize(text)
    if not tokens:
        return []
    songs, scores = retriever.retrieve([tokens], k=depth, show_progress=False)
    return [(song, float(score)) for song, score in zip(songs[0], scores[0]) if score > 0]


def write_run(name: str, queries: dict[str, str], depth: int):
    retriever = bm25s.BM25.load(INDEXES / name, load_corpus=True, mmap=True)
    path = RUNS / f"bm25_{name}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for qid, text in queries.items():
            ranking = [{"rank": rank, "corpus_id": song["id"], "title": song["title"],
                        "artist": song["artist"], "score": round(score, 4)}
                       for rank, (song, score) in enumerate(search(retriever, text, depth), 1)]
            f.write(json.dumps({"id": qid, "system": f"bm25_{name}", "ranking": ranking},
                               ensure_ascii=False) + "\n")
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description="BM25 raw-query and lyric-fragment baselines.")
    parser.add_argument("--depth", type=int, default=100, help="results kept per query")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the indexes from the corpus")
    args = parser.parse_args()

    if args.rebuild or not all((INDEXES / name).exists() for name in ("raw", "lyrics")):
        build_indexes()
    RUNS.mkdir(exist_ok=True)
    write_run("raw", raw_queries(), args.depth)
    write_run("lyrics", lyric_queries(), args.depth)


if __name__ == "__main__":
    main()
