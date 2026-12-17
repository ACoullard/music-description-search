"""
Segmented system: BM25 on the hand-segmented lyric spans (the lyric baseline's query and index),
with a hand-set boost for songs matching the stated era or genre, over the whole corpus:

  score = bm25 × (1 + w_era · in_era) × (1 ± w_genre · tag_match)

A song is in the era if its year is within ERA_TOLERANCE years of any era clue's range. Only genre
clues naming a Genius tag ("rock", "rap", "r&b", ...) count; a negated one ("not rap") penalises
that tag instead. Queries without lyric clues get an empty ranking. `--expand` first maps the genre
and/or era clues through expansion.py ("screamo" → rock, "late 90s" → 1996–1999).

Usage:
  uv run segmented.py                        # write runs/bm25_segmented.jsonl
  uv run segmented.py --w-era 0.5 --w-genre 0
  uv run segmented.py --sweep                # metrics over a grid of weights; writes nothing
  uv run segmented.py --expand genre era --out runs/bm25_segmented_expanded.jsonl
"""

import argparse
import json
from itertools import product
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd

from bm25_baselines import CORPUS, INDEXES, RUNS, lyric_queries, tokenize
from evaluate import evaluate, load_qrels, mean
from expansion import expanded_segments

OUT = RUNS / "bm25_segmented.jsonl"
W_ERA = 0.25
W_GENRE = 0.25
ERA_TOLERANCE = 2
SWEEP_WEIGHTS = [0, 0.1, 0.25, 0.5, 1.0]
TAG_NAMES = {"rap": "rap", "pop": "pop", "rock": "rock", "country": "country",
             "r&b": "rb", "rnb": "rb", "r and b": "rb"}


def load_songs(retriever: bm25s.BM25) -> pd.DataFrame:
    """Corpus metadata in index order."""
    songs = pd.read_csv(CORPUS, usecols=["id", "title", "artist", "year", "tag"],
                        dtype={"id": str, "title": str, "artist": str, "tag": str}, keep_default_na=False)
    if songs["id"].tolist() != [doc["id"] for doc in retriever.corpus]:
        raise SystemExit("indexes/lyrics doesn't match the corpus; run bm25_baselines.py --rebuild")
    return songs


def bm25_scores(retriever: bm25s.BM25, text: str) -> np.ndarray:
    tokens = tokenize(text)
    return retriever.get_scores(tokens) if tokens else np.zeros(retriever.scores["num_docs"])


def boost(segments: dict, years: np.ndarray, tags: np.ndarray, w_era: float, w_genre: float) -> np.ndarray:
    """Per-song multiplier from the era and genre clues."""
    factor = np.ones(len(years))
    if segments["era"]:
        in_era = np.zeros(len(years), dtype=bool)
        for era in segments["era"]:
            low = -np.inf if era["start"] is None else era["start"] - ERA_TOLERANCE
            high = np.inf if era["end"] is None else era["end"] + ERA_TOLERANCE
            in_era |= (years >= low) & (years <= high)
        factor *= 1 + w_era * in_era
    named = {(TAG_NAMES[name], bool(g.get("negated")))
             for g in segments["genre"] if (name := g["text"].strip().lower()) in TAG_NAMES}
    for tag, negated in named:
        factor[tags == tag] *= 1 - w_genre if negated else 1 + w_genre
    return factor


def rank(scores: np.ndarray, depth: int) -> list[int]:
    """Indexes of the top-depth songs with a positive score, best first."""
    top = np.argpartition(-scores, depth)[:depth]
    return [int(i) for i in top[np.argsort(-scores[top], kind="stable")] if scores[i] > 0]


def write_run(path: Path, songs: pd.DataFrame, rankings: dict[str, tuple[list[int], np.ndarray]]):
    with path.open("w", encoding="utf-8") as f:
        for qid, (top, scores) in rankings.items():
            ranking = [{"rank": r, "corpus_id": songs.at[i, "id"], "title": songs.at[i, "title"],
                        "artist": songs.at[i, "artist"], "score": round(float(scores[i]), 4)}
                       for r, i in enumerate(top, 1)]
            f.write(json.dumps({"id": qid, "system": path.stem, "ranking": ranking}, ensure_ascii=False) + "\n")
    print(f"wrote {path}")


def sweep(base: dict[str, np.ndarray], segments: dict[str, dict], years: np.ndarray, tags: np.ndarray,
          ids: np.ndarray):
    """MRR@10 and S@10 only depend on the answers, which are always judged, so they are exact.
    nDCG@10 treats unjudged songs as 0 and is only indicative until pool completion."""
    qrels = load_qrels()
    print(f"{'w_era':>5} {'w_genre':>7}  nDCG@10  MRR@10  S@10")
    for w_era, w_genre in product(SWEEP_WEIGHTS, repeat=2):
        run = {qid: ids[rank(scores * boost(segments[qid], years, tags, w_era, w_genre), 10)].tolist()
               for qid, scores in base.items()}
        per_query = evaluate(run, qrels)
        hits = sum(s["s@10"] for s in per_query.values())
        print(f"{w_era:5} {w_genre:7}  {mean(per_query, 'ndcg@10'):7.3f}  {mean(per_query, 'mrr@10'):6.3f}"
              f"  {hits:2.0f}/{len(per_query)}")


def main():
    parser = argparse.ArgumentParser(description="Lyric BM25 with a hand-set era/genre boost.")
    parser.add_argument("--w-era", type=float, default=W_ERA)
    parser.add_argument("--w-genre", type=float, default=W_GENRE)
    parser.add_argument("--depth", type=int, default=100, help="results kept per query")
    parser.add_argument("--expand", nargs="+", choices=["genre", "era"], default=[],
                        help="map these clues through expansion.py first")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sweep", action="store_true", help="print metrics over a grid of weights")
    args = parser.parse_args()

    retriever = bm25s.BM25.load(INDEXES / "lyrics", load_corpus=True, mmap=True)
    songs = load_songs(retriever)
    years, tags = songs["year"].to_numpy(), songs["tag"].to_numpy()
    segments = expanded_segments(args.expand)
    base = {qid: bm25_scores(retriever, text) for qid, text in lyric_queries().items()}

    if args.sweep:
        sweep(base, segments, years, tags, songs["id"].to_numpy())
        return

    rankings = {}
    for qid, scores in base.items():
        boosted = scores * boost(segments[qid], years, tags, args.w_era, args.w_genre)
        rankings[qid] = (rank(boosted, args.depth), boosted)
    RUNS.mkdir(exist_ok=True)
    write_run(args.out, songs, rankings)


if __name__ == "__main__":
    main()
