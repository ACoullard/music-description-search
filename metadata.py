"""
Metadata BM25, combined with a lyric score by weighted sum.

Each song gets a short metadata document: title, artist, Genius tag and decade ("1980s"). It is
queried with the non-lyric clues: title guesses, non-negated genres and the decades the era clues
cover, plus (as tuned) topic phrases and "sounds like" artists. Vocals clues are left out because
no metadata field describes the singer, as are negated genres and ruled-out artists.

This replaces segmented.py's multiplicative era/genre boost with a weighted sum of
max-normalised scores, so queries without lyric clues are ranked by metadata alone:

  score = lyric / max(lyric) + w · meta / max(meta)

It is applied to two lyric scores: word BM25 (bm25_lyrics) and phoneme-trigram BM25 (bm25_phonetic).

--tune grid-searches the metadata BM25's k1 and b, the optional query fields, query stopword
removal and w for each lyric score, maximising MRR@10 with ties broken by MRR@100 (both exact,
since every answer is judged). With 35 queries and no held-out set, it also reports a
leave-one-out estimate: each query scored with the setting chosen on the other 34. TUNED holds
the chosen settings.

Usage:
  uv run metadata.py            # write runs/bm25_lyrics_metadata.jsonl and runs/bm25_phonetic_metadata.jsonl
  uv run metadata.py --tune
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from itertools import product

import bm25s
import numpy as np
import pandas as pd
from bm25s.stopwords import STOPWORDS_EN
from scipy import sparse

import phonetic
import segmented
from bm25_baselines import INDEXES, RUNS, SEGMENTS, lyric_queries, tokenize
from evaluate import load_qrels

TAG_TEXT = {"rb": "r&b"}
OPEN_ERA = (1950, 2029)          # bounds for open-ended era clues ("before 2014")
DEPTH = 100
STOPWORDS = set(STOPWORDS_EN)


@dataclass(frozen=True)
class Config:
    k1: float
    b: float
    topic: bool               # add topic phrases to the metadata query
    similar_artists: bool     # add "sounds like" artist names
    stopwords: bool           # drop English stopwords from the metadata query
    w: float                  # weight of the metadata score in the sum


GRID = {"k1": [0.3, 0.6, 0.9, 1.2, 1.5], "b": [0.0, 0.25, 0.5, 0.75, 1.0],
        "topic": [False, True], "similar_artists": [False, True], "stopwords": [False, True],
        "w": [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0]}

TUNED = {
    "lyrics": Config(k1=1.5, b=0.0, topic=False, similar_artists=False, stopwords=False, w=0.7),
    "phonetic": Config(k1=1.5, b=0.0, topic=False, similar_artists=False, stopwords=False, w=0.7),
}


# ---------- metadata index ----------

def metadata_counts(songs: pd.DataFrame) -> tuple[sparse.csr_matrix, np.ndarray, dict[str, int]]:
    """songs × terms counts of each song's metadata document, its length, and the vocabulary."""
    vocab, indices, data, indptr, lengths = {}, [], [], [0], []
    for title, artist, tag, year in zip(songs["title"], songs["artist"], songs["tag"], songs["year"]):
        counts = Counter(tokenize(f"{title}\n{artist}\n{TAG_TEXT.get(tag, tag)}\n{year // 10 * 10}s"))
        for term, n in counts.items():
            indices.append(vocab.setdefault(term, len(vocab)))
            data.append(n)
        indptr.append(len(indices))
        lengths.append(sum(counts.values()))
    tf = sparse.csr_matrix((np.asarray(data, dtype=np.float32), np.asarray(indices, dtype=np.int32),
                            np.asarray(indptr, dtype=np.int64)), shape=(len(lengths), len(vocab)))
    return tf, np.asarray(lengths, dtype=np.float32), vocab


def metadata_query(segments: dict, config: Config) -> list[str]:
    parts = [t["text"] for t in segments["title"]]
    parts += [g["text"] for g in segments["genre"] if not g.get("negated")]
    decades = set()
    for era in segments["era"]:
        start, end = era["start"] or OPEN_ERA[0], era["end"] or OPEN_ERA[1]
        decades.update(f"{d}s" for d in range(start // 10 * 10, end // 10 * 10 + 1, 10))
    parts += sorted(decades)
    if config.topic:
        parts += [t["text"] for t in segments["topic"]]
    if config.similar_artists:
        parts += [a["text"] for a in segments["artist"] if a.get("relation") == "similar"]
    tokens = tokenize("\n".join(parts))
    return [t for t in tokens if t not in STOPWORDS] if config.stopwords else tokens


def metadata_scores(weights: sparse.csr_matrix, vocab: dict[str, int], tokens: list[str]) -> np.ndarray:
    query = np.bincount([vocab[t] for t in tokens if t in vocab], minlength=len(vocab))
    return weights @ query.astype(np.float32)


# ---------- weighted sum ----------

def normalised(scores: np.ndarray) -> np.ndarray:
    top = scores.max()
    return scores / top if top > 0 else np.zeros_like(scores)


def weighted_sum(lyric: np.ndarray, meta: np.ndarray, w: float) -> np.ndarray:
    return lyric + w * meta if w else lyric


def lyric_scores() -> tuple[dict[str, dict[str, np.ndarray]], pd.DataFrame]:
    """Max-normalised word and phonetic lyric scores per query, and the corpus metadata."""
    queries = lyric_queries()
    retriever = bm25s.BM25.load(INDEXES / "lyrics", load_corpus=True, mmap=True)
    songs = segmented.load_songs(retriever)
    word = {qid: normalised(segmented.bm25_scores(retriever, text)) for qid, text in queries.items()}
    weights, ids = phonetic.load_index()
    phonetic.load_songs(ids)            # checks the phonetic index matches the same corpus
    phones = {qid: normalised(weights @ phonetic.query_vector(text)) for qid, text in queries.items()}
    return {"lyrics": word, "phonetic": phones}, songs


def answer_ranks(combined: np.ndarray, answers: set[int]) -> int | None:
    return next((r for r, i in enumerate(segmented.rank(combined, DEPTH), 1) if i in answers), None)


# ---------- tuning ----------

def tune(bases: dict[str, dict[str, np.ndarray]], songs: pd.DataFrame, segments: dict[str, dict]):
    tf, lengths, vocab = metadata_counts(songs)
    position = {sid: i for i, sid in enumerate(songs["id"])}
    answers = {qid: {position[sid] for sid, g in judged.items() if g == 3}
               for qid, judged in load_qrels().items()}
    qids = list(answers)
    # Ties go to the earliest setting in this order: lightest metadata weight, then closest to BM25's defaults.
    configs = sorted((Config(*values) for values in product(*GRID.values())),
                     key=lambda c: (c.w, abs(c.k1 - 1.2), abs(c.b - 0.75), c.topic, c.similar_artists, c.stopwords))
    # rr[base][config] = (RR@10 per query, RR@100 per query)
    rr = {base: {} for base in bases}
    for k1, b in product(GRID["k1"], GRID["b"]):
        weights = phonetic.bm25_weights(tf.copy(), lengths, k1, b)
        for topic, similar, stop in product(GRID["topic"], GRID["similar_artists"], GRID["stopwords"]):
            probe = Config(k1, b, topic, similar, stop, 0.0)
            meta = {q: normalised(metadata_scores(weights, vocab, metadata_query(segments[q], probe)))
                    for q in qids}
            for w in GRID["w"]:
                config = Config(k1, b, topic, similar, stop, w)
                for base, lyric in bases.items():
                    ranks = [answer_ranks(weighted_sum(lyric[q], meta[q], w), answers[q]) for q in qids]
                    rr[base][config] = (np.array([1 / r if r and r <= 10 else 0 for r in ranks]),
                                        np.array([1 / r if r else 0 for r in ranks]))
        print(f"  k1 {k1}, b {b} done", flush=True)

    for base, results in rr.items():
        def objective(config, mask=slice(None)):
            at10, at100 = results[config]
            return at10[mask].mean(), at100[mask].mean()

        ranked = sorted(configs, key=objective, reverse=True)      # stable, so ties keep preference order
        print(f"\n{base}: top settings by MRR@10 (MRR@100)")
        for config in ranked[:8]:
            at10, at100 = results[config]
            print(f"  {at10.mean():.3f} ({at100.mean():.3f})  S@10 {np.count_nonzero(at10):2}/35  {config}")
        no_meta = next(c for c in configs if c.w == 0)
        print(f"  w = 0 (lyric only): MRR@10 {results[no_meta][0].mean():.3f}")

        held_out = []
        for i in range(len(qids)):
            others = np.arange(len(qids)) != i
            chosen = max(configs, key=lambda c: objective(c, others))
            held_out.append(results[chosen][0][i])
        held_out = np.array(held_out)
        print(f"  chosen: {ranked[0]}")
        print(f"  leave-one-out: MRR@10 {held_out.mean():.3f}, S@10 {np.count_nonzero(held_out)}/35")


# ---------- runs ----------

def write_runs(bases: dict[str, dict[str, np.ndarray]], songs: pd.DataFrame, segments: dict[str, dict]):
    tf, lengths, vocab = metadata_counts(songs)
    RUNS.mkdir(exist_ok=True)
    for base, lyric in bases.items():
        config = TUNED[base]
        weights = phonetic.bm25_weights(tf.copy(), lengths, config.k1, config.b)
        rankings = {}
        for qid, scores in lyric.items():
            meta = normalised(metadata_scores(weights, vocab, metadata_query(segments[qid], config)))
            combined = weighted_sum(scores, meta, config.w)
            rankings[qid] = (segmented.rank(combined, DEPTH), combined)
        phonetic.write_run(RUNS / f"bm25_{base}_metadata.jsonl", songs, rankings)


def main():
    parser = argparse.ArgumentParser(description="Metadata BM25 combined with lyric BM25.")
    parser.add_argument("--tune", action="store_true", help="grid-search the settings; writes nothing")
    args = parser.parse_args()

    segments = {r["id"]: r["segments"] for r in json.loads(SEGMENTS.read_text(encoding="utf-8"))}
    bases, songs = lyric_scores()
    if args.tune:
        tune(bases, songs, segments)
    else:
        write_runs(bases, songs, segments)


if __name__ == "__main__":
    main()
