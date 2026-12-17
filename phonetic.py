"""
Phonetic system (B+): BM25 over phoneme trigrams of the lyrics, times the segmented system's
hand-set era/genre boost.

Songs and lyric fragments are converted to phonemes with the CMU dictionary, falling back to a
G2P model for words it lacks (phonemes.py), and tokenized as overlapping phoneme trigrams. Each lyric fragment and
alternative is converted separately, so no trigram spans two fragments.

The index is a songs × trigrams sparse matrix of precomputed BM25 weights (Lucene variant,
k1 1.2, b 0.75, the same formula bm25s uses for the word baselines). A trigram's id is fixed by
its three phonemes, so no vocabulary is stored. It is built here rather than with bm25s because
bm25s needs every song's token list in memory at once (~400M trigrams). `--check` confirms the
scores match bm25s on a sample of songs.

Usage:
  uv run phonetic.py --build                 # build indexes/phonetic/ from the corpus (once)
  uv run phonetic.py --check                 # compare with bm25s on the first 2,000 songs
  uv run phonetic.py                         # write runs/bm25_phonetic.jsonl (weights 0.25 / 0.25)
  uv run phonetic.py --w-era 0 --w-genre 0 --out runs/bm25_phonetic_noboost.jsonl
  uv run phonetic.py --sweep                 # metrics over a grid of weights; writes nothing
  uv run phonetic.py --expand genre era --out runs/bm25_phonetic_expanded.jsonl
"""

import argparse
import json
import time
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from bm25_baselines import B, CORPUS, INDEXES, K1, RUNS, lyric_queries
from evaluate import evaluate, load_qrels, mean
from expansion import expanded_segments
from phonemes import CMU, OUTCOMES, STRESS_RE, prefetch_g2p, word_phonemes, words
from segmented import SWEEP_WEIGHTS, W_ERA, W_GENRE, boost, rank

INDEX = INDEXES / "phonetic"
OUT = RUNS / "bm25_phonetic.jsonl"

PHONES = sorted({STRESS_RE.sub("", p) for prons in CMU.values() for pron in prons for p in pron})
PHONE_ID = {p: i for i, p in enumerate(PHONES)}
P = len(PHONES)
VOCAB = P ** 3                                   # every possible trigram id


# ---------- text -> trigram ids ----------

_word_ids: dict[str, tuple[int, ...]] = {}


def phone_ids(text: str) -> list[int]:
    """Phoneme ids of the text, unknown words skipped (cached per word)."""
    out = []
    for w in words(text):
        ids = _word_ids.get(w)
        if ids is None:
            ph = word_phonemes(w)[0]
            ids = _word_ids[w] = tuple(PHONE_ID[p] for p in ph) if ph else ()
        out.extend(ids)
    return out


def trigram_ids(text: str) -> np.ndarray:
    a = np.asarray(phone_ids(text), dtype=np.int32)
    if len(a) < 3:
        return np.empty(0, dtype=np.int32)
    return a[:-2] * P * P + a[1:-1] * P + a[2:]


def trigram_name(t: int) -> str:
    return "_".join(PHONES[x] for x in (t // (P * P), t // P % P, t % P))


def query_vector(text: str) -> np.ndarray:
    """Counts of each trigram over the fragments (one per line), as bm25s counts repeated terms."""
    tris = [trigram_ids(line) for line in text.splitlines()]
    return np.bincount(np.concatenate(tris), minlength=VOCAB).astype(np.float32) if tris else \
        np.zeros(VOCAB, dtype=np.float32)


# ---------- index ----------

def count_matrix(texts) -> tuple[sparse.csr_matrix, np.ndarray]:
    """songs × trigrams term counts, and each song's length in trigrams."""
    indices, counts, lengths = [], [], []
    start = time.time()
    for n, text in enumerate(texts, 1):
        tris = trigram_ids(text)
        terms, tf = np.unique(tris, return_counts=True)
        indices.append(terms.astype(np.int32))
        counts.append(tf.astype(np.uint16))
        lengths.append(len(tris))
        if n % 25_000 == 0:
            print(f"  {n:,} songs  ({time.time() - start:.0f}s)", flush=True)
    indptr = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum([len(t) for t in indices], out=indptr[1:])
    if indptr[-1] < np.iinfo(np.int32).max:      # matching int32 indices, so scipy doesn't upcast
        indptr = indptr.astype(np.int32)
    # Concatenate one list at a time and drop it, so only one copy of each is ever held.
    data = np.concatenate(counts).astype(np.float32)
    del counts
    cols = np.concatenate(indices)
    del indices
    matrix = sparse.csr_matrix((data, cols, indptr), shape=(len(lengths), VOCAB), copy=False)
    return matrix, np.asarray(lengths, dtype=np.float32)


def bm25_weights(tf: sparse.csr_matrix, lengths: np.ndarray, k1: float = K1, b: float = B) -> sparse.csr_matrix:
    """Turns term counts into BM25 weights in place (Lucene idf, Robertson tf component)."""
    n_docs = tf.shape[0]
    df = np.bincount(tf.indices, minlength=tf.shape[1])
    idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
    norm = (k1 * (1 - b + b * lengths / lengths.mean())).astype(np.float32)   # per song
    step = 20_000                    # songs per chunk, to keep temporaries small
    for first in range(0, n_docs, step):
        last = min(first + step, n_docs)
        lo, hi = tf.indptr[first], tf.indptr[last]
        rows = np.repeat(np.arange(first, last), np.diff(tf.indptr[first:last + 1]))
        counts = tf.data[lo:hi]
        tf.data[lo:hi] = idf[tf.indices[lo:hi]] * counts / (norm[rows] + counts)
    return tf


def build():
    corpus = pd.read_csv(CORPUS, usecols=["id", "lyrics"], dtype=str, keep_default_na=False)
    word_counts = Counter()
    for lyrics in corpus["lyrics"]:
        word_counts.update(words(lyrics))
    start = time.time()
    prefetch_g2p(word_counts)
    print(f"G2P for words missing from CMU: {time.time() - start:.0f}s")
    print(f"converting {len(corpus):,} songs to phoneme trigrams")
    tf, lengths = count_matrix(corpus["lyrics"])
    ids = corpus["id"].to_numpy()
    del corpus
    weights = bm25_weights(tf, lengths)

    INDEX.mkdir(parents=True, exist_ok=True)
    for name in ("data", "indices", "indptr"):
        np.save(INDEX / f"{name}.npy", getattr(weights, name))
    np.save(INDEX / "ids.npy", ids)

    outcome, types, predicted = Counter(), Counter(), Counter()
    for w, n in word_counts.items():
        how = word_phonemes(w)[1]
        outcome[how] += n
        types[how] += 1
        if how == "g2p":
            predicted[w] = n
    meta = {"songs": len(ids), "nnz": int(weights.nnz), "avg_trigrams": float(lengths.mean()),
            "k1": K1, "b": B, "phones": PHONES, "lyric_words": sum(outcome.values()),
            "coverage": {k: outcome[k] for k in OUTCOMES}, "coverage_types": {k: types[k] for k in OUTCOMES},
            "top_g2p": [(w, n, " ".join(word_phonemes(w)[0])) for w, n in predicted.most_common(50)]}
    (INDEX / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"indexed {len(ids):,} songs, {weights.nnz:,} nonzeros, {lengths.mean():.0f} trigrams/song")
    print_coverage(meta)


def print_coverage(meta: dict):
    total = meta["lyric_words"]
    print(f"corpus lyric words: {total:,}")
    for how, n in meta["coverage"].items():
        print(f"  {how:<9} {n:12,}  {n / total:6.1%}  ({meta['coverage_types'][how]:,} distinct)")
    print("most common G2P words:", ", ".join(f"{w} ({ph})" for w, _, ph in meta["top_g2p"][:15]))


def load_index() -> tuple[sparse.csr_matrix, np.ndarray]:
    if not (INDEX / "meta.json").exists():
        raise SystemExit("no phonetic index; run: uv run phonetic.py --build")
    data, indices, indptr = (np.load(INDEX / f"{n}.npy") for n in ("data", "indices", "indptr"))
    weights = sparse.csr_matrix((data, indices, indptr), shape=(len(indptr) - 1, VOCAB))
    return weights, np.load(INDEX / "ids.npy", allow_pickle=True)


def check(n: int = 2000):
    """Scores from this implementation and from bm25s, on the first n songs, for every query."""
    import bm25s
    lyrics = pd.read_csv(CORPUS, usecols=["lyrics"], dtype=str, keep_default_na=False, nrows=n)["lyrics"]
    tf, lengths = count_matrix(lyrics)
    ours = bm25_weights(tf, lengths)
    retriever = bm25s.BM25(method="lucene", k1=K1, b=B)
    retriever.index([[trigram_name(t) for t in trigram_ids(text)] for text in lyrics], show_progress=False)
    worst = 0.0
    for qid, text in lyric_queries().items():
        tokens = [trigram_name(t) for line in text.splitlines() for t in trigram_ids(line)]
        known = [t for t in tokens if t in retriever.vocab_dict]
        if not known:
            continue
        diff = np.abs(ours @ query_vector(text) - retriever.get_scores(known)).max()
        worst = max(worst, float(diff))
    print(f"max |ours - bm25s| over {n:,} songs and all queries: {worst:.2e}")


# ---------- run ----------

def load_songs(ids: np.ndarray) -> pd.DataFrame:
    songs = pd.read_csv(CORPUS, usecols=["id", "title", "artist", "year", "tag"],
                        dtype={"id": str, "title": str, "artist": str, "tag": str}, keep_default_na=False)
    if not np.array_equal(songs["id"].to_numpy(), ids):
        raise SystemExit("indexes/phonetic doesn't match the corpus; run: uv run phonetic.py --build")
    return songs


def write_run(path: Path, songs: pd.DataFrame, rankings: dict[str, tuple[list[int], np.ndarray]]):
    with path.open("w", encoding="utf-8") as f:
        for qid, (top, scores) in rankings.items():
            ranking = [{"rank": r, "corpus_id": songs.at[i, "id"], "title": songs.at[i, "title"],
                        "artist": songs.at[i, "artist"], "score": round(float(scores[i]), 4)}
                       for r, i in enumerate(top, 1)]
            f.write(json.dumps({"id": qid, "system": path.stem, "ranking": ranking}, ensure_ascii=False) + "\n")
    print(f"wrote {path}")


def main():
    parser = argparse.ArgumentParser(description="BM25 over phoneme trigrams, with the era/genre boost.")
    parser.add_argument("--build", action="store_true", help="build the trigram index from the corpus")
    parser.add_argument("--check", action="store_true", help="compare scores with bm25s on a sample")
    parser.add_argument("--w-era", type=float, default=W_ERA)
    parser.add_argument("--w-genre", type=float, default=W_GENRE)
    parser.add_argument("--depth", type=int, default=100, help="results kept per query")
    parser.add_argument("--expand", nargs="+", choices=["genre", "era"], default=[],
                        help="map these clues through expansion.py first")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--sweep", action="store_true", help="print metrics over a grid of weights")
    args = parser.parse_args()

    if args.build:
        build()
        return
    if args.check:
        check()
        return

    weights, ids = load_index()
    songs = load_songs(ids)
    years, tags = songs["year"].to_numpy(), songs["tag"].to_numpy()
    segments = expanded_segments(args.expand)
    base = {qid: weights @ query_vector(text) for qid, text in lyric_queries().items()}

    if args.sweep:
        qrels = load_qrels()
        print(f"{'w_era':>5} {'w_genre':>7}  nDCG@10  MRR@10  S@10")
        for w_era, w_genre in product(SWEEP_WEIGHTS, repeat=2):
            run = {qid: ids[rank(s * boost(segments[qid], years, tags, w_era, w_genre), 10)].tolist()
                   for qid, s in base.items()}
            per_query = evaluate(run, qrels)
            hits = sum(s["s@10"] for s in per_query.values())
            print(f"{w_era:5} {w_genre:7}  {mean(per_query, 'ndcg@10'):7.3f}  {mean(per_query, 'mrr@10'):6.3f}"
                  f"  {hits:2.0f}/{len(per_query)}")
        return

    rankings = {}
    for qid, scores in base.items():
        boosted = scores * boost(segments[qid], years, tags, args.w_era, args.w_genre)
        rankings[qid] = (rank(boosted, args.depth), boosted)
    RUNS.mkdir(exist_ok=True)
    write_run(args.out, songs, rankings)


if __name__ == "__main__":
    main()
