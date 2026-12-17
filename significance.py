"""
Paired bootstrap test on per-query scores (Efron & Tibshirani; Sakai 2006's form for IR).

Queries are resampled with replacement, keeping each query's pair of scores together, and the mean
difference (system − baseline) is recomputed for every resample. The 95% interval is the 2.5th–97.5th
percentile of those means. The p-value tests "no difference": the bootstrap distribution is shifted
to mean 0, and p is the share of shifted means at least as far from 0 as the observed difference
(two-sided).

Usage:
  uv run significance.py                     # best system vs best baseline on nDCG@10
  uv run significance.py runs/bm25_phonetic.jsonl runs/bm25_segmented.jsonl --metric mrr@10
"""

import argparse
from pathlib import Path

import numpy as np

from evaluate import evaluate, load_qrels, load_run

SYSTEM = Path("runs/bm25_phonetic_expanded.jsonl")
BASELINE = Path("runs/bm25_lyrics.jsonl")
SAMPLES = 100_000
SEED = 0


def bootstrap_means(diffs: np.ndarray, samples: int = SAMPLES, seed: int = SEED) -> np.ndarray:
    """Mean per-query difference in each resample of the queries."""
    rng = np.random.default_rng(seed)
    return diffs[rng.integers(0, len(diffs), size=(samples, len(diffs)))].mean(axis=1)


def paired_bootstrap(system: np.ndarray, baseline: np.ndarray, samples: int = SAMPLES,
                     seed: int = SEED) -> dict[str, float]:
    diffs = system - baseline
    observed = diffs.mean()
    means = bootstrap_means(diffs, samples, seed)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"observed": observed, "low": low, "high": high,
            "p": float(np.mean(np.abs(means - observed) >= abs(observed)))}


def main():
    parser = argparse.ArgumentParser(description="Paired bootstrap test between two runs.")
    parser.add_argument("system", nargs="?", type=Path, default=SYSTEM)
    parser.add_argument("baseline", nargs="?", type=Path, default=BASELINE)
    parser.add_argument("--metric", default="ndcg@10", choices=["ndcg@10", "mrr@10", "s@10"])
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    qrels = load_qrels()
    sys_scores, base_scores = (evaluate(load_run(path), qrels) for path in (args.system, args.baseline))
    qids = sorted(qrels)
    a = np.array([sys_scores[q][args.metric] for q in qids])
    b = np.array([base_scores[q][args.metric] for q in qids])
    result = paired_bootstrap(a, b, args.samples, args.seed)

    print(f"{args.metric}: {args.system.stem} {a.mean():.3f} vs {args.baseline.stem} {b.mean():.3f}"
          f" over {len(qids)} queries")
    print(f"  wins / losses / ties: {(a > b).sum()} / {(a < b).sum()} / {(a == b).sum()}")
    print(f"  mean difference {result['observed']:+.3f}, 95% CI [{result['low']:+.3f}, {result['high']:+.3f}]")
    print(f"  p = {result['p']:.4f} (two-sided, {args.samples:,} resamples)")


if __name__ == "__main__":
    main()
