"""
Score run files against the qrels: nDCG@10 (graded), MRR@10 of the grade-3 song, and Success@10.

Every query in the qrels counts; a query missing from a run scores 0. Songs without a judgment,
including suggestions with no corpus id, count as grade 0. judged@10 is the share of top-10 songs
with a corpus id that have a judgment; below 100% means pool completion is needed.

Usage:
  uv run evaluate.py                       # every run in runs/
  uv run evaluate.py runs/bm25_lyrics.jsonl --per-query
"""

import argparse
import json
import math
from pathlib import Path

QRELS = Path("labels/qrels.txt")
RUNS = Path("runs")
K = 10
ANSWER_GRADE = 3


def load_qrels(path: Path = QRELS) -> dict[str, dict[str, int]]:
    """Query id -> {corpus id: grade}."""
    qrels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        qid, _, doc, grade = line.split()
        qrels.setdefault(qid, {})[doc] = int(grade)
    return qrels


def load_run(path: Path) -> dict[str, list[str | None]]:
    """Query id -> corpus ids in rank order (None for a suggestion not in the corpus)."""
    run = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        run[rec["id"]] = [s["corpus_id"] for s in sorted(rec["ranking"], key=lambda s: s["rank"])]
    return run


def dcg(grades: list[int]) -> float:
    """Linear gain with a log2 discount, as in trec_eval's ndcg_cut."""
    return sum(g / math.log2(i + 2) for i, g in enumerate(grades))


def score_query(ranking: list[str | None], judged: dict[str, int]) -> dict[str, float]:
    top = ranking[:K]
    grades = [judged.get(doc, 0) for doc in top]
    ideal = dcg(sorted(judged.values(), reverse=True)[:K])
    answer_rank = next((i for i, g in enumerate(grades, 1) if g == ANSWER_GRADE), None)
    return {
        "ndcg@10": dcg(grades) / ideal if ideal else 0.0,
        "mrr@10": 1 / answer_rank if answer_rank else 0.0,
        "s@10": float(answer_rank is not None),
        "judged": sum(doc in judged for doc in top),
        "in_corpus": sum(doc is not None for doc in top),
    }


def evaluate(run: dict[str, list[str | None]], qrels: dict[str, dict[str, int]]) -> dict[str, dict[str, float]]:
    """Query id -> metric -> value, over every query in the qrels."""
    return {qid: score_query(run.get(qid, []), judged) for qid, judged in qrels.items()}


def mean(per_query: dict[str, dict[str, float]], metric: str) -> float:
    return sum(scores[metric] for scores in per_query.values()) / len(per_query)


def total(per_query: dict[str, dict[str, float]], metric: str) -> float:
    return sum(scores[metric] for scores in per_query.values())


def main():
    parser = argparse.ArgumentParser(description="nDCG@10, MRR@10 and Success@10 for run files.")
    parser.add_argument("runs", nargs="*", type=Path, help="run files (default: every runs/*.jsonl)")
    parser.add_argument("--qrels", type=Path, default=QRELS)
    parser.add_argument("--per-query", action="store_true", help="also print each query's scores")
    args = parser.parse_args()

    qrels = load_qrels(args.qrels)
    paths = args.runs or sorted(RUNS.glob("*.jsonl"))
    results = {path.stem: evaluate(load_run(path), qrels) for path in paths}

    width = max(map(len, results))
    print(f"{'system':{width}}  nDCG@10  MRR@10   S@10  judged@10")
    for name, per_query in results.items():
        judged = total(per_query, "judged") / max(total(per_query, "in_corpus"), 1)
        print(f"{name:{width}}  {mean(per_query, 'ndcg@10'):7.3f}  {mean(per_query, 'mrr@10'):6.3f}"
              f"  {total(per_query, 's@10'):2.0f}/{len(per_query)}  {judged:9.0%}")

    if args.per_query:
        for name, per_query in results.items():
            print(f"\n{name}\n{'query':8}  nDCG@10  RR@10  S@10")
            for qid, s in per_query.items():
                print(f"{qid:8}  {s['ndcg@10']:7.3f}  {s['mrr@10']:5.3f}  {s['s@10']:4.0f}")


if __name__ == "__main__":
    main()
