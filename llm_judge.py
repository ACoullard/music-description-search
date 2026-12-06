"""
Grade pooled songs 0–3 for each query with an LLM, ten songs per request, and write TREC qrels.

A query's pool is every song with a corpus id in the top --depth of each run file. The
confirmed answer is graded 3 without asking the model. Songs already in the judgments file
are skipped, so passing a new run file grades only the songs it adds (pool completion).

Usage:
  uv run llm_judge.py --dry-run                      # print the first rendered prompt
  uv run llm_judge.py                                # pool the three baseline runs
  uv run llm_judge.py --limit 200                    # only the first 200 unjudged songs
  uv run llm_judge.py --runs runs/<system>.jsonl     # pool completion for another system

Requires OPENAI_API_KEY in .env (OPENAI_MODEL optional).
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

QUERIES = Path("tot_data/queries_35.jsonl")
CORPUS = Path("song_data/corpus_400k.csv")
PROMPT = Path("prompts/llm_judge.md")
JUDGMENTS = Path("labels/judgments.jsonl")
QRELS = Path("labels/qrels.txt")
POOL_RUNS = [Path("runs/llm_top10.jsonl"), Path("runs/bm25_raw.jsonl"), Path("runs/bm25_lyrics.jsonl")]
DEFAULT_MODEL = "gpt-5-mini"
DEPTH = 10
CHUNK = 10
LYRICS_CHARS = 3000
WORKERS = 8

RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["grades"],
    "properties": {
        "grades": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["song", "reason", "grade"],
                "properties": {"song": {"type": "integer"},
                               "reason": {"type": "string"},
                               "grade": {"type": "integer", "enum": [0, 1, 2, 3]}},
            },
        }
    },
}


def pool(runs: list[Path], depth: int) -> dict[str, set[str]]:
    """Query id -> corpus ids in the top `depth` of any run."""
    pooled = {}
    for path in runs:
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            pooled.setdefault(rec["id"], set()).update(
                s["corpus_id"] for s in rec["ranking"][:depth] if s["corpus_id"])
    return pooled


def load_songs(ids: set[str]) -> dict[str, dict]:
    csv.field_size_limit(2**31 - 1)
    with CORPUS.open(encoding="utf-8", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f) if row["id"] in ids}


def load_judgments() -> dict[tuple[str, str], dict]:
    """(query id, corpus id) -> judgment; a later line overrides an earlier one."""
    if not JUDGMENTS.exists():
        return {}
    records = map(json.loads, JUDGMENTS.read_text(encoding="utf-8").splitlines())
    return {(r["id"], r["corpus_id"]): r for r in records}


def render_song(n: int, song: dict) -> str:
    lyrics = re.sub(r"\n\s*\n+", "\n", song["lyrics"]).strip()
    if len(lyrics) > LYRICS_CHARS:
        lyrics = lyrics[:LYRICS_CHARS] + " […]"
    return (f"### Song {n}\n"
            f"Title: {song['title']}\nArtist: {song['artist']}\n"
            f"Year: {song['year'] or 'unknown'} | Genre tag: {song['tag']}\n"
            f"Lyrics:\n{lyrics}")


def render_prompt(template: str, query: dict, songs: list[dict]) -> str:
    return (template.replace("{{answer}}", query["answer"])
            .replace("{{post}}", f"{query['title']}\n\n{query['selftext']}".strip())
            .replace("{{songs}}", "\n\n".join(render_song(n, s) for n, s in enumerate(songs, 1))))


def judge(client: OpenAI, model: str, prompt: str, n: int) -> list[dict]:
    """Grades for songs 1..n, in order."""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "relevance_grades", "strict": True,
                                         "schema": RESPONSE_SCHEMA}},
    )
    grades = sorted(json.loads(resp.choices[0].message.content)["grades"], key=lambda g: g["song"])
    if [g["song"] for g in grades] != list(range(1, n + 1)):
        raise ValueError(f"expected songs 1-{n}, got {[g['song'] for g in grades]}")
    return grades


def write_qrels(queries: list[dict]):
    """TREC qrels: `query 0 doc grade`, in query-file order."""
    by_query = {}
    for (qid, sid), r in load_judgments().items():
        by_query.setdefault(qid, []).append((int(sid), r["grade"]))
    with QRELS.open("w", encoding="utf-8", newline="\n") as f:
        for q in queries:
            f.writelines(f"{q['id']} 0 {sid} {grade}\n" for sid, grade in sorted(by_query.get(q["id"], [])))


def main():
    parser = argparse.ArgumentParser(description="LLM 0-3 relevance judgments for pooled songs.")
    parser.add_argument("--runs", nargs="+", type=Path, default=POOL_RUNS, help="run files to pool")
    parser.add_argument("--depth", type=int, default=DEPTH, help="songs pooled from each run")
    parser.add_argument("--ids", nargs="+", help="only these query ids")
    parser.add_argument("--limit", type=int, help="judge at most this many songs, in query order")
    parser.add_argument("--model", help=f"overrides OPENAI_MODEL (default {DEFAULT_MODEL})")
    parser.add_argument("--dry-run", action="store_true", help="print the first prompt and exit")
    args = parser.parse_args()

    load_dotenv()
    model = args.model or os.getenv("OPENAI_MODEL") or DEFAULT_MODEL
    template = PROMPT.read_text(encoding="utf-8")
    all_queries = [json.loads(line) for line in QUERIES.read_text(encoding="utf-8").splitlines()]
    queries = [q for q in all_queries if not args.ids or q["id"] in set(args.ids)]

    pools = pool(args.runs, args.depth)
    judged = load_judgments()
    chunks = []
    for q in queries:
        # Sorted by id so a song's position doesn't reveal which system ranked it or how high.
        todo = sorted((sid for sid in pools.get(q["id"], ())
                       if sid != q["answer_corpus_id"] and (q["id"], sid) not in judged), key=int)
        chunks += [(q, todo[i:i + CHUNK]) for i in range(0, len(todo), CHUNK)]
    if args.limit is not None:
        limited, room = [], args.limit
        for q, chunk in chunks:
            if room <= 0:
                break
            limited.append((q, chunk[:room]))
            room -= len(chunk)
        chunks = limited
    if not chunks:
        print("nothing to judge")
        return
    songs = load_songs({sid for _, chunk in chunks for sid in chunk})

    if args.dry_run:
        q, chunk = chunks[0]
        print(render_prompt(template, q, [songs[sid] for sid in chunk]))
        return

    print(f"{sum(map(len, (c for _, c in chunks)))} songs to judge in {len(chunks)} requests with {model}")
    client = OpenAI()
    JUDGMENTS.parent.mkdir(parents=True, exist_ok=True)
    with JUDGMENTS.open("a", encoding="utf-8") as f:
        def write(record: dict):
            f.write(json.dumps({**record, "judged_utc": datetime.now(timezone.utc).isoformat()},
                               ensure_ascii=False) + "\n")
            f.flush()

        for q in queries:
            if (q["id"], q["answer_corpus_id"]) not in judged:
                write({"id": q["id"], "corpus_id": q["answer_corpus_id"], "grade": 3,
                       "reason": "confirmed answer", "judge": "answer"})

        with ThreadPoolExecutor(WORKERS) as executor:
            futures = {executor.submit(judge, client, model,
                                       render_prompt(template, q, [songs[sid] for sid in chunk]),
                                       len(chunk)): (q, chunk)
                       for q, chunk in chunks}
            for future in as_completed(futures):
                q, chunk = futures[future]
                try:
                    grades = future.result()
                except Exception as e:
                    print(f"  {q['id']}: failed ({e})", file=sys.stderr)
                    continue
                for sid, g in zip(chunk, grades):
                    write({"id": q["id"], "corpus_id": sid, "grade": g["grade"],
                           "reason": g["reason"], "judge": model})
                counts = Counter(g["grade"] for g in grades)
                print(f"  {q['id']}: {len(chunk)} judged, grades {dict(sorted(counts.items()))}")

    write_qrels(all_queries)
    print(f"wrote {QRELS}")


if __name__ == "__main__":
    main()
