# Song identification from tip-of-the-tongue queries

## Setup

```
uv sync
cp .env.example .env    # then fill in the keys
```

| Variable | Used by |
|---|---|
| `OPENAI_API_KEY`, `OPENAI_MODEL` | `llm_rank.py`, `llm_judge.py` |
| `KAGGLE_API_TOKEN` (from kaggle.com/settings/api) | `build_corpus.py` |

Run every script with `uv run <script>.py`.

## Corpus

The corpus is the 400k most-viewed English songs from the Kaggle dataset
`carlosgdcj/genius-song-lyrics-with-language-information`, plus every query answer
(`FORCE_IDS` in `kaggle_400k_code`), with `[Chorus]`-style headers stripped. Non-song pages are
excluded: the `misc` tag and Genius's translation and editorial accounts.

| Command | Effect |
|---|---|
| `uv run build_corpus.py` | Runs `kaggle_400k_code` as a private script on Kaggle, downloads `song_data/corpus_400k.csv`, and rebuilds the BM25 indexes in `indexes/`. |
| `uv run clean_data.py` | Lists those generated files (~1.8 GB); add `--yes` to delete them. |

## Queries and labels

| File | Contents |
|---|---|
| `get_reddit_data.py` | Collects solved posts via the Arctic Shift API into `tot_data/candidates_*.jsonl` (`--after`, `--before`, `--limit`). |
| `tot_data/queries_35.jsonl` | The 35 test queries: post text plus the confirmed `answer` and its corpus id (`answer_corpus_id`). |
| `labels/segmentation_baseline.json` | Hand-segmented clues per query (lyrics, title, artist, genre, era, …); schema in `labels/segmentation_schema.json`. |

## Systems

Each writes one JSON line per query to `runs/`, with a ranked list of songs carrying a `corpus_id`.

| Script | Run file | System |
|---|---|---|
| `llm_rank.py` | `llm_top10.jsonl` | LLM top 10 from the segmented clues (`prompts/llm_rank.md`); suggestions are matched to the corpus by title and artist, `null` if absent. Resumable; `--dry-run` prints a prompt. |
| `bm25_baselines.py` | `bm25_raw.jsonl` | BM25 (bm25s, k1 1.2, b 0.75) on the raw post over title + artist + lyrics. |
| | `bm25_lyrics.jsonl` | BM25 on the hand-segmented lyric spans over lyrics only. |
| `segmented.py` | `bm25_segmented.jsonl` | Lyric BM25 × a hand-set boost (0.25 each) for songs within 2 years of a stated era or whose Genius tag is a stated genre (a penalty for a negated one). `--sweep` prints metrics over a grid of weights. |

`bm25_baselines.py` builds the indexes on first run and reuses them; pass `--rebuild` after the corpus changes.

## Relevance judgments

`llm_judge.py` pools the top 10 of each run, then has an LLM grade the pooled songs ten per request
against the post and the confirmed answer (`prompts/llm_judge.md`): 3 = the answer, 2 = another
version of it, 1 = a different song matching some clues, 0 = no match. Answers are graded 3 without
the model. Judgments and reasons go to `labels/judgments.jsonl` (a later line for the same song
overrides an earlier one) and TREC qrels to `labels/qrels.txt`. Already-judged songs are skipped, so
`uv run llm_judge.py --runs runs/<system>.jsonl` does pool completion; `--dry-run` prints a prompt.

## Evaluation

`uv run evaluate.py [runs...]` scores run files (default: all of `runs/`) against `labels/qrels.txt`:
nDCG@10 with graded gains, MRR@10 of the grade-3 song, and Success@10. `judged@10` is the share of
top-10 songs that have a judgment; anything under 100% needs pool completion first. `--per-query`
prints each query's scores.
