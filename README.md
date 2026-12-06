# Song identification from tip-of-the-tongue queries

## Setup

```
uv sync
cp .env.example .env    # then fill in the keys
```

| Variable | Used by |
|---|---|
| `OPENAI_API_KEY`, `OPENAI_MODEL` | `llm_rank.py` |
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
| `tot_data/queries_35.jsonl` | The 35 test queries: post text plus the confirmed `answer`. |
| `labels/segmentation_baseline.json` | Hand-segmented clues per query (lyrics, title, artist, genre, era, …); schema in `labels/segmentation_schema.json`. |

## Systems

Each writes one JSON line per query to `runs/`, with a ranked list of songs carrying a `corpus_id`.

| Script | Run file | System |
|---|---|---|
| `llm_rank.py` | `llm_top10.jsonl` | LLM top 10 from the segmented clues (`prompts/llm_rank.md`); suggestions are matched to the corpus by title and artist, `null` if absent. Resumable; `--dry-run` prints a prompt. |
| `bm25_baselines.py` | `bm25_raw.jsonl` | BM25 (bm25s, k1 1.2, b 0.75) on the raw post over title + artist + lyrics. |
| | `bm25_lyrics.jsonl` | BM25 on the hand-segmented lyric spans over lyrics only. |

`bm25_baselines.py` builds the indexes on first run and reuses them; pass `--rebuild` after the corpus changes.
