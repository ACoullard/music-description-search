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
| `uv run build_corpus.py` | Runs `kaggle_400k_code` as a private script on Kaggle, downloads `song_data/corpus_400k.csv`, and rebuilds every index in `indexes/` (word BM25 and phonetic). About 15 minutes. |
| `uv run clean_data.py` | Lists those generated files (~3.5 GB); add `--yes` to delete them. |

None of these generated files are in git: a fresh clone runs `uv run build_corpus.py` once.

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
| `phonetic.py` | `bm25_phonetic.jsonl` | BM25 over phoneme trigrams of the lyric spans (CMU dictionary, G2P fallback), × the same era/genre boost. See below. `bm25_phonetic*_cmu.jsonl` are the CMU-only runs from before the fallback. |
| `expansion.py` | `bm25_segmented_expanded.jsonl`, `bm25_phonetic_expanded.jsonl` | Query expansion: maps descriptive genre terms to Genius tags ("screamo" → rock) and parses era text into year ranges ("late 90s" → 1996–1999, "5 years back" from the post date). `segmented.py` and `phonetic.py` take `--expand genre era` to use it in place of the hand-segmented clues; `uv run expansion.py` prints each query's expansion. |
| `metadata.py` | `bm25_lyrics_metadata.jsonl`, `bm25_phonetic_metadata.jsonl` | BM25 over a metadata document per song (title, artist, tag, decade), queried with the title, genre and era clues, added to the word or phonetic lyric score: `lyric/max + 0.7 · meta/max`. `--tune` grid-searches k1, b, query fields and the weight, with a leave-one-out estimate. |

`bm25_baselines.py` builds the indexes on first run and reuses them; pass `--rebuild` after the corpus changes.

### Phonetic system

`phonemes.py` turns text into phonemes with the CMU Pronouncing Dictionary: first pronunciation,
stress removed. A word not in the dictionary is tried with apostrophe variants (`dont` → `don't`,
`im` → `i'm`), with stretched letters squeezed (`alriiight` → `alright`) and with a dropped g restored
(`ridin'` → `riding`), and otherwise goes to
`g2p.py`: g2p_en's pretrained grapheme-to-phoneme model (trained on CMU, so the same phones), run in
batches with numpy (`tryna` → T R IY N AH). `uv run g2p.py word ...` shows predictions. Phonemes are then
cut into overlapping trigrams (`D_OW_N`) that run across word boundaries, so a misheard word split
("osama" / "oh some a") still matches.

`phonetic.py` indexes every song's lyrics as trigrams and scores the lyric spans with BM25 (the
Lucene formula, k1 1.2, b 0.75, as bm25s uses), then applies `segmented.py`'s era/genre boost. The
index is a sparse songs × trigrams matrix of BM25 weights, built directly because bm25s would need
all ~430M trigram tokens in memory at once.

| Command | Effect |
|---|---|
| `uv run phonetic.py --build` | Builds `indexes/phonetic/` (~5 min including G2P, ~2.7 GB RAM, 1.7 GB on disk) and saves CMU / G2P coverage of the corpus lyrics to its `meta.json`. `build_corpus.py` already does this. |
| `uv run phonetic.py --check` | Compares scores with bm25s on the first 2,000 songs (agree to ~1e-5). |
| `uv run phonetic.py` | Writes `runs/bm25_phonetic.jsonl`; `--w-era`, `--w-genre`, `--out` as in `segmented.py`. |
| `uv run phonetic.py --sweep` | Metrics over a grid of boost weights; writes nothing. |
| `uv run phonemes.py "some lyric"` | Shows each word's phonemes and the trigrams; with no argument, CMU / G2P coverage of the query lyric spans. |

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

`uv run significance.py [system] [baseline]` runs a paired bootstrap test on per-query nDCG@10
(100,000 resamples of the 35 queries; `--metric mrr@10` for others). With no arguments it compares
the best system (`bm25_phonetic_expanded`) with the best baseline (`bm25_lyrics`) and prints the mean
difference, its 95% interval, and a two-sided p-value.

## Report figures

`report.ipynb` has the corpus report (size, years, tags, views, lyric length), the test-set and
judgment summaries, and the result charts (metrics, per-query answer ranks, Success@k, bootstrap
tests, phoneme coverage). It needs the corpus and the phonetic index's `meta.json`; run it with
`uv run jupyter nbconvert --to notebook --execute --inplace report.ipynb` or in an editor using the
project's `.venv`. Each chart is also saved to `figures/` as a PNG.
