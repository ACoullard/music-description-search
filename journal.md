# Development journal

A running log of how the project was built: what was done, the decisions made and why, and the problems
hit along the way. Newest entries at the bottom.

## Nov 11 — Collecting solved posts from Reddit

- `get_reddit_data.py` pulls posts and comment trees from r/tipofmytongue and r/NameThatSong through the
  Arctic Shift API (no Reddit account or key needed). Default window: 2025-01-01 to 2025-05-01.
- **Flair can't tell us which posts are solved.** Arctic Shift records flair about 20 s after posting
  and never updates it, so r/tipofmytongue posts all read "Pending"/"Open". r/NameThatSong's flair is a
  genre, not a status. The original flair-based filter found 0 solved posts in a sample where 23 of
  100 threads were actually solved.
- **Solved status is read from comments instead**, in priority order:
  1. the subreddit bot's "Congratulations… point" reply;
  2. its "[Solving comment](…)" summary;
  3. "Unable to award a point" (the poster solved it themselves);
  4. AutoModerator's "flaired your post as Answered!";
  5. AutoModerator's "edited your post because you've found your answer" (the answer is the poster's
     comment nearest in time, within 1 hour);
  6. a narrow fallback where the poster says "Answered!".
- **Data problems found:**
  - about 38% of r/tipofmytongue posts are `[removed]`;
  - about 28% of r/NameThatSong posts have no text (video-only posts);
  - comment counts are stale and post edits aren't archived;
  - the script crashed on Windows' default text encoding, so all file I/O is now UTF-8.
- **Filters:** require post text; drop r/NameThatSong's "Help Identify A Genre" and "Help Locate An
  Already Identified Song" flairs.
- **Extractor accuracy, checked by hand on 11 threads:** 9/11 precision and recall at first. The
  poster-text fallback misread "I hope this gets solved"; dropping it gave 10/11. The remaining miss
  (1hqsn5b) has its answer weeks later in an unrelated comment chain, and was fixed by hand.

## Nov 11–13 — Clue segmentation schema

- The plan was to have a cheap LLM split each post into clue fields, with lyrics as the priority.
  First, 3 posts were segmented by hand to settle the format.
- **Schema** (`labels/segmentation_schema.json`):
  - Every clue is an exact substring of the post, so labels can be checked mechanically.
  - Fields: lyrics (with alternatives), title, artist (`similar` / `clue` / `not`), genre (optionally
    negated), era (start/end years), language, vocals, topic, excluded songs.
- **Design changes during review:**
  - No certainty flag on lyrics; all lyrics are treated as possibly misheard.
  - Artist "guess" merged into "similar".
  - A `title` field added.
- **The LLM segmenter was never built.** Hand segmentation is the input for every system, which
  matches the pitch's plan to receive queries "pre-segmented".

## Nov 13 — Blind sample ranking

- A model given only the segmented clues (no post text, no answer) guessed a top 5 for 10 queries,
  graded 0–3.
- **It found 2 of 10 answers, both from non-lyric clues.** It missed every lyric query, even though
  the remembered lyric is really in the song (Cruel Summer, Your Wildest Dreams, Heavy). This is the
  motivation for phonetic matching.

## Nov 27–28 — Selecting the test queries

- Pulling 600 posts per subreddit gave 83 solved candidates (saved as
  `tot_data/candidates_all83.jsonl`).
- **Excluded:** humming or audio-only queries, melody-only descriptions, non-songs (game and film
  music), non-English songs, and threads that weren't really solved.
- **Selected for variety** in clue type (accurate lyrics, misheard lyrics, no lyrics), era (1960s to
  2020s) and genre.
- **Extractor bugs found and fixed:** self-solved posts misread (1hqzgaq, 1hrv8pn, 1hsb122); a
  "still searching" thread (1hrimsu); a song-recognition bot's reply (1hs2q7n).
- **Too few lyric queries.** 12 of 37 records had no lyrics. Strong lyric posts are rare, about 2 per
  100 posts per subreddit, so extra posts were pulled from March and April 2025 (adding `--after` /
  `--before` flags). 7 no-lyric queries were replaced with lyric ones.
- Instrumental answers were dropped (Sarabande; the Black and Yellow instrumental).
- **Result:** 35 queries (`tot_data/queries_35.jsonl`), each hand-segmented
  (`labels/segmentation_baseline.json`). The 35 cover both the B tier's 25 and the A− tier's 35.
- **Segmentation rule from review:** the artist field must not stand in for other clues (e.g. "sounds
  like a Fallout song" is not an artist clue).

## Nov 28 — LLM ranking harness

- `llm_rank.py` sends each query's segmented clues (never the post text or the answer) to an OpenAI
  model and gets back a top 10 through strict structured output. The prompt lives in
  `prompts/llm_rank.md` so it can be edited without touching code.
- **Covers and remixes are allowed** as separate suggestions; the first prompt banned them.
- **Each suggestion has a one-sentence `reason`** generated before its title, then thrown away. Making
  the model justify first is meant to improve the suggestion itself.
- Model: `gpt-6.1-terra`. A typo in the model name (`gpt-6.1-tera`) caused a 404 at first.

## Nov 28 — Choosing the evaluation approach

- **Pooled judgments alone are risky:** the new system may surface songs no baseline found.
- **Pool completion fixes this:** grading every unjudged song in our system's top 10 makes the @10
  metrics fair.
- **Each query has one confirmed answer**, so known-item metrics (MRR, Success@10, the answer's rank)
  are the primary measures. nDCG@10 is secondary, because grade-1 ("matches some clues") is
  subjective.
- Plan: report results by clue type, and use the LLM as a pool source rather than a scored system.

## Nov 29–30 — Corpus and answer coverage

- **Corpus:** the most-viewed English songs from the Kaggle dataset
  `carlosgdcj/genius-song-lyrics-with-language-information`, with `[Chorus]`-style headers removed.
  Built in a Kaggle notebook, since the full dataset is several GB.
- **The dataset effectively ends in 2021:** 8,773 songs from 2021, 1,402 from 2022, 19 from 2023.
- **Answer coverage:**
  - 200k corpus (view cutoff 5,285): 18 of 35 answers present.
  - 400k corpus (cutoff 1,796): 23 of 35.
- **The 12 missing answers, after searching the full dataset:**

  | Reason | Songs | Fix |
  |---|---|---|
  | On Genius, too few views | I'll Catch You (359 views), Inside (314), Doctor Who (101) | force-included |
  | Released after the dataset (2024) | Beautiful Things, Love Me Not, Neverender | query replaced |
  | Not on Genius at all | You Jerk, Judas Iscariot, Twitching Heart, Darkness, Andalusia | query replaced |
  | Not on Genius, and non-English | Nauji Metai (Lithuanian) | query replaced |

- **Force-include:** `kaggle_400k_code` keeps a set of answer song ids regardless of views, and still
  writes exactly 400k songs.

## Nov 30 – Dec 1 — Replacing 9 queries

- 9 queries had answers that can't be in the corpus, so they were swapped for solved posts from 2021,
  which is inside the dataset's range.
- **The extractor had to learn 2021 wording.** The subreddit's bot had a different name
  (`TipOfMyCircuitBoard`) and phrasing ("Click here for a link to the answer!", "You cannot award a
  point to yourself"). The first 2021 pull found 5 candidates; after the fix it found 33. The 2025
  outputs stayed byte-identical.
- **Pulls:** 300, then 600, then 1,200 posts per subreddit, giving 134 candidates.
- **Screening:** a script ranked candidates by quoted-lyric signals; promising posts were read in full;
  each answer was looked up in the corpus by hand.
- **Five more answers were force-included:** My Stop, I Don't Want to Talk About It (Everything But
  The Girl), Your Life and Mine, and two versions of This Is My Ringtone.

  | Removed | Replacement | Answer |
  |---|---|---|
  | 1hrba02 | ko5d7z | Bright Lights Bigger City — CeeLo Green |
  | 1hrfuw4 | koeig8 | How Soon Is Now? — The Smiths |
  | 1hrgfx3 | kr9zx1 | Pong Dance — Vigiland |
  | 1hqvo2h | kokgfx | Drowning — Street Light |
  | 1hqvsmc | kor25b | This Is My Ringtone — Parry Gripp |
  | 1hr9yb5 | kodb36 | My Stop — Lacrosse |
  | 1itln51 | koq6iu | Your Life and Mine — Just Surrender |
  | 1jomeip | kowoau | I Don't Want to Talk About It — Everything But The Girl |
  | 1hqstu9 | krn60j | Just a Friend — Biz Markie (no-lyric query) |

- **Manual fixes:**
  - **kowoau:** the post contained "SOLVED: … by Everything but the girl", which would hand BM25 the
    answer. That line was removed.
  - **kokgfx:** the extractor picked the wrong comment; the answer was set by hand.
- **Result:** all 35 answers are in the corpus. 32 queries have lyric clues and 3 have none (1hqsn5b,
  1hqrrcz, krn60j).

## Dec 2 — LLM pool run and matching to the corpus

- `gpt-6.1-terra` ran on all 35 queries.
- **The LLM's suggestions had to be mapped to corpus ids.** It only returns a title and an artist.
  Two near misses had the right title but the wrong artist (The Get Up Kids' "I'll Catch You";
  Mick Jenkins' "Drowning"), so matching requires both to match.
- **How suggestions are matched:**
  - Comparison ignores case, punctuation, accents, a leading "The" and "featuring…", and handles
    Genius's title quirks (parentheses merged into the title, dropped apostrophes, mangled non-ASCII
    such as "Cline Dion").
  - A suggestion that's missing from the corpus becomes `null`.
  - An acoustic or alternate version falls back to the original song; repeats of an id become `null`.
- **295 of 345 suggestions matched.** The rest are songs the corpus doesn't have (mostly covers and
  novelty songs).
- **Result:** the answer is ranked first for 5 of 35 queries and in the top 10 for 7; MRR 0.160.
- **Answer text doesn't always match the corpus** (Genius credits "quinn" as `osquinn`, and files
  "Dance Floor Anthem" under a longer title), so the qrels should pin each answer to its corpus id by
  hand.

## Dec 2–3 — BM25 baselines

- `bm25_baselines.py` writes two runs (top 100 per query):
  - `bm25_raw`: the post title and body as written, searched over title + artist + lyrics.
  - `bm25_lyrics`: the hand-segmented lyric spans, searched over lyrics only. The 3 no-lyric queries
    get an empty ranking.
- **Settings:** k1 1.2, b 0.75. No stopword removal, because lyric fragments ("I am here on my own")
  are almost all stopwords. Apostrophes are dropped so "don't" matches "dont".
- **Library:** first a hand-written implementation, checked against the formula on a toy corpus.
  Then swapped for the `bm25s` library for credibility and on-disk index caching. Its top-10s were
  identical except for one tie between equal scores.
- **Results (answer rank):**

  | System | Ranked first | In top 10 | In top 100 | MRR@10 |
  |---|---|---|---|---|
  | LLM | 5 | 7 | 7 | 0.160 |
  | BM25, raw post | 0 | 1 | 2 | 0.014 |
  | BM25, lyrics only | 5 | 9 | 13 | 0.163 |

  The LLM and lyric BM25 succeed on different queries (only 1 shared top-10 hit), so pooling both
  covers 15 of the 35 answers.
- **The raw-post baseline is swamped by non-song pages** (reviews, interviews, poems) that match
  words like "song", "disco" and "upbeat".

## Dec 3 — Environment and automated corpus build

- Project managed with `uv` (`pyproject.toml`, `uv.lock`).
- `build_corpus.py` pushes the corpus script to Kaggle as a private script, waits for it to finish,
  downloads `corpus_400k.csv`, and rebuilds the BM25 indexes. `clean_data.py` deletes those
  generated files (~1.8 GB) so they can be rebuilt on demand.
- The old 200k and one-off force-include notebook scripts were retired (kept in git history).

## Dec 4 — Removing non-song pages from the corpus

- **Genius hosts many pages that aren't songs.** In the raw-post run, 146 of 350 top-10 slots went to
  pages tagged `misc`.
- **What `misc` contains** (10,270 pages): poems and books (Shakespeare, Dickinson, the Bible),
  TV scripts, stand-up, and Genius's own meta pages.
- **Non-song pages outside `misc`:**
  - Genius-run translation accounts (4,568 English translations of K-pop and Latin songs, plus
    French, Portuguese, Polish and other translation and romanization accounts);
  - editorial accounts (Genius, Rap Genius, Country Genius, Rap Critic reviews, quizzes).
- **Heuristics that were tested and rejected:**
  - long lines, which mark prose — too noisy, because many real songs are transcribed without line
    breaks;
  - title keywords ("Review", "Interview") — these would remove real songs.
- **Filter added to the corpus script:** drop the `misc` tag and those named accounts; force-included
  answers are always kept, and the corpus refills to 400k with real songs.
- **Effect, measured on the current corpus:**
  - 15,167 pages would be removed;
  - no answers or LLM suggestions are affected;
  - 205 of 350 raw-post top-10 slots would be cleared, and 11 of 320 lyric-run slots.
- **Known residue:** some non-song pages remain under ordinary genre tags (interviews, essays), with no
  reliable way to flag them.

## Dec 5 — Rebuilding the corpus without non-song pages

- **First real run of `build_corpus.py`:** the Kaggle push, the run, the download and the index
  rebuild all worked first try.
- **New corpus** (758 MB, down from 822 MB):
  - 400,000 unique songs; minimum 53 views;
  - tags: rap 141,574, pop 124,917, rock 95,937, R&B 26,575, country 10,997, no `misc`;
  - no Genius translation or editorial accounts remain;
  - all 8 force-included answers are present, and all 35 answers keep the same corpus ids.
- **LLM run re-matched without new API calls:** 297/345 suggestions now match, up from 295. Two
  suggestions were previously below the view cutoff: "Fall" (Clay Walker) and "The Heat Is On"
  (Agnetha Fältskog).
- **Results after the rebuild:**

  | System | S@1 | S@10 | S@100 | MRR@10 |
  |---|---|---|---|---|
  | LLM | 5 | 7 | 7 | 0.160 |
  | BM25 raw | 0 | 1 | 3 | 0.014 |
  | BM25 lyrics | 5 | 8 | 13 | 0.160 |

- **Why lyric BM25 lost one top-10 hit:** in 1hqrxvo the answer slipped from rank 10 to 11, below a
  newly admitted real song ("Do You Remember Once Upon a Time" by Montell Jordan). Other ranks moved
  by a few places, as idf and average document length shifted.
- **Raw-post BM25 is still near zero.** Its failure was never mainly non-song pages: long
  conversational posts match on common words. This is what the segmented system needs to beat.

## Dec 5 — Relevance judgment harness

- **Scale** (from the pitch): 3 = the confirmed song, 2 = another version of it, 1 = a different song
  matching some clues, 0 = no match.
- **Answers pinned to corpus ids:** `answer_corpus_id` was added to every query in `queries_35.jsonl`. All 35
  were checked by hand, including the two that title/artist matching can't find (osquinn's
  "i hate it here" and Good Charlotte's "Dance Floor Anthem", which Genius files under a longer title).
- **`llm_judge.py` grades the pool with an LLM, ten songs per request:**
  - the pool is the top 10 of the LLM, raw BM25 and lyric BM25 runs: 924 songs to grade, plus the 35
    answers (19–30 per query);
  - the answer is always graded 3 without the model;
  - the judge sees the full post, the confirmed answer (so it can recognise covers and remixes as 2s),
    and each song's title, artist, year, tag and lyrics (capped at 3,000 characters);
  - grades 0 and 1 are judged against the description, not against similarity to the answer;
  - songs are sorted by corpus id within a request, so the judge can't tell which system or rank a
    song came from;
  - each grade has a one-sentence reason, saved in `labels/judgments.jsonl` for auditing, and TREC qrels
    are written to `labels/qrels.txt`;
  - already-judged songs are skipped, so pool completion for a new system only grades its new songs.
- **First 200 grades, and tightening grade 1:**
  - The first prompt counted any one "distinctive clue" as enough for a 1, including era + genre +
    vocals. 118 of 200 songs got a 1. Examples: 26 of 27 songs for the "I can't breathe… drown" rap
    query, Regina Spektor's "Hero" for a disco query, and every Barry White song.
  - So many 1s would make nDCG unable to separate systems.
  - The revised prompt requires two things for a 1: a close match on the most specific clue (usually
    the remembered lyric, in a similar role such as a repeated hook), and no conflict with the other
    firm clues (vocalist, era, genre, language). When unsure, choose 0.
  - Re-grading the same 200 gave 178 0s, 20 1s, one 2 (Love Spit Love's cover of "How Soon Is Now?")
    and one 3 ("This Is My Ringtone 2011", another page of the answer song, which the Reddit solver
    linked). Every 1 kept by the new prompt had also been a 1 before.
  - The remaining 1s look right: songs with the exact remembered hook ("Don't wanna talk about it",
    "It's alright") and matching vocals and era.
  - Spot-check errors: Chant Moore was called a female singer and dropped to 0; Dax's "I Can't Breathe",
    a rap song repeating the line, got 0, which is arguably too strict.
- **Bug caught:** the queries file already had an `answer_id` field (the Reddit comment id), so the
  corpus id was renamed `answer_corpus_id` to avoid a duplicate JSON key.
- **All 924 pooled songs graded** with the tightened prompt: 838 0s, 83 1s, two 2s (Love Spit Love's
  cover of "How Soon Is Now?" and Mario's "Just a Friend 2002") and one extra 3. 26 of 35 queries have
  at least one 1. A spot check of 12 random 1s found mostly close hook matches; two were generous
  sound-alikes ("there upon a rainbow" for "once upon a dream", "Michelle" for "Giselle").

## Dec 6 — Scope changes and the evaluation script

- **Dropped from the rubric:**
  - force-including each answer's known versions;
  - tagging queries as accurate-lyric, misheard-lyric or no-lyric;
  - separate written narratives. The original post serves as each query's narrative, and the
    judge already reads it.
- **`evaluate.py`:** nDCG@10 (linear gain, log2 discount, as in trec_eval), MRR@10 of the grade-3
  song, and Success@10 over all 35 queries.
  - Unjudged songs and suggestions not in the corpus count as 0.
  - Queries a run returns nothing for score 0. Lyric BM25 has no input for the 3 no-lyric queries.
  - `judged@10` shows pool coverage; all three baselines are at 100%.
- **Baselines scored against the qrels:**

  | System | nDCG@10 | MRR@10 | S@10 |
  |---|---|---|---|
  | LLM top 10 | 0.298 | 0.160 | 7/35 |
  | BM25 raw | 0.058 | 0.043 | 2/35 |
  | BM25 lyrics | 0.262 | 0.181 | 8/35 |

- **Why these differ from the earlier answer-id numbers:** the qrels also grade "This Is My Ringtone
  2011" as a 3 (another page of the kor25b answer). Both BM25 runs rank it in their top 10, which adds
  a hit to each.

## Dec 8 — Segmented system (lyric BM25 + era/genre boost)

- **Checking the clues against the answers first:**
  - era clues: 21 queries; the answer's Genius year is inside the stated range for 16, and for 17
    within ±2 years;
  - genre clues: the corpus has only five tags (rap, pop, rock, rb, country), and most clues are
    other words (disco, emo, screamo, electro, soul, indie). Literal tag names match the answer 8
    times out of 10, counting negations.
  - Genius tags are noisy: CeeLo's disco song is tagged rap, and Suicide Commando's "screamo/metal"
    song is tagged pop. So the boosts are mild tiebreakers, not filters.
- **Design decisions in `segmented.py`:**
  - **Multiplicative:** `bm25 × (1 + w_era·in_era) × (1 ± w_genre·tag_match)`. This works the same at
    any score size, and a boost can only reorder songs that already match the lyrics. Raw additive
    boosts and hard filters were rejected.
  - **Whole corpus:** bm25s `get_scores` gives a score for every song, and the boost is applied as a
    vectorized step, so no top-k cutoff can hide the answer.
  - **Era:** a match is a year within 2 of any era clue's range, with open-ended ranges allowed.
  - **Genre:** only clues that literally name a tag count. Mapping descriptive genres ("emo" to rock)
    is left to the A-tier query expansion, so that step can be measured on its own. A negated genre
    is a penalty.
  - **Weights:** hand-set at 0.25 each. No-lyric queries still return nothing.
- **Sanity check:** with both weights at 0, the output matches `bm25_lyrics` exactly, apart from the
  order of tied songs (duplicate pages).
- **Result:** Success@10 rose from 8 to 11 and MRR@10 from 0.181 to 0.221. Every changed query
  improved, and none got worse:
  - How Soon Is Now? 18 → 3; Your Wildest Dreams 11 → 2; What You Waiting For? 25 → 2;
  - Beast 10 → 7, Pong Dance 55 → 24;
  - three answers entered the top 100.
- **Weight sweep** (0–1.0 for each weight): any era weight from 0.1 to 0.5 gives 11/35. Genre alone
  adds one hit (9/35). An era weight of 1.0 starts to hurt MRR (0.199–0.207), so 0.25 is not a lucky
  pick.
- **Pool completion:** 86 new songs graded (71 0s, 14 1s, one 2), for 1,045 qrels in total. The
  baselines' nDCG dropped slightly, because the new 1s raise each query's ideal score.

  | System | nDCG@10 | MRR@10 | S@10 |
  |---|---|---|---|
  | LLM top 10 | 0.286 | 0.160 | 7/35 |
  | BM25 raw | 0.057 | 0.043 | 2/35 |
  | BM25 lyrics | 0.254 | 0.181 | 8/35 |
  | **BM25 segmented** | **0.307** | **0.221** | **11/35** |

## Dec 9 — Phonetic system (phoneme trigrams + era/genre boost)

- **Corpus rebuilt from scratch** with `build_corpus.py` (about 10 minutes on Kaggle). Re-running both
  baselines and the segmented system gave identical metrics; the only differences in the run files
  were the order of exactly tied songs below rank 10. The results above still stand.
- **Phoneme conversion (`phonemes.py`):** CMU Pronouncing Dictionary, first pronunciation, stress
  digits removed (a mishearing keeps the sounds, not the stress), unknown words skipped.
  - The word tokenizer drops apostrophes, but CMU keys keep them (`don't`, not `dont`), and dropping
    them turns `i'm` into `im`, which CMU reads as "ihm". So phonemes use their own tokenizer that
    keeps apostrophes, falls back to the apostrophe-free or apostrophe-restored spelling, and maps
    `im` to `i'm`.
  - Stretched words (`oooo`, `alriiight`) are squeezed to `o` and `alright` before giving up. This is
    counted separately, because it goes slightly beyond plain dictionary lookup.
  - **Trigrams run across word boundaries**, because misheard lyrics often split words differently
    ("osama" vs "oh some a"). Each lyric fragment and alternative is converted on its own, so no
    trigram spans two fragments.
- **CMU coverage:**

  | | Words | CMU | Squeezed | Unknown |
  |---|---|---|---|---|
  | Query lyric spans | 347 | 96.8% | 1.4% | 1.7% |
  | Corpus lyrics | 145.8M | 97.0% | 0.1% | 3.0% |

  Unknown query words: raa ×2, atch, sharurararara, honeybun, nananana. Unknown corpus words are
  mostly slang and contractions (gon, tryna, ayy, i'ma, finna, shawty), which is what the A− G2P
  fallback is for.
- **Index (`phonetic.py`):** bm25s needs every song's token list in memory at once, about 430M
  trigrams (1,076 per song), too much for an 8.6 GB laptop. So the index is built directly: a
  trigram's id is fixed by its three phonemes (39³ = 59,319 possible), each song's trigram counts go
  into a sparse songs × trigrams matrix, and the Lucene BM25 weights (k1 1.2, b 0.75) are computed in
  chunks. Build: 3 minutes, 2.7 GB peak memory, 1.7 GB on disk. A query is one sparse
  matrix-vector product over all 400k songs, then the existing `boost()` from `segmented.py`
  (0.25 / 0.25).
- **Checked against bm25s:** on the first 2,000 corpus songs, indexed by bm25s from the same trigram
  tokens, the largest score difference over all queries is 1e-5 (float32 rounding).
- **Results** (nDCG is provisional: only 30% of the phonetic top 10 is judged, and unjudged songs
  count as 0. MRR and S@10 are exact, since every answer is judged):

  | System | nDCG@10 | MRR@10 | S@10 |
  |---|---|---|---|
  | BM25 lyrics | 0.254 | 0.181 | 8/35 |
  | BM25 segmented | 0.307 | 0.221 | 11/35 |
  | **BM25 phonetic** | *0.331* | **0.333** | **14/35** |

- **Answer ranks that changed against segmented:** 7 better, 4 worse.
  - Better: How You Love Me Now >100 → 1; Rescue Me >100 → 1; Drowning 27 → 1; Heavy 4 → 1;
    Cruel Summer 32 → 7; How Soon Is Now? 3 → 2; The Crystal Lake >100 → 27.
  - Worse: Beast 7 → 20 (the only lost top-10 hit), Bright Lights Bigger City 46 → 55, Pong Dance
    24 → 28, Die Motherfucker Die 94 → >100.
- **Not all of the gain is phonetic.** Trigrams that cross word boundaries also encode word order,
  which word BM25 ignores. Cruel Summer ("osama, I am here on my own" for "out here on my own") is a
  real sound-alike win, but "don't ever let me go" and "how can you love me now" are accurate lyrics
  that probably gained from phrase order. A word-bigram BM25 run would separate the two effects.
- **`build_corpus.py` now also builds the phonetic index**, so one command regenerates every file
  `clean_data.py` deletes.
- **To do:** pool completion for `runs/bm25_phonetic.jsonl` (needs the OpenAI key) before reporting
  its nDCG; a weight sweep for the boost.

## Dec 10 — Pool completion for the phonetic system

- **225 new songs graded** from the phonetic top 10: 201 0s, 22 1s and two 2s. The 2s are covers of
  the koeig8 and 1hqrw9j answers that the phonetic run found. Qrels now total 1,270.
- **Final B / B+ results** (all runs 100% judged in the top 10). Every nDCG fell slightly, because the
  new 1s and 2s raise each query's ideal score.

  | System | nDCG@10 | MRR@10 | S@10 |
  |---|---|---|---|
  | LLM top 10 | 0.276 | 0.160 | 7/35 |
  | BM25 raw | 0.055 | 0.043 | 2/35 |
  | BM25 lyrics | 0.247 | 0.181 | 8/35 |
  | BM25 segmented | 0.295 | 0.221 | 11/35 |
  | **BM25 phonetic** | **0.373** | **0.333** | **14/35** |
- **Phonetic index rebuilt locally** (`phonetic.py --build`, about 4.5 minutes): 230.6M nonzeros and
  97.0% CMU coverage, the same as the Dec 9 build. The rebuilt run scores identically. One query's top
  10 and five deeper rankings differ only in the order of tied songs.
- **Phonetic boost sweep** (MRR and S@10 are exact; nDCG is only fully judged at 0.25 / 0.25):
  - **With no boost, phonetic BM25 already beats word BM25 on lyrics:** S@10 10 vs 8, MRR 0.238 vs
    0.181.
  - The era boost does most of the rest. Any era weight from 0.25 to 1.0 gives 14/35, and 0.1 gives
    13/35. Genre on its own adds one hit (11/35) and a little MRR on top of era.
  - Results are flat from 0.25 to 0.5: the best MRR is 0.336 (era 0.5–1.0, genre ≥ 0.25), against
    0.333 at the defaults. The shared 0.25 / 0.25 weights are kept, with no per-system tuning.

## Dec 16 — Dropping featured artists from the metadata index

- **The A− metadata document originally included featured artists.** The point was to let a clue that
  names a guest performer reach the song, since Genius keeps guests in a separate `features` column
  that the corpus doesn't keep.
- **No query in the test set could use it:**
  - no answer depends on a featured artist;
  - all 15 artist clues are "sounds like" comparisons, descriptions ("a Canadian band") or exclusions
    ("not MCR"), and none names the real performer;
  - only 409 of 400k titles contain "feat.".
- **Removed from the contract** rather than rebuilding the corpus to index a field with no measurable
  effect.
- **Noted for the metadata system:** putting "similar" artist names into a metadata BM25 query would
  boost songs *by* those artists, which are wrong by definition. Those mentions need to be left out,
  or tested both ways.

## Dec 16 — Metadata BM25 combined with the lyric score

- **Metadata document per song:** title, artist, Genius tag and decade ("1980s"), indexed with the same
  sparse BM25 code as the phonetic index. `phonetic.bm25_weights` now takes its vocabulary size from
  the matrix.
- **Metadata query:**
  - always: title guesses, non-negated genres, and the decades each era clue covers (open ends clipped
    to 1950–2029);
  - optional and tuned: topic phrases (which can match titles: "Doctor Who", "drowning") and "sounds
    like" artists;
  - always left out: vocals clues (no metadata field describes the singer), negated genres, ruled-out
    artists.
- **Weighted sum:** `lyric / max(lyric) + w · meta / max(meta)`, applied to both word lyric BM25 and phonetic
  BM25. Unlike the multiplicative boost, a song with no lyric match can now rank on metadata alone.
- **Tuning:** a grid of 1,800 settings per lyric score: k1 (0.3–1.5), b (0–1), topic on/off, similar
  artists on/off, query stopwords on/off, and w (0–1.0).
  - The objective is MRR@10, with ties broken by MRR@100; both are exact.
  - A leave-one-out estimate is reported, because 35 queries leave no held-out set.
  - The first grid peaked at w = 0.5, between grid points, so 0.4 and 0.7 were added and the search
    re-run (8 minutes).
- **Tuning findings:**
  - **Topic phrases and similar artists never help.** No top setting uses either. This confirms that
    "sounds like Blink-182" pulls in Blink-182's own songs.
  - **k1 barely matters.** Almost every term appears once in a metadata document, so with b = 0 the
    weight just scales and normalization cancels it. b = 0 (no title-length penalty) is slightly
    better.
  - Chosen for both: k1 1.5, b 0, no topic or artists, w 0.7.
  - **Tuned in-sample vs leave-one-out:** words + metadata MRR@10 0.246 vs 0.207, phonetic + metadata 0.329 vs
    0.327. The words + metadata gain over the boost (0.221) disappears out of sample.
- **Pool completion:** 239 new songs graded (218 0s, 19 1s, two 2s). The OpenAI credits ran out
  before the last request; its 4 songs for 1joy7xy were graded after a top-up (all 0, so no metric
  changed). Both metadata runs are 100% judged. Qrels: 1,509.

  | System | nDCG@10 | MRR@10 | S@10 |
  |---|---|---|---|
  | BM25 segmented (word + boost) | 0.289 | 0.221 | 11/35 |
  | Words + metadata BM25 | 0.292 | 0.246 | 11/35 |
  | **BM25 phonetic (phonetic + boost)** | **0.364** | **0.333** | **14/35** |
  | Phonetic + metadata BM25 | 0.342 | 0.329 | 13/35 |

- **Metadata BM25 does not beat the hand-set boost.** It ties on word lyrics, and only in-sample; on
  phonetic it is slightly worse.
  - Gains: answers that were already near the top move to #1 (How Soon Is Now?, Your Wildest Dreams).
  - Losses: Cruel Summer drops out of the phonetic top 100 (7 → none), and Pong Dance and The Crystal
    Lake drop out too. The additive metadata score lets songs with no lyric match but a matching title
    or decade outrank them, e.g. songs titled like the "Out here on my own" title guess.
  - BM25 also can't express "not rock" or "not rap", which the boost penalizes.
- **The no-lyric queries didn't gain** either. Title, genre and decade alone are too generic to find
  the answer among 400k songs.

## Dec 16: query expansion (A2)

- **Why:** people describe genre and era in words the corpus doesn't have ("screamo", "late 90s",
  "5 years back"), but Genius has only five tags and a year. Before this, only genre clues naming a tag
  exactly counted, so 9 of the 19 queries with genre clues got no genre boost ("electronic",
  "screamo", "soul", "indie pop", ...). Era ranges were resolved by hand.
- **`expansion.py`:**
  - **Genre:** a hand-built table listing the descriptive terms for each Genius tag. Broad terms are
    listed under several tags ("disco" under pop and r&b; "acoustic", "singer songwriter" under pop,
    rock and country). Terms are matched longest first, so "pop punk" → rock, not pop. A negated
    clue's tags are penalised and removed from the boosted set ("acoustic, not pop" → rock, country).
    The table was written from general genre knowledge before looking at the answer songs' tags.
  - **Era:** a rule parser over the era clue text: year ranges, decades with early/mid/late
    (0–3, 3–6, 6–9), "post/before" a year, "old" → before 2000, "older" opens the start, and
    "recent" / "N years back" relative to the post's year. Mentions in one clue merge into one span.
  - It agreed with the hand ranges on most clues. The differences: early/late are a year tighter,
    "between 2009-2012" gets its start back (the hand record had it open), and "around 5 years back"
    becomes 2016 instead of "up to 2016".
- **Plugged in** via `--expand genre era` on `segmented.py` and `phonetic.py`, which replaces the hand
  clues before the same 0.25/0.25 boost. Without the flag the runs are unchanged (word run identical;
  phonetic top 10s identical, only float ties below rank 10 reorder).
- **Pool completion:** 98 new songs (expanded runs plus genre-only/era-only ablations), 89 0s and 9
  1s. Qrels: 1,607. The new 1s raise the ideal DCG for their queries, so the existing runs' nDCG
  dips slightly (segmented 0.289 → 0.288, phonetic 0.364 → 0.361).

  | System | nDCG@10 | MRR@10 | S@10 |
  |---|---|---|---|
  | Segmented | 0.288 | 0.221 | 11/35 |
  | + genre expansion | 0.288 | 0.221 | 11/35 |
  | + era expansion | 0.288 | 0.226 | 11/35 |
  | + both | 0.289 | 0.226 | 11/35 |
  | Phonetic | 0.361 | 0.333 | 14/35 |
  | + genre expansion | 0.376 | 0.333 | 14/35 |
  | + era expansion | 0.362 | 0.351 | 15/35 |
  | **+ both** | **0.377** | **0.351** | **15/35** |

- **Findings:**
  - **Genre expansion only improves nDCG.** It lifts grade-1 songs (same-style songs) into the top 10
    for "indie" and "emo ish" queries but moves no answer.
  - **Era expansion moves answers, via tighter ranges.** kr9zx1 ("around 5 years back"): the answer
    enters the phonetic top 10 at #8. koeig8 ("80s or early 90s"): #2 → #1. Both come from narrower
    windows that drop competing songs.
  - The gains are small, a single query for S@10, so they need the bootstrap test (A1) before being
    called real.

## Dec 16: expansion audit against real posts

- **Source:** the 4,166 raw posts in `tot_data/raw/` (r/NameThatSong and r/tipofmytongue, 2021 and
  2025), minus the 35 test posts so the table isn't fitted to the test set.
- **Genre vocabulary:** NameThatSong's flairs and term counts across the posts. Frequent terms that
  were missing: rapper/rapping, phonk, lofi, funky, electronica, jazz, blues, gospel/christian/worship,
  reggae/dancehall/latin, drum and bass, hardstyle, industrial, nightcore. Added all of them.
  Unmappable and left out: classical, piano, instrumental, orchestral, soundtrack, anime, ambient,
  chill (no lyrics, or no matching tag: soundtrack probe artists were 63% rap, because of Hamilton).
- **Tag check:** each style's tags were checked against the corpus, as the tag distribution of songs by
  6–10 well-known artists of that style. A term lists every tag with ≥ 20% of those songs. Corrections
  this caused:

  | Term | Was | Corpus (probe artists) | Now |
  |---|---|---|---|
  | gospel | r&b | pop 63%, r&b 35% | pop, r&b |
  | christian / worship | (none) | pop 60%, rock 40% | pop, rock |
  | doo wop | r&b | pop 71%, rock 18% | pop |
  | folk | country, rock | rock 73%, pop 23% | rock, pop |
  | singer songwriter / acoustic | pop, rock, country | rock 54%, pop 41% | rock, pop |
  | disco | pop, r&b | pop 50%, rock 26%, r&b 24% | pop, rock, r&b |
  | funk | r&b | r&b 51%, rock 25%, pop 23% | r&b, rock, pop |
  | ballad | 4 tags | (a song form, not a genre) | dropped; "power ballad" → rock, pop |

  Confirmed as they were: EDM/house/trance → pop (95%+), grunge/metal/punk/emo → rock (91–100%), soul
  → r&b (84%), hip hop → rap (97%), country → country (95%), indie and alternative → rock (80%+).
- **Era phrasing** in 2,590 music posts. Decades are by far the most common (382 posts), then year
  ranges (60), "around 2005" (44), "recent" (45), "N years ago" (33 digit, 4 spelled out), "a few
  years ago" (21), "70s/80s" pairs (23), "the last N years" (13) and "early-mid" (12). Added: short
  ranges ("2012-14"), "70/80s", "early-mid 2000s", spelled-out decades, before/after/since a decade,
  spelled-out counts and "four to six years ago", "the last few years", "this/last year", "oldies"
  → before 1980, and "no older than" (which used to open the wrong end). "When I was a kid" and
  "modern" are too vague to map without the poster's age, so they're left out.
- **Effect on the test set:** two genre clues changed ("acoustic, singer songwriter" loses country;
  "disco" gains rock). No era clue changed. Segmented + expansion nDCG@10 0.289 → 0.291; phonetic
  + expansion unchanged (0.377 / 0.351 / 15/35). No new songs to judge.

## Dec 16: grapheme-to-phoneme fallback (A−2)

- **Before:** words missing from CMU were skipped: 1.7% of query lyric words (6 of 347) and 3.0% of
  corpus lyric words (4.3M tokens, 246k distinct, mostly slang: gon, tryna, ayy, shawty, ridin).
- **Model:** g2p_en's pretrained seq2seq GRU, trained on CMU so it outputs the same ARPAbet phones.
  `g2p.py` runs it on batches of words with numpy, reading the weights straight from the package:
  `import g2p_en` downloads NLTK data (a POS tagger for homographs in sentences) that single-word
  prediction doesn't need. Batched output matches word-by-word output. As a sanity check it matches
  CMU exactly on 72% of dictionary words (stress ignored), typical word accuracy for G2P.
- **Dropped g:** the first build showed 17% of the G2P tokens were "-in'" forms whose "-ing" word is
  in CMU, and the model mispronounced many ("smokin" → S K AH M IH N). They now use the "-ing"
  pronunciation, as a spelling variant like "dont" → "don't", so "ridin'" in lyrics also matches
  "riding" typed in a query.
- **Lookup order:** CMU → apostrophe variants → squeezed letters → dropped g → G2P. The build counts
  every corpus word first and predicts all missing ones in one batched run (87 s for 243k words).
- **Coverage:**

  | | Query lyric words | Corpus lyric words |
  |---|---|---|
  | CMU (incl. apostrophe variants) | 336 (96.8%) | 141,350,198 (97.0%) |
  | Squeezed letters | 5 (1.4%) | 86,181 (0.1%) |
  | Dropped g | 0 | 716,458 (0.5%, 3,310 distinct) |
  | G2P | 6 (1.7%) | 3,608,152 (2.5%, 242,766 distinct) |
  | Skipped | 0 (was 6) | 1 (was 4,324,611) |

  The query words G2P converts: raa ×2, atch, sharurararara, honeybun, nananana.
- **Index:** rebuilt (240M nonzeros, up from 231M; 1,127 trigrams/song, up from 1,076); `--check`
  still agrees with bm25s to 1.1e-5. The CMU-only runs are kept as `runs/bm25_phonetic_cmu.jsonl`
  and `runs/bm25_phonetic_expanded_cmu.jsonl`. `bm25_phonetic_metadata` was regenerated with the same
  tuned settings (not re-tuned). Pool completion: 79 new songs (72 0s, 7 1s). Qrels: 1,686.

  | System | nDCG@10 | MRR@10 | S@10 |
  |---|---|---|---|
  | Phonetic, CMU only | 0.360 | 0.333 | 14/35 |
  | Phonetic, + G2P | 0.354 | 0.318 | 14/35 |
  | Phonetic + expansion, CMU only | 0.376 | 0.351 | 15/35 |
  | **Phonetic + expansion, + G2P** | **0.383** | **0.351** | **15/35** |
  | Phonetic + metadata BM25, CMU only | 0.339 | 0.329 | 13/35 |
  | Phonetic + metadata BM25, + G2P | 0.343 | 0.327 | 13/35 |

- **Effect is small, as expected:** only 6 query words were missing, so the change is mostly on the
  song side. Answer ranks move by at most 2. The one MRR loss: How You Love Me Now drops 1 → 2
  behind Tyrese's "How You Gonna Act Like That". Its dropped-g words ("keepin'", "breakin'") now
  have phonemes, and the trigrams they form across word boundaries (IH_NG_L, NG_L_AH: "-ing love")
  match the query's "*something something* love me now". Songs gaining trigrams helps some queries
  and costs others.

## Dec 16: paired bootstrap test (A1)

- **`significance.py`:** a paired bootstrap on per-query scores. It resamples the 35 queries with
  replacement (100,000 times, seed 0), keeping each query's two scores together, and recomputes the
  mean difference. 95% CI = 2.5th–97.5th percentiles. p-value: the bootstrap distribution is shifted
  to mean 0, and p is the share of shifted means at least as far from 0 as the observed difference
  (two-sided; Sakai 2006's form). Queries with no lyric clue count (both systems score 0 or near 0).
- **The contract's test:** best system (phonetic + expansion, with G2P) vs best baseline. The B-level
  baselines are BM25 raw and BM25 lyric-only; lyric-only is the better one.

  | Comparison (nDCG@10 unless noted) | Means | Diff [95% CI] | p | W/L/T |
  |---|---|---|---|---|
  | **Phonetic + expansion vs BM25 lyrics** | 0.383 vs 0.243 | +0.140 [+0.053, +0.235] | **0.003** | 17/8/10 |
  | same, MRR@10 | 0.351 vs 0.181 | +0.169 [+0.064, +0.290] | 0.004 | 9/1/25 |

  The improvement is significant at 0.05 on both metrics.
- **Exploratory comparisons** (no correction for multiple tests, so read them as indications):

  | Comparison (nDCG@10) | Means | Diff [95% CI] | p |
  |---|---|---|---|
  | Phonetic + expansion vs LLM top-10 | 0.383 vs 0.259 | +0.123 [−0.037, +0.285] | 0.14 |
  | Phonetic + expansion vs segmented (word) | 0.383 vs 0.287 | +0.095 [+0.014, +0.187] | 0.03 |
  | Segmented vs BM25 lyrics (the boost) | 0.287 vs 0.243 | +0.044 [+0.002, +0.090] | 0.049 |
  | Phonetic + expansion vs phonetic (the expansion) | 0.383 vs 0.354 | +0.029 [−0.001, +0.065] | 0.08 |
  | Phonetic with G2P vs CMU only | 0.354 vs 0.360 | −0.006 [−0.034, +0.017] | 0.62 |

  - Phonemes beat words even with the boost on both (p 0.03).
  - The LLM is not beaten significantly: it wins or loses big on individual queries (15/14/6), so
    the variance is high. It is a pooling source in the contract, not a baseline, but worth stating.
  - Query expansion and G2P effects are within noise at 35 queries, as expected for their size.

## Dec 17: corpus report (B1) and report figures

- **`report.ipynb`** holds the corpus report and every chart for the report; each figure is also saved
  to `figures/`. The corpus is read in chunks (the laptop had under 1 GB free), so lyrics are never all
  in memory.
- **Corpus report:**
  - 400,000 songs by 58,092 artists; 145M lyric words (whitespace tokens), median 311 per song.
  - Views: median 4,976, max 17.6M. The view cutoff is 1,683 (down from 1,796 after the non-song pages
    were removed and the corpus refilled); all 8 force-included answers sit below it (minimum 53).
  - Years: median 2015, heavily recent (60% from 2010–2019). 3,169 songs from 2022–2023, since the
    dataset ends in 2021. 143 songs have an implausible Genius year (< 1900).
  - Tags: rap 35%, pop 31%, rock 24%, R&B 7%, country 3%. The mix shifts strongly with decade: pop and
    rock dominate before 1990, and rap rises to over 40% from the 2010s.
  - Most-represented artists are rappers (Lil Wayne 895, Juice WRLD 866, Gucci Mane 770).
  - The test answers span 1959–2020, mostly 1980s–2010s, so they're older than the typical corpus
    song: a recency-biased corpus doesn't favour them.
- **The rubric's corpus size (≈ 200k) is out of date:** we use 400k because the 200k corpus held only
  18 of 35 answers (Nov 29–30).
- **Charts:** corpus years with answer years, tags, tag mix by decade, views and lyric length, clue
  types, judgment grades and pool growth, main results, the step-by-step component chart, an answer
  rank heatmap (query × system), Success@k, per-query nDCG difference against the baseline, the
  bootstrap distribution, a forest plot of all comparisons, and phoneme coverage.
- **Small refactor:** `significance.bootstrap_means` now returns the resampled means so the notebook
  can plot the same distribution the test uses. Output unchanged.
- **New dev dependencies:** matplotlib, ipykernel, nbconvert.
