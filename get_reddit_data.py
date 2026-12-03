"""
Repeatable collection of solved song-identification posts from
r/tipofmytongue and r/NameThatSong via the Arctic Shift API.

No account, API key, or access application needed.

Usage:
  pip install requests
  python get_reddit_data.py
  python get_reddit_data.py --limit 10   # small test run
  python get_reddit_data.py --after 2025-03-01 --before 2025-04-01   # other window
"""

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

# ----------------------------------------------------------------------------
# CONFIG -- change these, never hardcode values elsewhere
# ----------------------------------------------------------------------------
CONFIG = {
    "subreddits": ["tipofmytongue", "NameThatSong"],
    "after": "2025-01-01",   # inclusive start of window (UTC)
    "before": "2025-05-01",  # exclusive end of window (UTC)
    "post_fields": "id,author,subreddit,title,selftext,created_utc,"
                   "link_flair_text,num_comments,url",
    "page_size": 100,        # API max per request
    "sleep_s": 1.0,          # polite delay between requests
    "max_retries": 5,
    # Link/video posts (common on r/NameThatSong) have no selftext; the
    # query would be the title alone.
    "require_selftext": True,
    # r/NameThatSong flair is a genre/request type, not solved status.
    "exclude_flairs": {
        "Help Locate An Already Identified Song/Album/Artist",
        "Help Identify A Genre",
    },
    # When OP marks a post solved by editing it, the edit isn't archived; the
    # answer is taken from OP's comment closest in time, if within this window.
    "edit_answer_window_s": 3600,
}

BASE = "https://arctic-shift.photon-reddit.com/api"
OUT = Path("tot_data")
RAW = OUT / "raw"

REMOVED = ("[removed]", "[deleted]")
# r/tipofmytongue's point bot; TipOfMyCircuitBoard is its pre-2022 predecessor.
TOT_BOTS = {"TipOfTheirTongue", "TipOfMyCircuitBoard"}
BOT_AUTHORS = {"AutoModerator", "FloodgatesBot", "RecognizeSong"} | TOT_BOTS
BOT_SIGNATURE = "I am a bot"

# Title tags like [TOMT][SONG][1990s]; tags containing digits are dates.
TITLE_TAG = re.compile(r"\[([^\]]*)\]")
SONG_WORDS = re.compile(r"\b(?:songs?|music|lyrics?|jingle|tune|melody)\b", re.I)

# Comments that mark a thread solved, strongest first: (signal, authors,
# body pattern); authors=None means OP. OP's free-text "solved" isn't used
# because phrases like "I hope this gets solved" make it unreliable.
SOLVE_SIGNALS = [
    # reply to the solving comment
    ("bot_point", TOT_BOTS, re.compile(r"^Congratulations\b")),
    # top-level; links the solving comment's id
    ("bot_summary", TOT_BOTS,
     re.compile(r"^\[(?:Solving comment|Click here for a link to the answer)\b"
                r".*?/comments/\w+/[^/\s]*/(\w+)/?\)")),
    # reply to OP's "Solved!" when OP solved it themselves
    ("bot_self_solved", TOT_BOTS | {"AutoModerator"},
     re.compile(r"^(?:Unable to award a point|You cannot award a point to yourself)\b")),
    # reply to OP's confirmation
    ("automod_answered", {"AutoModerator"},
     re.compile(r'^I(?:\'ve)? automatically flaired your post as "Answered!"')),
    # top-level; OP edited the post to say it was solved
    ("automod_edited", {"AutoModerator"},
     re.compile(r"^I detected that you edited your post because you've found your answer")),
    # r/NameThatSong convention when AutoMod didn't respond: "Answered!", "!Answered"
    ("op_answered", None, re.compile(r"!answered\b|\banswered!|^\W*answered\W*$", re.I)),
]

SOLVED_WORDS = re.compile(r"\b(?:solved|answered|found(?: it)?)\b", re.I)
# OP's confirmation names the answer itself ("Thanks, but I figured it out. It's X")
# rather than accepting the comment it replies to.
SELF_FOUND = re.compile(
    r"(?<!you )\b(?:found it|figured it out)\b"
    r"|\bI\s+(?:(?:finally|just|actually)\s+)?(?:found|figured)\b"
    r"|^\W*solved\W+it\s+(?:is|was)\b", re.I)
# AutoMod flags any "thanks" as solved, including "thanks, still searching".
NOT_SOLVED = re.compile(
    r"\bstill (?:searching|looking)\b|\b(?:isn't|is not|wasn't|was not) (?:it|the one|the song)\b",
    re.I)


# ----------------------------------------------------------------------------
# HTTP with retries and caching
# ----------------------------------------------------------------------------
def get_json(endpoint: str, params: dict) -> dict:
    """GET with exponential backoff. Raises after max_retries."""
    for attempt in range(CONFIG["max_retries"]):
        try:
            r = requests.get(f"{BASE}/{endpoint}", params=params, timeout=90)
            if r.status_code == 429:  # rate limited: honor reset header if present
                wait = float(r.headers.get("X-RateLimit-Reset", 2 ** attempt * 5))
                time.sleep(min(wait, 120))
                continue
            r.raise_for_status()
            body = r.json()
            if isinstance(body, dict) and body.get("error"):
                raise RuntimeError(body["error"])  # e.g. "Timeout. Maybe slow down a bit"
            return body
        except (requests.RequestException, RuntimeError) as e:
            wait = 2 ** attempt * 5
            print(f"  ! {endpoint} failed ({e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {endpoint} {params}")


def read_jsonl(path: Path) -> list[dict]:
    """Skips a truncated trailing line left by an interrupted write."""
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ----------------------------------------------------------------------------
# Step 1: all posts in the window, paged forward by timestamp (resumable)
# ----------------------------------------------------------------------------
def fetch_posts(sub: str, limit: int | None = None) -> list[dict]:
    suffix = f"_limit{limit}" if limit else ""
    cache = RAW / f"posts_{sub}_{CONFIG['after']}_{CONFIG['before']}{suffix}.jsonl"
    page_size = min(CONFIG["page_size"], limit) if limit else CONFIG["page_size"]
    if cache.exists():
        print(f"[cache] {cache}")
        return read_jsonl(cache)

    part = cache.with_suffix(".jsonl.part")
    posts = read_jsonl(part) if part.exists() else []
    seen = {p["id"] for p in posts}
    cursor = max((p["created_utc"] for p in posts), default=CONFIG["after"])
    print(f"Fetching posts from r/{sub} ..." + (f" (resuming at {len(posts)})" if posts else ""))

    with part.open("w", encoding="utf-8") as f:
        for p in posts:
            f.write(json.dumps(p) + "\n")
        while True:
            body = get_json("posts/search", {
                "subreddit": sub,
                "after": cursor,
                "before": CONFIG["before"],
                "sort": "asc",
                "limit": page_size,
                "fields": CONFIG["post_fields"],
            })
            batch = body.get("data") or []
            new = [p for p in batch if p["id"] not in seen]
            if limit:
                new = new[:limit - len(posts)]
            for p in new:
                seen.add(p["id"])
                posts.append(p)
                f.write(json.dumps(p) + "\n")
            f.flush()
            if not new or len(batch) < page_size or (limit and len(posts) >= limit):
                break
            # Step back 1s so posts sharing the boundary timestamp aren't
            # skipped; duplicates are dropped via `seen`.
            cursor = batch[-1]["created_utc"] - 1
            print(f"  {len(posts)} posts (up to "
                  f"{datetime.fromtimestamp(batch[-1]['created_utc'], timezone.utc):%Y-%m-%d})")
            time.sleep(CONFIG["sleep_s"])

    part.replace(cache)
    return posts


# ----------------------------------------------------------------------------
# Step 2: keep song requests with usable text. Solved status is decided from
# comments in step 3, because Arctic Shift captures flair seconds after
# posting ("Pending"/"Open" on r/tipofmytongue, genre on r/NameThatSong).
# ----------------------------------------------------------------------------
def is_song_request(title: str) -> bool:
    tags = [t.strip() for t in TITLE_TAG.findall(title)]
    categories = [t for t in tags if t.lower() != "tomt" and not re.search(r"\d", t)]
    if categories:
        return any(SONG_WORDS.search(t) for t in categories)
    return bool(SONG_WORDS.search(TITLE_TAG.sub(" ", title)))


def is_candidate(p: dict) -> bool:
    selftext = (p.get("selftext") or "").strip()
    if selftext in REMOVED:
        return False
    if CONFIG["require_selftext"] and not selftext:
        return False
    sub = p["subreddit"].lower()
    if sub == "tipofmytongue":
        return is_song_request(p["title"])
    if sub == "namethatsong":
        return p.get("link_flair_text") not in CONFIG["exclude_flairs"]
    return True


# ----------------------------------------------------------------------------
# Step 3: comment tree per candidate -> solve signal -> answering comment
# ----------------------------------------------------------------------------
def flatten(nodes) -> list[dict]:
    """Flatten a nested comment tree. Handles both Reddit-style
    {"kind": "t1", "data": {...}} wrappers and plain dicts, and replies
    given as a list or as {"data": {"children": [...]}}."""
    out = []
    stack = list(nodes or [])
    while stack:
        n = stack.pop()
        if not isinstance(n, dict):
            continue
        c = n.get("data", n) if "kind" in n else n
        if not isinstance(c, dict) or "body" not in c:
            continue
        out.append(c)
        replies = c.get("replies")
        if isinstance(replies, dict):
            replies = replies.get("data", {}).get("children", [])
        if isinstance(replies, list):
            stack.extend(replies)
    return out


def fetch_comments(post_id: str) -> list[dict]:
    cache = RAW / "trees" / f"{post_id}.json"
    if cache.exists():
        return flatten(json.loads(cache.read_text(encoding="utf-8")))
    body = get_json("comments/tree", {"link_id": f"t3_{post_id}", "limit": 9999})
    tree = body.get("data") or []
    write_atomic(cache, json.dumps(tree))
    time.sleep(CONFIG["sleep_s"])
    return flatten(tree)


def is_bot(c: dict) -> bool:
    return (c.get("author") in BOT_AUTHORS or c.get("distinguished") == "moderator"
            or BOT_SIGNATURE in c.get("body", ""))


def is_op(c: dict, post: dict) -> bool:
    if c.get("is_submitter"):
        return True
    author = post.get("author")
    return author not in (None, "[deleted]") and c.get("author") == author


def parent_of(c: dict, by_id: dict) -> dict | None:
    pid = c.get("parent_id", "")
    return by_id.get(pid[3:]) if pid.startswith("t1_") else None


def answer_above(confirmation: dict, by_id: dict, post: dict) -> dict:
    """Nearest ancestor of OP's confirmation not written by OP or a bot.
    If there is none, OP solved it themselves: return OP's topmost comment
    in the chain (e.g. "nvm, it was X by Y")."""
    top_op, node = confirmation, confirmation
    while (node := parent_of(node, by_id)) is not None:
        if is_bot(node):
            continue
        if is_op(node, post):
            top_op = node
            continue
        return node
    return top_op


def op_comment_near(notice: dict, comments: list[dict], post: dict) -> dict | None:
    t = notice.get("created_utc", 0)
    near = [c for c in comments if is_op(c, post)
            and abs(c.get("created_utc", 0) - t) <= CONFIG["edit_answer_window_s"]]
    return min(near, key=lambda c: abs(c.get("created_utc", 0) - t), default=None)


def locate_answer(signal: str, notice: dict, match: re.Match, by_id: dict,
                  comments: list[dict], post: dict) -> tuple[dict | None, dict | None]:
    """(answer comment, OP's confirmation comment) for a bot solve notice."""
    if signal == "bot_point":
        return parent_of(notice, by_id), None
    if signal == "bot_summary":
        return by_id.get(match.group(1)), None
    if signal == "automod_edited":
        return op_comment_near(notice, comments, post), None
    confirmation = notice if signal == "op_answered" else parent_of(notice, by_id)
    if confirmation is None or NOT_SOLVED.search(confirmation.get("body", "")):
        return None, None
    if is_op(confirmation, post) and SELF_FOUND.search(confirmation.get("body", "")):
        return confirmation, confirmation
    return answer_above(confirmation, by_id, post), confirmation


def is_usable(ans: dict) -> bool:
    if ans.get("body", "").strip() in REMOVED:
        return False
    return bool(re.sub(r"[\W_]+", "", SOLVED_WORDS.sub("", ans["body"])))


def find_answer(post: dict, comments: list[dict]) -> dict | None:
    by_id = {c["id"]: c for c in comments if "id" in c}
    comments = sorted(comments, key=lambda c: c.get("created_utc", 0))

    for signal, authors, pattern in SOLVE_SIGNALS:
        for c in comments:
            author_ok = is_op(c, post) if authors is None else c.get("author") in authors
            if not author_ok or not (m := pattern.search(c.get("body", ""))):
                continue
            ans, confirmation = locate_answer(signal, c, m, by_id, comments, post)
            if ans is not None and is_usable(ans):
                return {"answer_id": ans["id"], "answer_author": ans.get("author"),
                        "answer_body": ans["body"],
                        "op_confirmation": confirmation.get("body") if confirmation else None,
                        "solved_signal": signal, "self_solved": is_op(ans, post)}
    return None


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Collect solved song-identification posts via Arctic Shift.")
    parser.add_argument("--limit", type=int, default=None,
                        help="max posts to fetch per subreddit (for test runs)")
    parser.add_argument("--after", default=CONFIG["after"],
                        help="inclusive start of window, YYYY-MM-DD (UTC)")
    parser.add_argument("--before", default=CONFIG["before"],
                        help="exclusive end of window, YYYY-MM-DD (UTC)")
    args = parser.parse_args()

    default_window = (args.after, args.before) == (CONFIG["after"], CONFIG["before"])
    tag = "" if default_window else f"_{args.after}_{args.before}"
    CONFIG.update(after=args.after, before=args.before)

    (RAW / "trees").mkdir(parents=True, exist_ok=True)
    counts = {}
    candidates = []

    for sub in CONFIG["subreddits"]:
        posts = fetch_posts(sub, args.limit)
        cands = [p for p in posts if is_candidate(p)]
        signals = Counter()
        print(f"r/{sub}: {len(posts)} posts, {len(cands)} song candidates")

        for i, p in enumerate(cands, 1):
            ans = find_answer(p, fetch_comments(p["id"]))
            if ans:
                signals[ans["solved_signal"]] += 1
                signals["self_solved"] += ans["self_solved"]
                candidates.append({**p, **ans,
                                   "permalink": f"https://www.reddit.com/comments/{p['id']}"})
            if i % 50 == 0:
                print(f"  {i}/{len(cands)} threads checked")

        counts[sub] = {"posts": len(posts), "candidates": len(cands),
                       "with_answer": sum(v for k, v in signals.items() if k != "self_solved"),
                       "signals": dict(signals)}

    out_path = OUT / f"candidates{tag}.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c) + "\n")

    manifest = {
        "config": {**CONFIG, "exclude_flairs": sorted(CONFIG["exclude_flairs"])},
        "source": BASE,
        "run_utc": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "note": "raw/ holds cached API responses; re-runs reuse them.",
    }
    (OUT / f"manifest{tag}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nDone: {len(candidates)} query/answer candidates -> {out_path}")


if __name__ == "__main__":
    main()
