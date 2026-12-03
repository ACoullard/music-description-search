"""
Delete the large generated files, all of which `uv run build_corpus.py` recreates.
Lists them without deleting unless --yes is given.

Usage:
  uv run clean_data.py          # list what would be deleted
  uv run clean_data.py --yes    # delete
"""

import argparse
import shutil
from pathlib import Path

from bm25_baselines import CORPUS, INDEXES

TARGETS = [CORPUS, INDEXES]


def size(path: Path) -> int:
    return path.stat().st_size if path.is_file() else sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def main():
    parser = argparse.ArgumentParser(description="Delete large files that build_corpus.py recreates.")
    parser.add_argument("--yes", action="store_true", help="actually delete")
    args = parser.parse_args()

    present = [p for p in TARGETS if p.exists()]
    for p in present:
        print(f"{size(p) / 1e6:>8,.0f} MB  {p}")
    if not present:
        print("nothing to delete")
    elif not args.yes:
        print("dry run; pass --yes to delete")
    else:
        for p in present:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
        print(f"deleted {len(present)} paths")


if __name__ == "__main__":
    main()
