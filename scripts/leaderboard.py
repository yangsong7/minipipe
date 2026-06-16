#!/usr/bin/env python3
"""Render the leaderboard JSONL store into a ranked LEADERBOARD.md (and print it).

Results are appended by `minpipe.cli eval --record` and `scripts/compare_stages.py --record`.
This just reads the store and renders the table.

    python scripts/leaderboard.py --store experiments/leaderboard.jsonl --out LEADERBOARD.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default="experiments/leaderboard.jsonl")
    ap.add_argument("--out", default="LEADERBOARD.md")
    args = ap.parse_args()

    from minpipe.eval.leaderboard import write_markdown

    md = write_markdown(store=args.store, out=args.out)
    print(md)
    print(f"\n[leaderboard] wrote {args.out} from {args.store}")


if __name__ == "__main__":
    main()
