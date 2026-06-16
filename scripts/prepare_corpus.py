#!/usr/bin/env python3
"""Prepare a CPT corpus offline: download Stack-Edu contents, dedup, save to disk.

Doing this once (rather than on every training run) avoids re-fetching from SoftwareHeritage
each epoch. Point a CPT config's `dataset:` at the output dir (text_key: text).

Examples:
    python scripts/prepare_corpus.py --language Python --max-samples 50000 --out data/stack_edu_python
    python scripts/prepare_corpus.py --dataset HuggingFaceTB/stack-edu --language Rust --out data/stack_edu_rust

Then in configs/cpt/code_corpus.yaml:
    dataset: data/stack_edu_python
    text_key: text
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="HuggingFaceTB/stack-edu")
    ap.add_argument("--language", default="Python", help="dataset config / language subset")
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16, help="parallel SWH downloads")
    ap.add_argument("--text-key", default="text")
    ap.add_argument("--dedup", action="store_true", help="exact-dedup on the text column")
    ap.add_argument("--out", required=True, help="output directory (save_to_disk)")
    args = ap.parse_args()

    from datasets import load_dataset

    from minpipe.data.stack_edu import materialize, needs_materialization

    print(f"[prepare] loading {args.dataset}:{args.language} ({args.split})")
    ds = load_dataset(args.dataset, args.language, split=args.split)
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    if needs_materialization(ds.column_names, args.text_key):
        print(f"[prepare] materializing {len(ds)} files from SoftwareHeritage ({args.workers} workers)")
        ds = materialize(ds, text_key=args.text_key, workers=args.workers)

    if args.dedup:
        seen, keep = set(), []
        for i, t in enumerate(ds[args.text_key]):
            h = hash(t)
            if h not in seen:
                seen.add(h)
                keep.append(i)
        before = len(ds)
        ds = ds.select(keep)
        print(f"[prepare] dedup: {before} -> {len(ds)}")

    ds.save_to_disk(args.out)
    total_chars = sum(len(t) for t in ds[args.text_key])
    print(f"[prepare] saved {len(ds)} docs (~{total_chars/1e6:.1f}M chars) to {args.out}")
    print(f"[prepare] set CPT config -> dataset: {args.out}  text_key: {args.text_key}")


if __name__ == "__main__":
    main()
