#!/usr/bin/env python3
"""Compare checkpoints across the pipeline stages on the same benchmarks.

Evaluates each named model and prints one table with per-stage deltas vs. the base —
the artifact that shows whether CPT/SFT/RL each earned their keep. Remember the metrics
differ by stage (see README): CPT shows up in `ppl` (lower=better), SFT/RL in pass@1 /
accuracy (higher=better).

Example:
    python scripts/compare_stages.py \\
        --model base=Qwen/Qwen2.5-1.5B \\
        --model cpt=experiments/cpt-qwen1.5b \\
        --model sft=experiments/sft-qwen1.5b \\
        --model rl=experiments/rl-qwen1.5b \\
        --bench ppl,humaneval,gsm8k,mbpp --max-samples 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, metavar="NAME=PATH",
                    help="stage label and checkpoint, e.g. base=Qwen/Qwen2.5-1.5B (repeatable, order kept)")
    ap.add_argument("--bench", required=True, help="comma list, e.g. ppl,humaneval,gsm8k")
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--ppl-dataset", default="google-research-datasets/mbpp")
    ap.add_argument("--ppl-config", default="none")
    ap.add_argument("--ppl-text-key", default="code")
    ap.add_argument("--record", nargs="?", const="experiments/leaderboard.jsonl", default=None,
                    metavar="STORE", help="also append each stage to the leaderboard JSONL")
    args = ap.parse_args()

    from minpipe.eval import runner

    stages = [m.split("=", 1) for m in args.model]          # [(name, path), ...] in order
    benches = args.bench.split(",")

    # results[bench][stage_name] = (score, n, metric)
    results: dict[str, dict] = {b: {} for b in benches}
    for name, path in stages:
        print(f"\n##### evaluating stage '{name}': {path} #####")
        r = runner.run(benches, path, max_samples=args.max_samples, batch_size=args.batch_size,
                       ppl_dataset=args.ppl_dataset, ppl_config=args.ppl_config,
                       ppl_text_key=args.ppl_text_key)
        for b, tup in r.items():
            results[b][name] = tup
        if args.record:
            from minpipe.eval import leaderboard
            leaderboard.record(r, path, stage=name, store=args.record,
                               settings=f"n={args.max_samples}", run_name=name)

    # ---- comparison table ----
    names = [n for n, _ in stages]
    base = names[0]
    print("\n\n================ stage comparison ================")
    header = f"{'benchmark':14s}{'metric':13s}" + "".join(f"{n:>12s}" for n in names) + f"{'Δ vs '+base:>14s}"
    print(header)
    print("-" * len(header))
    for b in benches:
        if b not in results or base not in results[b]:
            continue
        metric = results[b][base][2]
        row = f"{b:14s}{metric:13s}"
        for n in names:
            row += f"{results[b][n][0]:12.4f}" if n in results[b] else f"{'-':>12s}"
        last = names[-1]
        if last in results[b]:
            delta = results[b][last][0] - results[b][base][0]
            arrow = "↓ better" if "↓" in metric else "↑ better"
            row += f"{delta:>+10.4f} ({arrow.split()[0]})"
        print(row)
    print("\nNote: ppl lower=better (CPT); pass@1/accuracy higher=better (SFT/RL).")


if __name__ == "__main__":
    main()
