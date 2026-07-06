"""Unified CLI: `minpipe {cpt,sft,rl,eval} ...`.

cpt/sft/rl take a YAML config (see configs/); eval takes --bench/--model plus optional
perplexity and leaderboard flags. Subcommands dispatch into minpipe.train / minpipe.eval.
"""
import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="minpipe", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("cpt", "sft", "rl"):
        sp = sub.add_parser(name, help=f"run {name}")
        sp.add_argument("--config", required=True, help="path to YAML config")

    ev = sub.add_parser("eval", help="run benchmarks")
    ev.add_argument("--bench", required=True, help="comma list, e.g. humaneval,gsm8k,mbpp")
    ev.add_argument("--model", required=True, help="model name or checkpoint path")
    ev.add_argument("--max-samples", type=int, default=None, help="cap examples per benchmark")
    ev.add_argument("--batch-size", type=int, default=8)
    ev.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    # perplexity bench (--bench ppl) — held-out domain text for the CPT metric
    ev.add_argument("--ppl-dataset", default="google-research-datasets/mbpp",
                    help="held-out text for ppl (point at a held-out code corpus for real CPT eval)")
    ev.add_argument("--ppl-config", default="none")
    ev.add_argument("--ppl-text-key", default="code")
    # leaderboard recording
    ev.add_argument("--record", nargs="?", const="experiments/leaderboard.jsonl", default=None,
                    metavar="STORE", help="append results to a leaderboard JSONL (default path if no value)")
    ev.add_argument("--stage", default="", help="stage label for the leaderboard row (e.g. cpt/sft/rl)")
    ev.add_argument("--run-name", default=None, help="leaderboard row label (defaults to model basename)")

    args = p.parse_args(argv)

    # Always return an int/None exit status: returning any other object makes
    # `sys.exit(main())` report failure (exit code 1) even on success.
    if args.cmd == "cpt":
        from minpipe.train import cpt
        cpt.run(args.config)
    elif args.cmd == "sft":
        from minpipe.train import sft
        sft.run(args.config)
    elif args.cmd == "rl":
        from minpipe.train import grpo
        grpo.run(args.config)
    elif args.cmd == "eval":
        from minpipe.eval import runner
        results = runner.run(
            args.bench.split(","), args.model,
            max_samples=args.max_samples, batch_size=args.batch_size,
            temperature=args.temperature,
            ppl_dataset=args.ppl_dataset, ppl_config=args.ppl_config,
            ppl_text_key=args.ppl_text_key,
        )
        if args.record:
            from minpipe.eval import leaderboard
            settings = f"temp={args.temperature},n={args.max_samples}"
            leaderboard.record(results, args.model, stage=args.stage, store=args.record,
                               settings=settings, run_name=args.run_name)
            print(f"[eval] recorded to {args.record}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
