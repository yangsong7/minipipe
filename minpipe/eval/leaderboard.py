"""A tiny, persistent leaderboard for tracking model ability over time.

`compare_stages.py` is a point-in-time snapshot; this makes results **cumulative**: every
eval appends one row to an append-only JSONL store, and `render` produces a ranked
LEADERBOARD.md. Keep the store on a persistent disk (e.g. the Lambda filesystem) so it
survives instance termination.

Ranking targets our domain — **code pass@1, the mean of HumanEval + MBPP** (whichever are
present). `ppl` (code perplexity, lower=better) and `gsm8k` (general reasoning) are shown as
guardrail columns — `ppl` tracks CPT health, `gsm8k` flags catastrophic forgetting — but
don't drive the rank. Pure Python / no torch → unit-testable.
"""
from __future__ import annotations

import datetime
import json
import os

CODE_BENCHES = ("humaneval", "mbpp")                  # primary rank = mean of those present
_COL_ORDER = ("humaneval", "mbpp", "gsm8k", "math", "ppl")
DEFAULT_STORE = "experiments/leaderboard.jsonl"


def record(results: dict, model: str, stage: str = "", store: str = DEFAULT_STORE,
           settings: str = "", run_name: str | None = None) -> dict:
    """Append one row from a runner.run results dict ({bench: (score, n, metric)})."""
    row = {
        "run": run_name or os.path.basename(model.rstrip("/")),
        "stage": stage,
        "model": model,
        "date": datetime.date.today().isoformat(),
        "settings": settings,
    }
    for bench, (score, n, _metric) in results.items():
        row[bench] = round(float(score), 4)
        row[f"{bench}_n"] = n           # per-bench sample count (ppl reports tokens)
    os.makedirs(os.path.dirname(store) or ".", exist_ok=True)
    with open(store, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def load(store: str = DEFAULT_STORE) -> list[dict]:
    if not os.path.exists(store):
        return []
    with open(store) as f:
        return [json.loads(line) for line in f if line.strip()]


def primary_score(row: dict) -> float | None:
    """Mean of the code benches present (HumanEval + MBPP). None if neither was run."""
    vals = [row[b] for b in CODE_BENCHES if isinstance(row.get(b), (int, float))]
    return sum(vals) / len(vals) if vals else None


def render(rows: list[dict]) -> str:
    """Markdown table, ranked by primary code score (desc); rows without it sort last."""
    benches = [b for b in _COL_ORDER if any(b in r for r in rows)]
    ranked = sorted(
        rows, key=lambda r: (primary_score(r) is not None, primary_score(r) or 0.0), reverse=True
    )
    header = ["rank", "run", "stage", "code@1"] + benches + ["date"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for i, r in enumerate(ranked, 1):
        ps = primary_score(r)
        cells = [str(i), r.get("run", ""), r.get("stage", ""), f"{ps:.4f}" if ps is not None else "—"]
        for b in benches:
            v = r.get(b)
            cells.append(f"{v:.4f}" if isinstance(v, (int, float)) else "—")
        cells.append(r.get("date", ""))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown(store: str = DEFAULT_STORE, out: str = "LEADERBOARD.md") -> str:
    rows = load(store)
    body = render(rows) if rows else "_(no results yet — run eval with --record)_"
    md = (
        "# minpipe leaderboard\n\n"
        "Ranked by **code pass@1** (mean of HumanEval + MBPP). "
        "`ppl` = held-out code perplexity (lower is better, CPT health); "
        "`gsm8k` = general reasoning (forgetting check). Higher is better except `ppl`.\n\n"
        f"{body}\n"
    )
    with open(out, "w") as f:
        f.write(md)
    return md
