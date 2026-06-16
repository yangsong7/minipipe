"""Benchmark definitions: dataset loading + prompt building + scoring.

Reuses minpipe.rewards (math extraction, code execution) so eval and RL share one
verifier — what you train against is exactly what you measure. Scoring functions are
torch-free and unit-testable; dataset loading is lazy (imports `datasets` on call).

Each Benchmark yields examples with a `prompt` field; the runner generates a completion
per example and calls `score(example, completion) -> 0/1`. `chat=True` means apply the
tokenizer chat template (instruct models); `chat=False` feeds the raw prompt (code
completion in the base-model style).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from minpipe.rewards.code import extract_code, reward as code_reward
from minpipe.rewards.math import reward as math_reward

__all__ = ["Benchmark", "extract_code", "get_benchmark", "BENCHMARKS"]


@dataclass
class Benchmark:
    name: str
    chat: bool
    metric: str                       # label only, e.g. "pass@1" / "accuracy"
    load: Callable[[int | None], list[dict]]
    score: Callable[[dict, str], float]
    max_new_tokens: int = 512


# ---- builders (lazy) ----------------------------------------------------------------

def _gsm8k() -> Benchmark:
    def load(n):
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="test")
        if n:
            ds = ds.select(range(min(n, len(ds))))
        return [{"prompt": r["question"], "gold": r["answer"]} for r in ds]

    return Benchmark(
        name="gsm8k", chat=True, metric="accuracy", max_new_tokens=512,
        load=load,
        score=lambda ex, out: math_reward(out, ex["gold"]),
    )


def _math() -> Benchmark:
    def load(n):
        from datasets import load_dataset

        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        if n:
            ds = ds.select(range(min(n, len(ds))))
        return [{"prompt": r["problem"], "gold": r["answer"]} for r in ds]

    return Benchmark(
        name="math", chat=True, metric="accuracy", max_new_tokens=1024,
        load=load,
        score=lambda ex, out: math_reward(out, ex["gold"]),
    )


def _humaneval() -> Benchmark:
    def load(n):
        from datasets import load_dataset

        ds = load_dataset("openai/openai_humaneval", split="test")
        if n:
            ds = ds.select(range(min(n, len(ds))))
        return [
            {"prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"]}
            for r in ds
        ]

    def score(ex, out):
        # base-completion style: candidate = prompt (signature+docstring) + model continuation.
        # extract=False since we assembled the candidate ourselves (no fence to strip).
        candidate = ex["prompt"] + out
        test = ex["test"] + f"\n\ncheck({ex['entry_point']})"
        return code_reward(candidate, test, extract=False)

    return Benchmark(
        name="humaneval", chat=False, metric="pass@1", max_new_tokens=512,
        load=load, score=score,
    )


def _mbpp() -> Benchmark:
    def load(n):
        from datasets import load_dataset

        ds = load_dataset("google-research-datasets/mbpp", split="test")
        if n:
            ds = ds.select(range(min(n, len(ds))))
        out = []
        for r in ds:
            instruction = (
                f"{r['text']}\nYour code must pass these tests:\n" + "\n".join(r["test_list"])
            )
            out.append({"prompt": instruction, "test_list": r["test_list"]})
        return out

    def score(ex, out):
        # reward strips the fence (extract=True default) and joins the test list
        return code_reward(out, ex["test_list"])

    return Benchmark(
        name="mbpp", chat=True, metric="pass@1", max_new_tokens=512,
        load=load, score=score,
    )


BENCHMARKS: dict[str, Callable[[], Benchmark]] = {
    "gsm8k": _gsm8k,
    "math": _math,
    "humaneval": _humaneval,
    "mbpp": _mbpp,
}


def get_benchmark(name: str) -> Benchmark:
    if name not in BENCHMARKS:
        raise KeyError(f"unknown benchmark '{name}'; available: {sorted(BENCHMARKS)} (+ swebench via harness)")
    return BENCHMARKS[name]()
