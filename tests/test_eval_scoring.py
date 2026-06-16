"""Torch-free tests for eval scoring glue (code extraction + benchmark scorers).

Dataset loading and generation need torch/network and are exercised on a GPU box;
here we validate the pure scoring logic with synthetic examples.

Run: python3 tests/test_eval_scoring.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minpipe.eval.benchmarks import extract_code, get_benchmark, BENCHMARKS


def test_extract_code_fenced_and_plain():
    fenced = "Sure:\n```python\ndef f():\n    return 1\n```\nDone."
    assert extract_code(fenced) == "def f():\n    return 1\n"
    plain = "def g():\n    return 2"
    assert extract_code(plain) == plain


def test_humaneval_scorer_pass_and_fail():
    bench = get_benchmark("humaneval")
    ex = {
        "prompt": "def add(a, b):\n",
        "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n",
        "entry_point": "add",
    }
    assert bench.score(ex, "    return a + b\n") == 1.0   # completes the body correctly
    assert bench.score(ex, "    return a - b\n") == 0.0


def test_mbpp_scorer_extracts_and_runs():
    bench = get_benchmark("mbpp")
    ex = {"prompt": "...", "test_list": ["assert mul(2, 3) == 6"]}
    good = "Here:\n```python\ndef mul(a, b):\n    return a * b\n```"
    bad = "```python\ndef mul(a, b):\n    return a + b\n```"
    assert bench.score(ex, good) == 1.0
    assert bench.score(ex, bad) == 0.0


def test_registry_has_expected_benchmarks():
    assert set(BENCHMARKS) == {"gsm8k", "math", "humaneval", "mbpp"}


def test_gsm8k_scorer_uses_math_reward():
    bench = get_benchmark("gsm8k")
    ex = {"prompt": "...", "gold": "Reasoning #### 42"}
    assert bench.score(ex, "the answer is \\boxed{42}") == 1.0
    assert bench.score(ex, "the answer is \\boxed{7}") == 0.0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
