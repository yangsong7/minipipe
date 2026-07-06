"""Tests for the leaderboard store/render (minpipe.eval.leaderboard). Torch-free.

Run: python3 tests/test_leaderboard.py
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minpipe.eval import leaderboard as lb


def _res(humaneval=None, mbpp=None, gsm8k=None, ppl=None):
    r = {}
    if humaneval is not None:
        r["humaneval"] = (humaneval, 100, "pass@1")
    if mbpp is not None:
        r["mbpp"] = (mbpp, 100, "pass@1")
    if gsm8k is not None:
        r["gsm8k"] = (gsm8k, 100, "accuracy")
    if ppl is not None:
        r["ppl"] = (ppl, 5000, "perplexity↓")
    return r


def test_record_then_load_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        store = f"{d}/lb.jsonl"
        lb.record(_res(humaneval=0.30, mbpp=0.40), "exp/sft", stage="sft", store=store)
        lb.record(_res(ppl=2.9), "exp/cpt", stage="cpt", store=store)
        rows = lb.load(store)
        assert len(rows) == 2
        assert rows[0]["stage"] == "sft" and rows[0]["humaneval"] == 0.30
        assert rows[1]["ppl"] == 2.9
        # per-bench sample counts (no ambiguous shared "n")
        assert rows[0]["humaneval_n"] == 100 and rows[0]["mbpp_n"] == 100
        assert rows[1]["ppl_n"] == 5000 and "n" not in rows[1]


def test_primary_score_is_code_mean():
    assert lb.primary_score({"humaneval": 0.3, "mbpp": 0.5}) == 0.4   # mean
    assert lb.primary_score({"humaneval": 0.3}) == 0.3                # one present
    assert lb.primary_score({"ppl": 2.9}) is None                    # no code benches


def test_render_ranks_by_code_score():
    rows = [
        {"run": "base", "stage": "base", "humaneval": 0.10, "mbpp": 0.20, "date": "d"},
        {"run": "rl", "stage": "rl", "humaneval": 0.40, "mbpp": 0.50, "date": "d"},
        {"run": "cpt", "stage": "cpt", "ppl": 2.9, "date": "d"},   # no code score → last
    ]
    md = lb.render(rows)
    lines = md.splitlines()
    body = [l for l in lines if l.startswith("| ") and "rank" not in l and "---" not in l]
    # rl (0.45) ranks above base (0.15); cpt (no code score) is last
    assert body[0].split("|")[2].strip() == "rl"
    assert body[1].split("|")[2].strip() == "base"
    assert body[2].split("|")[2].strip() == "cpt"


def test_load_missing_store_is_empty():
    assert lb.load("/nonexistent/path/lb.jsonl") == []


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
