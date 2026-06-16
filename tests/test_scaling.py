"""Tests for token-budget math (minpipe.scaling). Torch-free.

Run: python3 tests/test_scaling.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minpipe.scaling import (
    global_batch_tokens,
    steps_for_tokens,
    tokens_at_step,
    tokens_for_budget,
)


def test_chinchilla_budget():
    # 7B params * 20 tokens/param = 140B tokens
    assert tokens_for_budget(7_000_000_000, 20.0) == 140_000_000_000


def test_domain_adapt_default():
    # 1.5B * 0.5 = 750M tokens (CPT default)
    assert tokens_for_budget(1_500_000_000) == 750_000_000


def test_global_batch_tokens_and_steps_roundtrip():
    pdb, ga, block, world = 2, 4, 1024, 8
    gbt = global_batch_tokens(pdb, ga, block, world)
    assert gbt == 2 * 4 * 1024 * 8                       # 65,536 tokens/step
    target = 10 * gbt
    steps = steps_for_tokens(target, pdb, ga, block, world)
    assert steps == 10
    assert tokens_at_step(steps, pdb, ga, block, world) == target


def test_steps_round_up_and_min_one():
    # non-divisible target rounds up; tiny target still gives >=1 step
    assert steps_for_tokens(65_537, 1, 1, 65_536, 1) == 2
    assert steps_for_tokens(1, 1, 1, 1024, 1) == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
