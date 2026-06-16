"""Torch-free tests for CPT corpus packing (minpipe.data.cpt.pack_token_lists).

Run: python3 -m pytest tests/ -q   (or: python3 tests/test_cpt_packing.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minpipe.data.cpt import pack_token_lists


def test_exact_block_size_and_remainder_dropped():
    # 3 docs of 4 tokens = 12 tokens; block_size 5 -> two full blocks, remainder of 2 dropped
    docs = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]]
    blocks = pack_token_lists(docs, block_size=5)
    assert blocks == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]


def test_blocks_are_all_block_size():
    docs = [list(range(7)), list(range(7)), list(range(7))]  # 21 tokens
    blocks = pack_token_lists(docs, block_size=4)
    assert all(len(b) == 4 for b in blocks)
    assert len(blocks) == 5  # 21 // 4


def test_concatenation_order_preserved():
    docs = [[1, 1], [2, 2], [3, 3]]
    blocks = pack_token_lists(docs, block_size=3)
    # flattened stream is 1 1 2 2 3 3 -> blocks of 3
    assert blocks == [[1, 1, 2], [2, 3, 3]]


def test_empty_and_short_inputs():
    assert pack_token_lists([], block_size=4) == []
    assert pack_token_lists([[1, 2, 3]], block_size=4) == []  # nothing reaches a full block


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
