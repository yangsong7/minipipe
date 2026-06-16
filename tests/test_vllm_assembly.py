"""Test the vLLM->training tensor glue (assemble_sequences). Engine-free; needs torch,
so it skips cleanly when torch isn't installed.

Run: python3 tests/test_vllm_assembly.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_assemble_sequences_shapes_and_masking():
    try:
        import torch
    except ImportError:
        print("skip test_assemble_sequences (torch not installed)")
        return
    from types import SimpleNamespace

    from minpipe.train.vllm_rollout import assemble_sequences

    # 2 prompts, prompt_len=3 (left-padded: pad=0), G=2
    enc = SimpleNamespace(
        input_ids=torch.tensor([[0, 11, 12], [0, 0, 21]]),
        attention_mask=torch.tensor([[0, 1, 1], [0, 0, 1]]),
    )
    tok = SimpleNamespace(pad_token_id=0)
    completions = [
        [[5, 6], [7, 8]],     # prompt 0 -> 2 completions
        [[9], [10, 11, 12]],  # prompt 1 -> 2 completions (lengths 1 and 3)
    ]

    seq, attn, comp_mask, prompt_len = assemble_sequences(enc, completions, tok, 2, "cpu")

    assert prompt_len == 3
    assert seq.shape == (4, 3 + 3)            # 4 sequences, prompt_len + max_comp(=3)
    assert comp_mask.tolist() == [
        [1, 1, 0],
        [1, 1, 0],
        [1, 0, 0],
        [1, 1, 1],
    ]
    # prompt portion is the repeat_interleaved prompt
    assert seq[:, :3].tolist() == [[0, 11, 12], [0, 11, 12], [0, 0, 21], [0, 0, 21]]
    # attention mask = prompt attn (repeated) concatenated with completion mask
    assert attn[:, :3].tolist() == [[0, 1, 1], [0, 1, 1], [0, 0, 1], [0, 0, 1]]
    assert attn[:, 3:].tolist() == comp_mask.tolist()


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
