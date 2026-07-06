"""Torch-free tests for completion-only label masking (minpipe.data.sft).

Uses a fake tokenizer whose chat template renders each turn as
  <|role|> <content tokens...>
and optionally appends a <|assistant|> generation-prompt header. "Tokenization" is
whitespace splitting, so token spans are easy to reason about. This lets us verify the
masking boundaries without torch/transformers installed.

Run: python3 -m pytest tests/ -q   (or: python3 tests/test_sft_masking.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minpipe.data.sft import IGNORE_INDEX, encode_example, has_trainable_tokens


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False,
                            truncation=False, max_length=None, **kw):
        toks = []
        for m in messages:
            toks.append(f"<|{m['role']}|>")
            toks.extend(m["content"].split())
        if add_generation_prompt:
            toks.append("<|assistant|>")
        if truncation and max_length is not None:
            toks = toks[:max_length]
        return toks  # list "ids" (strings) — encode_example only uses len() + copies


def _unmasked(out):
    return [tok for tok, lab in zip(out["input_ids"], out["labels"]) if lab != IGNORE_INDEX]


def test_single_turn_keeps_only_assistant_content():
    tok = FakeTokenizer()
    msgs = [
        {"role": "user", "content": "hi there"},
        {"role": "assistant", "content": "hello friend"},
    ]
    out = encode_example(msgs, tok)
    # input: <|user|> hi there <|assistant|> hello friend
    assert out["input_ids"] == ["<|user|>", "hi", "there", "<|assistant|>", "hello", "friend"]
    # only the assistant *content* tokens contribute to the loss
    assert _unmasked(out) == ["hello", "friend"]


def test_system_prompt_is_masked():
    tok = FakeTokenizer()
    msgs = [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "yo"},
        {"role": "assistant", "content": "sup"},
    ]
    out = encode_example(msgs, tok)
    assert _unmasked(out) == ["sup"]


def test_multi_turn_keeps_all_assistant_turns():
    tok = FakeTokenizer()
    msgs = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2 more"},
        {"role": "assistant", "content": "a2"},
    ]
    out = encode_example(msgs, tok)
    assert _unmasked(out) == ["a1", "a2"]


def test_labels_align_with_input_length():
    tok = FakeTokenizer()
    msgs = [
        {"role": "user", "content": "a b c"},
        {"role": "assistant", "content": "d e"},
    ]
    out = encode_example(msgs, tok)
    assert len(out["input_ids"]) == len(out["labels"])


def test_truncated_reply_is_fully_masked_and_detectable():
    # max_seq_length cuts the sequence before the assistant reply -> all labels -100.
    # build_sft_dataset drops such rows via has_trainable_tokens (NaN-loss guard).
    tok = FakeTokenizer()
    msgs = [
        {"role": "user", "content": "one two three four five"},   # 6 tokens with header
        {"role": "assistant", "content": "answer"},
    ]
    out = encode_example(msgs, tok, max_seq_length=4)              # reply beyond the cut
    assert all(l == IGNORE_INDEX for l in out["labels"])
    assert not has_trainable_tokens(out["labels"])
    # and a healthy example is kept
    ok = encode_example(msgs, tok)
    assert has_trainable_tokens(ok["labels"])


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
