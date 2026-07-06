"""SFT data: chat templating + completion-only loss masking.

Distilled from open-instruct's `mask_labels`
(vendor/open-instruct/open_instruct/dataset_transformation.py:1112).

Design choice: the masking core (`encode_example`) is **torch-free** — it works
on plain Python int lists so it can be unit-tested without a GPU/torch install. The
collator (which needs torch) lives at the bottom and is imported lazily.
"""
from __future__ import annotations

from typing import Any

IGNORE_INDEX = -100


def _template_len(tokenizer, messages: list[dict], add_generation_prompt: bool, max_length: int | None) -> int:
    """Number of tokens after templating `messages`. Used to find span boundaries."""
    ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,          # transformers 5.x returns a dict by default; we want token ids
        add_generation_prompt=add_generation_prompt,
        truncation=max_length is not None,
        max_length=max_length,
    )
    return len(ids)


def encode_example(
    messages: list[dict[str, Any]],
    tokenizer,
    max_seq_length: int | None = None,
) -> dict[str, list[int]]:
    """Tokenize a chat and build completion-only labels.

    Returns {"input_ids": [...], "labels": [...]} where every token that is NOT part
    of an assistant turn's content is set to IGNORE_INDEX (-100). The generation-prompt
    header preceding an assistant turn is also masked, so only the model's actual
    response (plus its end token) contributes to the loss.
    """
    if not messages:
        raise ValueError("empty messages")

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=False,          # transformers 5.x returns a dict by default; we want token ids
        add_generation_prompt=False,
        truncation=max_seq_length is not None,
        max_length=max_seq_length,
    )
    labels = list(input_ids)
    n = len(input_ids)

    # Mask every non-assistant message span. Mirrors open-instruct mask_labels:
    # compute each span via incremental prefix templating; when a turn is followed by
    # an assistant turn, extend the masked span to cover the generation prompt header.
    seen_user = False
    deferred_from_zero = False
    for i, msg in enumerate(messages):
        if msg["role"] == "user":
            seen_user = True
        if msg["role"] == "assistant":
            continue  # keep assistant content in the loss

        # Some templates can't render a prefix that has only system/tool turns.
        if not seen_user:
            deferred_from_zero = True
            continue

        if i == 0 or deferred_from_zero:
            start = 0
            deferred_from_zero = False
        else:
            start = _template_len(tokenizer, messages[:i], False, max_seq_length)

        next_is_assistant = i < len(messages) - 1 and messages[i + 1]["role"] == "assistant"
        end = _template_len(tokenizer, messages[: i + 1], next_is_assistant, max_seq_length)

        for j in range(start, min(end, n)):
            labels[j] = IGNORE_INDEX
        if max_seq_length and end >= max_seq_length:
            break

    return {"input_ids": input_ids, "labels": labels}


def to_messages(row, cfg) -> list[dict[str, str]]:
    """Get chat messages from a row.

    Two supported dataset shapes:
      1. a `messages` column (list of {role, content}) — used as-is;
      2. instruction-style with `prompt_key`/`response_key` columns — wrapped into a
         single user/assistant turn (with optional system prompt).
    """
    if cfg.messages_key in row and row[cfg.messages_key]:
        msgs = list(row[cfg.messages_key])
    elif cfg.prompt_key and cfg.response_key:
        msgs = [
            {"role": "user", "content": row[cfg.prompt_key]},
            {"role": "assistant", "content": row[cfg.response_key]},
        ]
    else:
        raise KeyError(
            f"row has no '{cfg.messages_key}' column and no prompt_key/response_key set"
        )
    if cfg.system_prompt:
        msgs = [{"role": "system", "content": cfg.system_prompt}] + msgs
    return msgs


def has_trainable_tokens(labels: list[int]) -> bool:
    """True if at least one label position contributes to the loss."""
    return any(l != IGNORE_INDEX for l in labels)


def build_sft_dataset(cfg, tokenizer):
    """Load an HF dataset and map it to {input_ids, labels}.

    Rows whose labels are ALL -100 (the assistant reply was truncated away by
    max_seq_length) are dropped: a fully-masked micro-batch has zero valid loss tokens,
    which yields a NaN loss that permanently poisons training.
    """
    from minpipe.data import load_any

    ds = load_any(cfg.dataset, cfg.dataset_config, cfg.dataset_split)
    if cfg.max_samples:
        ds = ds.select(range(min(cfg.max_samples, len(ds))))

    def _map(row):
        return encode_example(to_messages(row, cfg), tokenizer, cfg.max_seq_length)

    ds = ds.map(_map, remove_columns=ds.column_names, desc="tokenizing")
    before = len(ds)
    ds = ds.filter(lambda r: has_trainable_tokens(r["labels"]), desc="dropping fully-masked")
    if len(ds) < before:
        print(f"[sft] dropped {before - len(ds)} fully-masked examples "
              f"(assistant reply beyond max_seq_length={cfg.max_seq_length})")
    return ds


class SFTCollator:
    """Pad input_ids/labels to the batch max and build the attention mask.

    Imported torch lazily so importing this module is torch-free.
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[dict[str, list[int]]]):
        import torch

        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            pad = max_len - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [self.pad_token_id] * pad)
            labels.append(b["labels"] + [IGNORE_INDEX] * pad)
            attn.append([1] * len(b["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }
