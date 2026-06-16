"""RL prompt dataset: load (prompt, gold) records for GRPO rollouts.

Each record is {"prompt": <chat-templated string ready for generation>, "gold": <reference
passed to the reward fn>}. `gold` is the answer (math) or the test code (code), taken from
`answer_key`. Kept deliberately tiny — GRPO just needs prompts + something to score against.
"""
from __future__ import annotations


def build_prompt_dataset(cfg, tokenizer) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(cfg.dataset, cfg.dataset_config, split=cfg.dataset_split)
    if cfg.max_samples:
        ds = ds.select(range(min(cfg.max_samples, len(ds))))

    records = []
    for row in ds:
        messages = []
        if cfg.system_prompt:
            messages.append({"role": "system", "content": cfg.system_prompt})
        user = row[cfg.prompt_key]
        if cfg.tests_in_prompt:
            # code RL: expose the test contract (function name/IO) so the model can match it,
            # mirroring how eval builds the MBPP prompt. Avoids the all-zero-reward cold start.
            tests = row[cfg.answer_key]
            tests = "\n".join(tests) if isinstance(tests, (list, tuple)) else str(tests)
            user = f"{user}\nYour code must pass these tests:\n{tests}"
        messages.append({"role": "user", "content": user})
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # gold may be a string (math answer) or a list (e.g. MBPP test_list); the reward
        # fn handles both. Lists are kept as-is and joined inside the code reward.
        records.append({"prompt": prompt, "gold": row[cfg.answer_key]})
    return records
