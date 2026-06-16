"""Math reward: extract the model's final answer and check it against the gold.

Distilled from open-instruct's math_utils (last_boxed_only_string / normalize_final_answer)
and the GSM8K `#### <answer>` convention. Pure Python, no torch — unit-testable.

For production-grade symbolic equivalence, swap `answers_match` for the `math_verify`
library (see requirements.txt); this keeps a dependency-free default that handles the
common cases (boxed answers, GSM8K, plain numbers).
"""
from __future__ import annotations

import re

_BOXED = "\\boxed"


def last_boxed(text: str) -> str | None:
    """Return the content of the last \\boxed{...} in `text`, or None."""
    idx = text.rfind(_BOXED)
    if idx < 0:
        return None
    i = idx + len(_BOXED)
    if i < len(text) and text[i] == " ":  # "\boxed 42" form
        return text[i + 1 :].split("$")[0].strip()
    if i >= len(text) or text[i] != "{":
        return None
    # brace-match to handle nested {}
    depth = 0
    out = []
    for ch in text[i:]:
        if ch == "{":
            depth += 1
            if depth == 1:
                continue
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
    return "".join(out).strip()


def extract_answer(text: str) -> str | None:
    """Best-effort extraction of the final answer from a model completion."""
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed
    if "####" in text:  # GSM8K gold/solution convention
        return text.split("####")[-1].strip()
    # fall back to the last number in the text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else None


def normalize(ans: str) -> str:
    ans = ans.strip()
    ans = ans.replace("\\!", "").replace("\\,", "").replace("\\%", "").replace("%", "")
    ans = ans.replace("$", "").replace(",", "").replace(" ", "")
    ans = ans.replace("\\text{", "").replace("\\mathrm{", "").rstrip("}")
    if ans.endswith("."):
        ans = ans[:-1]
    # normalize simple numerics: "3.0" == "3"
    try:
        f = float(ans)
        return str(int(f)) if f.is_integer() else str(f)
    except ValueError:
        return ans


def answers_match(pred: str, gold: str) -> bool:
    return normalize(pred) == normalize(gold)


def reward(completion: str, gold: str, **kw) -> float:
    """1.0 if the extracted answer matches the gold answer, else 0.0."""
    pred = extract_answer(completion)
    if pred is None:
        return 0.0
    gold_ans = extract_answer(gold) or gold  # gold may itself be boxed / #### form
    return 1.0 if answers_match(pred, gold_ans) else 0.0
