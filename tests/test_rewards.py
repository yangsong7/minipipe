"""Tests for verifiable rewards (math: torch-free; code: subprocess) and the
group-normalized advantage (skipped if torch is unavailable).

Run: python3 tests/test_rewards.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minpipe.rewards.math import extract_answer, reward as math_reward
from minpipe.rewards.code import reward as code_reward


# ---- math ----
def test_extract_boxed():
    assert extract_answer("blah \\boxed{42} blah") == "42"
    assert extract_answer("nested \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"


def test_extract_gsm8k_and_lastnumber():
    assert extract_answer("reasoning #### 18") == "18"
    assert extract_answer("the result is 7 then 99 apples") == "99"


def test_math_reward_match_and_mismatch():
    assert math_reward("so \\boxed{42}", "42") == 1.0
    assert math_reward("so \\boxed{41}", "42") == 0.0
    # gold given in GSM8K form
    assert math_reward("answer is 18", "Janet... #### 18") == 1.0
    # numeric normalization 3.0 == 3
    assert math_reward("\\boxed{3.0}", "3") == 1.0


def test_math_reward_no_answer():
    assert math_reward("I have no idea", "5") == 0.0


# ---- code ----
def test_code_reward_pass_and_fail():
    good = "def add(a, b):\n    return a + b"
    assert code_reward(good, "assert add(1, 2) == 3") == 1.0
    bad = "def add(a, b):\n    return a - b"
    assert code_reward(bad, "assert add(1, 2) == 3") == 0.0


def test_code_reward_timeout():
    loop = "def f():\n    while True:\n        pass"
    assert code_reward(loop, "f()", timeout=1.0) == 0.0


def test_code_reward_extracts_fenced_block():
    # chat-style output with prose + fenced code (RL / MBPP path)
    out = "Sure!\n```python\ndef mul(a, b):\n    return a * b\n```\nDone."
    assert code_reward(out, "assert mul(2, 3) == 6") == 1.0


def test_code_reward_accepts_list_of_tests():
    good = "def inc(x):\n    return x + 1"
    assert code_reward(good, ["assert inc(1) == 2", "assert inc(5) == 6"]) == 1.0
    assert code_reward(good, ["assert inc(1) == 3"]) == 0.0


# ---- reliability guard ----
def test_guard_neuters_dangerous_symbols():
    # the guard runs before the test code; if it worked, these are all None
    checks = (
        "import os, subprocess\n"
        "assert os.remove is None\n"
        "assert os.system is None\n"
        "assert os.fork is None\n"
        "assert subprocess.Popen is None\n"
    )
    assert code_reward("", checks) == 1.0


def test_guard_prevents_file_deletion():
    import os
    import tempfile

    fd, path = tempfile.mkstemp()
    os.close(fd)
    try:
        # uncaught os.remove -> raises (it's None) -> non-zero exit -> reward 0.0
        r = code_reward("", f"import os\nos.remove({path!r})")
        assert r == 0.0
        assert os.path.exists(path), "guard must prevent the file from being deleted"
    finally:
        os.remove(path)  # real os here, in the test process — fine


def test_guard_memory_limit_linux():
    import platform

    if platform.uname().system != "Linux":
        print("skip test_guard_memory_limit_linux (RLIMIT_AS only enforced on Linux)")
        return
    # try to allocate ~8GB with a 256MB cap -> MemoryError -> reward 0.0
    bomb = "x = bytearray(8 * 1024 * 1024 * 1024)"
    assert code_reward("", bomb, max_memory_mb=256) == 0.0


# ---- advantage (needs torch) ----
def test_group_normalize_advantage():
    try:
        import torch
    except ImportError:
        print("skip test_group_normalize_advantage (torch not installed)")
        return
    from minpipe.train.grpo import group_normalize

    # two groups of 2: [1,0] and [1,1]
    r = torch.tensor([1.0, 0.0, 1.0, 1.0])
    adv = group_normalize(r, num_generations=2, scale=False)
    # group means 0.5 and 1.0 -> advantages [0.5,-0.5, 0,0]
    assert torch.allclose(adv, torch.tensor([0.5, -0.5, 0.0, 0.0]))
    # all-equal group -> zero advantage (no divide-by-zero blowup)
    adv2 = group_normalize(torch.tensor([1.0, 1.0]), num_generations=2, scale=True)
    assert torch.allclose(adv2, torch.zeros(2), atol=1e-3)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
