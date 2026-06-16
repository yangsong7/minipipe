"""Verifiable reward functions for GRPO.

A reward fn has signature `reward(completion: str, gold, **meta) -> float`, where `gold`
is the dataset's reference (answer string, or test code) and `meta` carries any extra
per-example fields. Registry is a plain dict — pick one via the `reward` config key.
"""
from minpipe.rewards import code as _code
from minpipe.rewards import math as _math

REWARDS = {
    "math": _math.reward,
    "code": _code.reward,
}


def get_reward(name: str):
    if name not in REWARDS:
        raise KeyError(f"unknown reward '{name}'; available: {sorted(REWARDS)}")
    return REWARDS[name]
