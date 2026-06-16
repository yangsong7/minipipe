"""Code reward: execute the model's code against unit tests, return pass/fail.

Distilled from human-eval's execution.py + open-instruct's code_utils: build
`guard + completion + test`, run it in a fresh subprocess with a wall-clock timeout,
reward 1.0 iff it exits cleanly.

DEFENSE IN DEPTH (not a true sandbox). A `reliability_guard` preamble runs first inside
the child process and (a) caps memory/CPU via resource limits and (b) neuters destructive
calls (fs deletion, process control, subprocess, fork) so a stray model generation can't
rm your files or fork-bomb the box. This matches what TRL-adjacent repos (human-eval,
open-instruct, bigcode-eval) do in-process.

It is NOT a security boundary. For untrusted models, run the whole trainer inside a
container (you're typically on a disposable cloud VM already) — the guard handles the
common *accidental* damage; the container handles *malicious* code. We deliberately skip
the heavier tiers some repos add (a separate HTTP execution service, Docker-per-call) as
unnecessary complexity for a minimal single-node pipeline.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile

# Runs at the top of the child process, before any model code. `import resource` is
# Linux/mac only; limits that misbehave on macOS (RLIMIT_AS) are gated to Linux.
_GUARD = '''\
import sys, platform
try:
    import resource
    _sys = platform.uname().system
    if _sys == "Linux":
        _m = {mem_bytes}
        resource.setrlimit(resource.RLIMIT_AS, (_m, _m))
        resource.setrlimit(resource.RLIMIT_DATA, (_m, _m))
    _c = {cpu_seconds}
    resource.setrlimit(resource.RLIMIT_CPU, (_c, _c))
except Exception:
    pass
try:
    import faulthandler; faulthandler.disable()
except Exception:
    pass
import builtins, os, shutil, subprocess as _sp
for _n in ("exit", "quit"):
    setattr(builtins, _n, None)
for _n in ("system","kill","killpg","remove","removedirs","rmdir","unlink","rename",
          "renames","replace","truncate","chmod","chown","chroot","fchmod","fchown",
          "fork","forkpty","putenv","setuid"):
    if hasattr(os, _n):
        setattr(os, _n, None)
for _n in ("rmtree", "move"):
    if hasattr(shutil, _n):
        setattr(shutil, _n, None)
for _n in ("Popen", "run", "call", "check_call", "check_output"):
    if hasattr(_sp, _n):
        setattr(_sp, _n, None)
for _m in ("ipdb", "joblib", "psutil", "tkinter"):
    sys.modules[_m] = None
'''

_HARNESS = "{guard}\n# --- model code ---\n{completion}\n\n# --- tests ---\n{test}\n"


def extract_code(text: str) -> str:
    """Pull the first ```python ...``` fenced block, else return text unchanged.

    Lets the same reward work for raw code completions (HumanEval base-style) and for
    chat-model outputs that wrap code in markdown fences (SFT/RL/MBPP-style).
    """
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def reward(completion: str, test, entry_point: str | None = None, timeout: float = 10.0,
           extract: bool = True, max_memory_mb: int = 4096, **kw) -> float:
    """1.0 if `completion` passes `test` (a script that raises/asserts on failure).

    `test` may be a string or a list of assert strings (joined). When `extract` is True,
    a fenced code block is pulled from `completion` first. A reliability guard caps memory
    (`max_memory_mb`, Linux) and CPU (~`timeout`s) and disables destructive calls.
    """
    if extract:
        completion = extract_code(completion)
    if isinstance(test, (list, tuple)):
        test = "\n".join(test)
    guard = _GUARD.format(mem_bytes=max_memory_mb * 1024 * 1024, cpu_seconds=int(timeout) + 1)
    program = _HARNESS.format(guard=guard, completion=completion, test=test)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
        f.write(program)
        f.flush()
        try:
            proc = subprocess.run(
                [sys.executable, f.name],
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return 0.0
    return 1.0 if proc.returncode == 0 else 0.0
