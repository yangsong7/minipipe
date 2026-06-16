# minpipe

**A minimal, readable pipeline to train a language model end to end:**
**continued pretraining (CPT) → supervised finetuning (SFT) → reinforcement learning (GRPO),** plus evaluation and a leaderboard — all behind one CLI, in ~15 small files.

Most open-source training stacks (TRL, OpenRLHF, NeMo, Megatron) are powerful but huge. `minpipe` **distills the essential training loops** out of them into a few files you can read top to bottom, so you can actually understand and modify every stage. It runs on a single GPU for learning, and scales to a multi-GPU node for real runs.

```
 base model ──CPT──▶ domain-adapted ──SFT──▶ instruction-following ──GRPO──▶ reward-optimized ──▶ eval
              raw text            chat data                    verifiable rewards         leaderboard
```

- **CPT** — next-token training on a raw corpus (learn a domain).
- **SFT** — completion-only training on chat data (learn to follow instructions).
- **GRPO** — RL from *verifiable* rewards (code: run unit tests; math: check the answer).
- **eval + leaderboard** — measure each stage with the *right* metric and track progress.

> Single domain by default (**code**), so the whole chain is coherent: pretrain on code → finetune on coding instructions → RL on unit-tested coding tasks → evaluate on code benchmarks.

---

## Table of contents
1. [Install](#1-install)
2. [Quickstart (smoke test in minutes)](#2-quickstart)
3. [Train end to end](#3-train-end-to-end)
4. [Measure improvement (leaderboard)](#4-measure-improvement)
5. [Rent a GPU](#5-rent-a-gpu)
6. [How it works](#6-how-it-works)
7. [Use your own data/model](#7-use-your-own-datamodel)
8. [Tests](#8-tests) · [Caveats](#caveats) · [References](#references)

---

## 1. Install

Use a **Python 3.10–3.11** environment (newer Pythons lag for torch/vLLM).

```bash
git clone <your-fork-url> minpipe && cd minpipe
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # pinned; works on Lambda GPU Cloud (see §5)
# or:  pip install -e .                 # installs the package + the `minpipe` command
```

Commands below use `python -m minpipe.cli …` (works without installing). If you `pip install -e .`, you can shorten that to `minpipe …`.

Layout:
```
minpipe/            # the pipeline (read these!)
  cli.py            # one entrypoint:  cpt | sft | rl | eval
  config.py         # YAML -> dataclass configs
  scaling.py        # token-budget math
  data/             # cpt.py (packing) · sft.py (masking) · rl.py · stack_edu.py (corpus fetch)
  train/            # cpt.py · sft.py · grpo.py · vllm_rollout.py
  rewards/          # code.py (run tests) · math.py (check answer)
  eval/             # benchmarks.py · perplexity.py · runner.py · leaderboard.py
configs/            # one YAML per experiment
scripts/            # launchers, GPU bootstrap, corpus prep, leaderboard
tests/              # torch-free unit tests (run anywhere)
RUNBOOK.md COSTS.md SCALING.md DISTILL_MAP.md   # deeper docs
```

---

## 2. Quickstart

Each stage has a tiny `smoke.yaml` (135M model, a few minutes) to prove the pipeline runs before you spend real compute:

```bash
python -m minpipe.cli cpt  --config configs/cpt/smoke.yaml
python -m minpipe.cli sft  --config configs/sft/smoke.yaml
python -m minpipe.cli rl   --config configs/rl/smoke.yaml
python -m minpipe.cli eval --bench humaneval,gsm8k --model HuggingFaceTB/SmolLM2-135M-Instruct --max-samples 10
```

If those print losses / a `done →` line / an eval summary, you're good.

---

## 3. Train end to end

The turnkey example chains all three stages on **Qwen2.5-1.5B** (configs in [`configs/demo_1.5b/`](configs/demo_1.5b/), each stage feeds the next):

```bash
NGPU=$(nvidia-smi -L | wc -l)

# (optional) pre-fetch the code corpus once (Stack-Edu Python -> a local dir)
python scripts/prepare_corpus.py --language Python --max-samples 60000 --out data/stack_py
#   then set `dataset: data/stack_py` and `text_key: text` in configs/demo_1.5b/cpt.yaml

scripts/launch.sh cpt configs/demo_1.5b/cpt.yaml $NGPU   # CPT (token-budgeted)
scripts/launch.sh sft configs/demo_1.5b/sft.yaml $NGPU   # SFT from the CPT checkpoint
scripts/launch.sh rl  configs/demo_1.5b/rl.yaml  $NGPU   # GRPO from the SFT checkpoint
```

`scripts/launch.sh` picks the right parallelism automatically: **FSDP** across GPUs for CPT/SFT (HF Trainer), **DDP** for GRPO (add `use_lora: true` for 7B so a replica fits one GPU).

**Token budget (scaling).** Set `target_tokens` in a CPT config and the trainer converts it to steps:
`steps = target_tokens / (per_device_batch × grad_accum × block_size × world_size)`. See [SCALING.md](SCALING.md) — Chinchilla's ~20 tokens/param is for *from-scratch*; CPT (domain adaptation) uses far fewer and must watch for forgetting.

---

## 4. Measure improvement

**Each stage moves a different metric — measure with the right one** (this is the #1 thing people get wrong):

| Stage | Metric | Direction |
|---|---|---|
| CPT | `ppl` (held-out perplexity) | lower |
| SFT | `humaneval` / `mbpp` pass@1 | higher |
| RL  | pass@1 / accuracy | higher |

Evaluate all checkpoints at once and write a ranked board:

```bash
python scripts/compare_stages.py \
  --model base=Qwen/Qwen2.5-1.5B \
  --model cpt=experiments/demo_1.5b/cpt \
  --model sft=experiments/demo_1.5b/sft \
  --model rl=experiments/demo_1.5b/rl \
  --bench ppl,humaneval,mbpp,gsm8k --max-samples 100 --record experiments/leaderboard.jsonl
python scripts/leaderboard.py --store experiments/leaderboard.jsonl --out LEADERBOARD.md
```

### Example result (our 1.5B run)

| stage | ppl ↓ | humaneval | mbpp | gsm8k |
|---|---|---|---|---|
| base  | 3.19 | 0.15 | 0.20 | 0.04 |
| cpt   | 3.57 | 0.09 | 0.00 | 0.00 |
| **sft** | 3.37 | 0.14 | **0.48** | **0.57** |
| rl    | 3.37 | 0.14 | 0.47 | 0.54 |

What this (honestly) shows — and why the measurement matters:
- **SFT is the big win:** mbpp 0.20→0.48, gsm8k 0.04→0.57 — instruction-tuning unlocked the base model's latent ability.
- **CPT was net-negative here:** Qwen2.5-1.5B is *already* code-strong, so continued pretraining on a small repeated corpus mostly caused drift. **CPT helps when the base is weak in the target domain** (a niche language, a private codebase, an unseen distribution).
- **RL was flat:** the reward signal worked (≈0.4 pass-rate during rollouts), but 100 steps at lr 1e-6 barely moved the policy (KL ≈ 0). RL needs a real budget — more steps, bigger groups — to show gains.

The point: the pipeline + leaderboard tell you the *truth* about each stage instead of assuming every stage helps.

---

## 5. Rent a GPU

No GPU locally? Rent one by the hour. Recommended for this project: **Lambda GPU Cloud** (clean, its images ship CUDA+PyTorch on Python 3.10). Full walkthrough in [RUNBOOK.md](RUNBOOK.md); the short version:

1. **Sign up** at [cloud.lambda.ai](https://cloud.lambda.ai), add a payment method, and create/upload an **SSH key**.
2. **Launch an instance** — `1× A100-40GB` for the 1.5B demo (or `8× A100-80GB` for 7B). Attach your SSH key (and a persistent **filesystem** if you want checkpoints to survive termination).
3. **Copy the code up** (from your laptop):
   ```bash
   rsync -avz -e "ssh -i ~/.ssh/key.pem" --exclude vendor --exclude .venv --exclude experiments \
     ./ ubuntu@<INSTANCE_IP>:~/minpipe/
   ```
4. **Bootstrap + run** (on the box):
   ```bash
   ssh -i ~/.ssh/key.pem ubuntu@<INSTANCE_IP>
   bash ~/minpipe/scripts/bootstrap_lambda.sh        # venv + deps + a smoke test
   cd ~/minpipe && source .venv/bin/activate
   tmux new -s train                                 # survive disconnects
   scripts/launch.sh cpt configs/demo_1.5b/cpt.yaml $(nvidia-smi -L | wc -l)
   ```
5. **Terminate when done** — Lambda bills while the instance *exists*; terminate it from the dashboard (your results persist on the attached filesystem).

**Cost** (rough, spot): 1×A100 ≈ $1.3–1.8/hr, 8×A100 node ≈ $10–16/hr. A full 1.5B demo chain ≈ a handful of GPU-hours; see [COSTS.md](COSTS.md) for per-stage estimates. Always run the `smoke.yaml` configs first (~$1) before a long run. Other hourly-GPU options: **RunPod, Vast.ai, Modal, Paperspace**.

---

## 6. How it works

The unifying idea: **CPT and SFT are the same next-token loss differing only in which tokens are masked; RL replaces imitation with a reward.**

- **CPT** ([train/cpt.py](minpipe/train/cpt.py), [data/cpt.py](minpipe/data/cpt.py)) — pack documents into fixed `block_size` blocks, `labels = input_ids`, loss on *every* token. Plumbing delegated to HF `Trainer` (FSDP, checkpointing).
- **SFT** ([train/sft.py](minpipe/train/sft.py), [data/sft.py](minpipe/data/sft.py)) — chat templating + **completion-only masking** (prompt tokens set to `-100`), so loss flows only through the assistant's reply.
- **GRPO** ([train/grpo.py](minpipe/train/grpo.py)) — sample `G` completions per prompt, score each with a reward, compute **group-normalized advantages** (the critic-free trick), and update with a clipped policy-gradient loss + KL-to-reference. Generation via HF `.generate` or optional **vLLM**; scales with accelerate DDP (+ LoRA).
- **Rewards** ([rewards/](minpipe/rewards/)) — *verifiable*: code runs unit tests in a sandboxed subprocess; math extracts and checks the answer. The same verifier is reused at eval time.

See [DISTILL_MAP.md](DISTILL_MAP.md) for exactly which file each loop was distilled from.

---

## 7. Use your own data/model

Everything is config-driven — just point at any Hugging Face model/dataset (or a local path):

```yaml
# CPT on your corpus
model: meta-llama/Llama-3.2-1B
dataset: your-org/your-text-corpus     # or a local save_to_disk dir
text_key: text
target_tokens: 200000000

# SFT on your instructions (messages, or prompt/response columns)
dataset: your-org/your-sft-data
prompt_key: instruction
response_key: response

# GRPO on your verifiable task
dataset: your-org/your-tasks
prompt_key: question
answer_key: answer        # math: gold answer | code: unit tests (test_list)
reward: math              # or "code"
```

LoRA is opt-in (`use_lora: true`) for SFT and GRPO. For code RL, set `tests_in_prompt: true` so the model sees the test contract (avoids a zero-reward cold start).

---

## 8. Tests

Pure-Python unit tests for the tricky bits (masking, packing, rewards, advantage math, scoring, leaderboard) — torch-free, run anywhere:

```bash
for t in tests/test_*.py; do python3 "$t"; done
```

## Caveats
- **Not a security sandbox.** The code reward executes model-generated code; it limits accidental damage (resource limits + neutered destructive calls) but for untrusted models you should run training/eval inside a container. ([rewards/code.py](minpipe/rewards/code.py))
- **Single-node scope.** DDP/FSDP for one node; multi-node tensor/pipeline parallelism (Megatron-scale) is intentionally out of scope.
- vLLM rollout and multi-GPU GRPO paths are correct-by-construction but validate them on your hardware before long runs.

## License

MIT — see [LICENSE](LICENSE). (Edit the copyright holder name to your own.)

## References

**Distilled from** (clone with `scripts/clone_vendors.sh`): [TRL](https://github.com/huggingface/trl) · [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) · [open-instruct](https://github.com/allenai/open-instruct) · [litgpt](https://github.com/Lightning-AI/litgpt) · [bigcode-evaluation-harness](https://github.com/bigcode-project/bigcode-evaluation-harness) · [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) · [human-eval](https://github.com/openai/human-eval) · [SWE-bench](https://github.com/princeton-nlp/SWE-bench)

**Methods:** GRPO / DeepSeek-R1 ([paper](https://huggingface.co/papers/2402.03300)) · PPO ([paper](https://arxiv.org/abs/1707.06347)) · LoRA ([paper](https://arxiv.org/abs/2106.09685)) · Chinchilla scaling ([paper](https://arxiv.org/abs/2203.15556)) · FineWeb-Edu / FineMath data filtering.

**Datasets used in the demo:** [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) · [Magicoder-Evol-Instruct](https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K) · [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) · [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) · [GSM8K](https://huggingface.co/datasets/openai/gsm8k).

**GPUs:** [Lambda](https://lambda.ai) · [RunPod](https://runpod.io) · [Vast.ai](https://vast.ai) · [Modal](https://modal.com).
