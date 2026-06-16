# Distill map: minpipe module ← vendor source

> The `vendor/` reference repos are gitignored (large, third-party). Run
> `scripts/clone_vendors.sh` to fetch them locally if you want to read the original sources.

For each target module, the vendor file(s) we extract the core logic from, plus what to
keep vs. strip. Goal per loop: a single readable file, ideally < 400 lines.

## minpipe/train/cpt.py  ← litgpt
- Source: `vendor/litgpt/litgpt/pretrain.py`
- Keep: data packing/streaming, cosine LR + warmup, grad accumulation, FSDP setup,
  checkpoint save/resume.
- Strip: litgpt's custom model zoo / config registry — we load HF models directly via
  `AutoModelForCausalLM` so any HF base model works.

## minpipe/train/sft.py  ← TRL
- Source: `vendor/trl/trl/trainer/sft_trainer.py` (1763 lines) + `sft_config.py`
- Keep: chat-template formatting, completion-only loss masking, packing, the core
  `Trainer.train()` loop.
- Strip: PEFT auto-wiring, Liger, multi-modal paths, vLLM. (LoRA stays as an opt-in flag.)

## minpipe/train/grpo.py  ← TRL (math) + OpenRLHF (structure)
- Advantage/loss math + group normalization: `vendor/trl/trl/trainer/grpo_trainer.py`
  (2784 lines — reference the `_compute_loss` / advantage code only).
- Rollout/experience structure (cleaner to read): 
  `vendor/OpenRLHF/openrlhf/trainer/ppo_utils/experience_maker.py`,
  `vendor/OpenRLHF/openrlhf/trainer/ppo_trainer.py`
- Keep: group sampling (G completions/prompt), reward → group-normalized advantage,
  per-token policy-gradient loss with KL-to-ref penalty, optional vLLM generation.
- Strip: critic/value network (GRPO is critic-free), Ray multi-actor orchestration,
  replay buffer. Single-node, optionally vLLM for generation.
- **Known limitations (TODO):** the loop is single-process (no `accelerate.prepare`), so
  RL is single-GPU for now; generation uses HF `.generate` (vLLM would be ~3-5× faster).
  Both are the top follow-ups before long RL runs. CPT/SFT use HF Trainer and shard fine.

## minpipe/rewards/  ← bespoke + harness helpers
- code.py: execute unit tests in a subprocess + a `reliability_guard` preamble (memory/CPU
  RLIMITs, neutered destructive os/shutil/subprocess/fork calls) — distilled from
  `vendor/human-eval/human_eval/execution.py` and `vendor/open-instruct/.../code_utils.py`.
  Defense-in-depth, NOT a true sandbox: run the trainer in a container for untrusted models.
  Deliberately skipped vs the vendors: separate HTTP execution service + Docker-per-call
  (overkill for a minimal single-node pipeline).
- math.py: answer extraction + equivalence — use `math_verify` (HF) or open-instruct's
  `vendor/open-instruct/open_instruct/ground_truth_utils.py`.

## minpipe/eval/  ← wrap, don't reimplement
- code: `vendor/bigcode-evaluation-harness` (HumanEval, MBPP)
- math/general: `vendor/lm-evaluation-harness` (GSM8K, MATH, MMLU)
- agentic: `vendor/SWE-bench` (start with SWE-bench Lite — full is expensive)

## minpipe/data/  ← litgpt packing + HF datasets
- CPT packing: `vendor/litgpt/litgpt/data/`
- SFT/RL loaders: thin wrappers over `datasets.load_dataset` with chat templating.
