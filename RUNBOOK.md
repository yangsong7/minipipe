# Runbook: multi-GPU / 7B validation on Lambda

Goal: validate the not-yet-GPU-tested paths (accelerate DDP, LoRA, adapter-disable KL ref,
vLLM) cheaply, then run a real 7B GRPO. Earlier we already smoke-passed CPT/SFT/GRPO/eval
single-GPU on a 1×A100. This scales that up.

Key facts:
- SSH key: `~/Downloads/ys1.pem` (chmod 600). User `ubuntu`. Persistent FS "Yang" → `/home/ubuntu/Yang`.
- `prompts_per_step` is **per GPU** → global batch = prompts_per_step × num_gpus.
- DDP holds a full replica per GPU → use **LoRA** for 7B (full finetune won't fit 80GB).
- Terminate the instance when done — billing runs while it exists.

---

## 0. Launch + setup (~$ for setup time)
Launch an **8×A100-80GB** instance in the **same region as the Yang filesystem**; attach the
SSH key + filesystem. Then from your Mac:
```bash
cd /Users/xuwen/Downloads/RL
rsync -avz -e "ssh -i ~/Downloads/ys1.pem" \
  --exclude vendor --exclude .venv --exclude experiments --exclude __pycache__ \
  ./ ubuntu@<IP>:~/RL/
ssh -i ~/Downloads/ys1.pem ubuntu@<IP>
# on the box:
MINPIPE_FS=/home/ubuntu/Yang bash ~/RL/scripts/bootstrap_lambda.sh   # venv + deps + SFT smoke
cd ~/RL && source .venv/bin/activate && export HF_HOME=/home/ubuntu/Yang/hf
```

## 1. Validate DDP plumbing — tiny model, 2 GPUs (~minutes, cents)
```bash
scripts/launch.sh rl configs/rl/smoke.yaml 2
```
Expect 5 `[grpo] step N reward=...` lines and `done`. Proves DDP + unwrap-generate + gather.

## 2. Validate LoRA + adapter-disable reference — tiny, 2 GPUs (~minutes, cents)
```bash
scripts/launch.sh rl configs/rl/smoke_lora.yaml 2
```
Proves `get_peft_model` wrapping and the `disable_adapter()` KL-reference path under DDP.

## 3. 7B LoRA smoke — all 8 GPUs, a few steps (~$, minutes)
Quickest check: launch the real config but stop after a few steps once you see it training:
```bash
scripts/launch.sh rl configs/rl/grpo_math_7b_multigpu.yaml 8
# watch ~5 steps of [grpo] step ... then Ctrl-C, OR temporarily set max_steps: 5 in the config
```
Confirms 7B+LoRA fits memory, generates, and steps across 8 GPUs. Watch a 2nd pane:
`watch -n5 nvidia-smi`.

## 4. Real 7B GRPO run — in tmux so it survives disconnect
```bash
tmux new -s grpo
# inside tmux:
cd ~/RL && source .venv/bin/activate && export HF_HOME=/home/ubuntu/Yang/hf
# point output at the persistent FS so checkpoints survive termination:
#   edit configs/rl/grpo_math_7b_multigpu.yaml -> output_dir: /home/ubuntu/Yang/grpo-qwen7b
scripts/launch.sh rl configs/rl/grpo_math_7b_multigpu.yaml 8 2>&1 | tee /home/ubuntu/Yang/grpo.log
# detach: Ctrl-b then d   |   reattach: tmux attach -t grpo
```
Generation is the bottleneck. To go ~3-5x faster, set `use_vllm: true` in the config (the
vLLM path is also not yet GPU-validated — sanity check a few steps first).

## 5. Evaluate the result
```bash
python -m minpipe.cli eval --bench gsm8k,humaneval --model /home/ubuntu/Yang/grpo-qwen7b \
  --max-samples 200 --batch-size 16
```
Compare against the base/SFT model to confirm RL helped.

## 6. Save + terminate
Checkpoints on `/home/ubuntu/Yang` already persist. Optionally pull logs:
```bash
# from your Mac:
rsync -avz -e "ssh -i ~/Downloads/ys1.pem" ubuntu@<IP>:/home/ubuntu/Yang/grpo.log ./
```
Then **Terminate** the instance in the Lambda dashboard and confirm it's gone.

---

## Demo chain: base → CPT → SFT → RL on Qwen2.5-1.5B (with per-stage deltas)
Cheaper than 7B and shows real movement. Configs in `configs/demo_1.5b/` chain
output→input automatically. On a 1–2 GPU box (`NGPU` below = `$(nvidia-smi -L | wc -l)`):
```bash
# (optional, faster) pre-materialize the code corpus once:
python scripts/prepare_corpus.py --language Python --max-samples 50000 --out /home/ubuntu/Yang/stack_py
#   then set dataset: /home/ubuntu/Yang/stack_py , text_key: text in configs/demo_1.5b/cpt.yaml

scripts/launch.sh cpt configs/demo_1.5b/cpt.yaml $NGPU     # token-budgeted (~200M tok)
scripts/launch.sh sft configs/demo_1.5b/sft.yaml $NGPU     # starts from the CPT ckpt
scripts/launch.sh rl  configs/demo_1.5b/rl.yaml  $NGPU     # starts from the SFT ckpt

# the payoff — one table proving each stage earned its keep, AND record to the leaderboard:
python scripts/compare_stages.py \
  --model base=Qwen/Qwen2.5-1.5B \
  --model cpt=experiments/demo_1.5b/cpt \
  --model sft=experiments/demo_1.5b/sft \
  --model rl=experiments/demo_1.5b/rl \
  --bench ppl,humaneval,mbpp,gsm8k --max-samples 200 \
  --record /home/ubuntu/Yang/leaderboard.jsonl

# render the cumulative leaderboard (persists on Yang across runs/instances):
python scripts/leaderboard.py --store /home/ubuntu/Yang/leaderboard.jsonl --out LEADERBOARD.md
```
Expect: **ppl ↓ after CPT**, **pass@1 ↑ after SFT**, **pass@1 ↑ again after RL**. See `SCALING.md`.

## Rough cost (8×A100-80GB, ~$10-16/hr spot)
- Stages 1-3 validation: ~15-25 min → **~$3-7**
- A real GRPO run is rollout-dominated: HF-generate could be many hours; vLLM cuts it
  sharply. Estimate by watching sec/step in stage 3 and multiplying by `max_steps`.
- Always validate (stages 1-3) before launching stage 4.
