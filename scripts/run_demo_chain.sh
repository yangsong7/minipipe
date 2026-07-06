#!/usr/bin/env bash
# Autonomous demo chain: CPT -> SFT -> RL -> eval(record) -> leaderboard, for Qwen2.5-1.5B.
# Writes configs + all outputs under $OUT (a persistent filesystem) so a disconnect/terminate
# doesn't lose work. Launch with nohup and poll the log.
#
#   nohup bash scripts/run_demo_chain.sh /home/ubuntu/Yang/stack_py > /home/ubuntu/Yang/chain.log 2>&1 &
set -euo pipefail
cd ~/RL && source .venv/bin/activate
export HF_HOME=/home/ubuntu/Yang/hf TOKENIZERS_PARALLELISM=false

CORPUS="${1:-/home/ubuntu/Yang/stack_py}"
OUT=/home/ubuntu/Yang/demo_1.5b
LB=/home/ubuntu/Yang/leaderboard.jsonl
mkdir -p "$OUT" configs/run

# ---- generate stage configs (Yang paths; outputs persist) ----
cat > configs/run/cpt.yaml <<YAML
model: Qwen/Qwen2.5-1.5B
dataset: $CORPUS
text_key: text
max_seq_length: 2048
target_tokens: 200000000
output_dir: $OUT/cpt
lr: 5.0e-5
warmup_ratio: 0.01
weight_decay: 0.1
per_device_batch_size: 2
grad_accum: 8
bf16: true
gradient_checkpointing: true
logging_steps: 10
save_steps: 1000
YAML

cat > configs/run/sft.yaml <<YAML
model: $OUT/cpt
dataset: ise-uiuc/Magicoder-Evol-Instruct-110K
prompt_key: instruction
response_key: response
max_seq_length: 2048
max_samples: 20000
output_dir: $OUT/sft
epochs: 3
lr: 1.0e-5
warmup_ratio: 0.03
per_device_batch_size: 2
grad_accum: 8
bf16: true
gradient_checkpointing: true
logging_steps: 10
save_steps: 1000
YAML

cat > configs/run/rl.yaml <<YAML
model: $OUT/sft
dataset: google-research-datasets/mbpp
dataset_split: train
prompt_key: text
answer_key: test_list
reward: code
tests_in_prompt: true
system_prompt: "Write a single self-contained Python function that solves the problem."
num_generations: 6
max_prompt_length: 512
max_completion_length: 384
temperature: 1.0
beta: 0.04
num_iterations: 1
scale_rewards: true
lr: 1.0e-6
warmup_steps: 10
max_steps: 100
prompts_per_step: 8
grad_accum: 1
bf16: true
gradient_checkpointing: true
logging_steps: 2
save_steps: 50
output_dir: $OUT/rl
YAML

ts() { date +%H:%M:%S; }
echo "[$(ts)] === CPT (200M tokens) ==="
python -m minpipe.cli cpt --config configs/run/cpt.yaml
echo "[$(ts)] === SFT (Magicoder, 20k x3) ==="
python -m minpipe.cli sft --config configs/run/sft.yaml
echo "[$(ts)] === RL (GRPO on MBPP, 100 steps) ==="
python -m minpipe.cli rl --config configs/run/rl.yaml
echo "[$(ts)] === EVAL + leaderboard ==="
python scripts/compare_stages.py \
  --model base=Qwen/Qwen2.5-1.5B \
  --model cpt=$OUT/cpt \
  --model sft=$OUT/sft \
  --model rl=$OUT/rl \
  --bench ppl,humaneval,mbpp,gsm8k --max-samples 100 --record "$LB"
python scripts/leaderboard.py --store "$LB" --out "$OUT/LEADERBOARD.md"
echo "[$(ts)] === CHAIN DONE ==="
