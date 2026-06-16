#!/usr/bin/env bash
# Launch a minpipe stage with sensible distribution.
#
#   scripts/launch.sh <cpt|sft|rl> <config.yaml> [num_gpus]
#
# cpt/sft  -> HF Trainer, sharded with accelerate FSDP across [num_gpus].
# rl       -> GRPO under accelerate DDP (data parallel) across [num_gpus]. DDP keeps a full
#             model replica per GPU, so for 7B set use_lora:true in the config (a full
#             finetune replica + Adam states won't fit one 80GB GPU).
set -euo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:?usage: launch.sh <cpt|sft|rl> <config.yaml> [num_gpus]}"
CONFIG="${2:?missing config path}"

detect_gpus() { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L | wc -l | tr -d ' ' || echo 0; }
NGPU="${3:-$(detect_gpus)}"

echo "[launch] stage=$STAGE config=$CONFIG gpus=$NGPU"

case "$STAGE" in
  cpt|sft)
    if [ "$NGPU" -gt 1 ]; then
      accelerate launch --config_file scripts/accelerate_fsdp.yaml --num_processes "$NGPU" \
        -m minpipe.cli "$STAGE" --config "$CONFIG"
    else
      python -m minpipe.cli "$STAGE" --config "$CONFIG"
    fi
    ;;
  rl)
    if [ "$NGPU" -gt 1 ]; then
      accelerate launch --multi_gpu --num_processes "$NGPU" -m minpipe.cli rl --config "$CONFIG"
    else
      python -m minpipe.cli rl --config "$CONFIG"   # single process; Accelerator handles it
    fi
    ;;
  *)
    echo "unknown stage '$STAGE' (expected cpt|sft|rl)" >&2; exit 1 ;;
esac
