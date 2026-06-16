#!/usr/bin/env bash
# Run this ON a fresh Lambda GPU instance (after you SSH in) to set up minpipe.
# Assumes the project was copied to ~/RL (see the rsync command in the Lambda guide).
#
#   bash ~/RL/scripts/bootstrap_lambda.sh
#
# Lambda Stack already provides CUDA + PyTorch on system Python 3.10, so we create a
# venv that INHERITS those (--system-site-packages) and only add the lighter deps.
set -euo pipefail
cd "$(dirname "$0")/.."

# Cache models/datasets on a persistent filesystem if MINPIPE_FS is set (survives
# instance termination), e.g.:  MINPIPE_FS=/home/ubuntu/Yang bash scripts/bootstrap_lambda.sh
if [ -n "${MINPIPE_FS:-}" ]; then
  export HF_HOME="$MINPIPE_FS/hf"
  mkdir -p "$HF_HOME"
  echo "[bootstrap] HF_HOME=$HF_HOME (persistent)"
fi

python3 -m venv --system-site-packages .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
# torch is inherited from Lambda Stack; requirements.txt also pins numpy<2 / pillow / jinja2
# to override Lambda Stack's outdated system copies (see comments there).
pip install -r requirements.txt

echo "== GPUs ==" && nvidia-smi -L
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

echo "== smoke test: SFT on a 135M model (a few minutes) =="
python -m minpipe.cli sft --config configs/sft/smoke.yaml

echo
echo "bootstrap OK. Next session: cd ~/RL && source .venv/bin/activate"
echo "Real run example:  scripts/launch.sh sft configs/sft/code.yaml \$(nvidia-smi -L | wc -l)"
