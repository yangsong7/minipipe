#!/usr/bin/env bash
# Clone the open-source repos that minpipe was distilled from, into vendor/ (gitignored).
# Optional — only needed if you want to read the original sources referenced in DISTILL_MAP.md.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor && cd vendor

clone() { [ -d "$(basename "$1" .git)" ] && echo "skip $1 (exists)" || git clone --depth 1 "$1"; }

clone https://github.com/huggingface/trl.git                       # SFT + GRPO loops
clone https://github.com/Lightning-AI/litgpt.git                   # CPT / pretraining
clone https://github.com/OpenRLHF/OpenRLHF.git                     # RL rollout structure
clone https://github.com/allenai/open-instruct.git                 # SFT masking, code/math rewards
clone https://github.com/bigcode-project/bigcode-evaluation-harness.git  # code eval
clone https://github.com/EleutherAI/lm-evaluation-harness.git      # general eval
clone https://github.com/openai/human-eval.git                     # HumanEval + sandbox pattern
clone https://github.com/princeton-nlp/SWE-bench.git               # agentic eval (Docker harness)

echo "done — see DISTILL_MAP.md for what each module borrows from these."
