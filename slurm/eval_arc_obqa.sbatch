#!/bin/bash
# ARC-Challenge and OpenBookQA for OpenAI GPT-2 and (optionally) our checkpoint.
# Usage, from the repo root:
#   sbatch slurm/eval_arc_obqa.sbatch                          # GPT-2 only
#   sbatch slurm/eval_arc_obqa.sbatch /path/to/step_004769.pt  # GPT-2 and our model
# A few minutes on one GPU. Results: results_arc_obqa.jsonl in the repo folder.
#SBATCH --job-name=gpt-arc-obqa
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
conda activate "$ENV_DIR"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

if [ $# -ge 1 ]; then
  python eval_arc_obqa.py --gpt2 --ckpt "$@"
else
  python eval_arc_obqa.py --gpt2
fi
