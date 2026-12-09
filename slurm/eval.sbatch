#!/bin/bash
# Evaluation for the presentation. Usage (from the repo root):  sbatch slurm/eval.sbatch <run_name>
# Runs, for every snapshot in RUNS_DIR/<run_name>/snapshots:
#   HellaSwag (full val set) for each snapshot and for OpenAI GPT-2 124M
#   ARC-Easy for the latest snapshot and for GPT-2
#   text samples at the first, middle and last snapshot (and GPT-2)
#   plots: loss, perplexity, HellaSwag, ARC-Easy, throughput -> RUN/plots/
# About 2-3 minutes per snapshot on an A100. Already-evaluated snapshots are skipped, so it can
# also be run while training is still going, to get partial results.
#
# CHECK on the cluster: partition and GPU type, as in train.sbatch.
#SBATCH --job-name=gpt-eval
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:55:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
conda activate "$ENV_DIR"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

RUN=${1:-main}
RUN_DIR="$RUNS_DIR/$RUN"
python eval_hellaswag.py --run_dir "$RUN_DIR" --gpt2 --tasks hellaswag
python eval_hellaswag.py --run_dir "$RUN_DIR" --last --gpt2 --tasks arc_easy
python sample.py --run_dir "$RUN_DIR" --gpt2
python plot.py --run_dir "$RUN_DIR"
echo "Results: $RUN_DIR/eval_results.jsonl  $RUN_DIR/samples.md  $RUN_DIR/plots/"
