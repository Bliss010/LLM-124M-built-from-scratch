#!/bin/bash
# Main training job. Usage (from the repo root):  sbatch slurm/train.sbatch <run_name> [train.py args...]
#   sbatch slurm/train.sbatch main
#   sbatch slurm/train.sbatch main_1b --token_budget 1e9
# Ten minutes before the time limit, Slurm sends SIGUSR1; training checkpoints and exits.
# Submitting the same line again resumes. slurm/submit_train.sh chains jobs so this is automatic.
# Keep the same arguments for every job of one run.
#
# CHECK on the cluster: partition names, time limits and GPU types with
#   sinfo -o "%P %l %G"
# and set --partition / --gres to match (e.g. --gres=gpu:a100:1).
#SBATCH --job-name=gpt-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
conda activate "$ENV_DIR"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

RUN=${1:-main}; shift || true
RUN_DIR="$RUNS_DIR/$RUN"
if [ -f "$RUN_DIR/DONE" ]; then echo "$RUN_DIR/DONE exists: training finished already"; exit 0; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
python train.py --data_dir "$DATA_DIR" --out_dir "$RUN_DIR" "$@" &
PID=$!
trap 'echo "Time limit near: asking training to checkpoint"; kill -USR1 $PID' USR1
wait $PID; wait $PID   # the second wait covers the case where the signal interrupted the first
