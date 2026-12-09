#!/bin/bash
# Stream FineWeb-Edu sample-10BT and tokenize 10M val + 2.6B train tokens into $DATA_DIR (~5.2 GB).
# Expected: about 30-90 minutes, mostly download speed. Needs internet on the compute node.
#   sbatch slurm/prepare_data.sbatch
#   sbatch slurm/prepare_data.sbatch --train_tokens 1.1e9      # smaller budget
# If compute nodes have no internet, run on a login node instead (if your cluster allows it):
#   source slurm/common.sh && conda activate $ENV_DIR && python prepare_data.py --out_dir $DATA_DIR --num_proc 4
#
# CHECK on the cluster: the CPU partition name and its time limit (`sinfo -o "%P %l"`).
#SBATCH --job-name=gpt-data
#SBATCH --partition=short
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
conda activate "$ENV_DIR"

python prepare_data.py --out_dir "$DATA_DIR" --num_proc "${SLURM_CPUS_PER_TASK:-16}" "$@"
du -sh "$DATA_DIR"
