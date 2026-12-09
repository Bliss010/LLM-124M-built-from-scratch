#!/bin/bash
# Submit the whole run at once: N chained training jobs (each starts when the previous one
# ends, for any reason, and resumes from the checkpoint), then the eval job.
#   bash slurm/submit_train.sh                          # run "main" on H200s: 2 training jobs + eval
#   GPU=a100 bash slurm/submit_train.sh                 # A100s instead (if the H200 queue is long)
#   N_JOBS=3 bash slurm/submit_train.sh main            # 3 training jobs (slower GPU)
#   bash slurm/submit_train.sh main_1b --token_budget 1e9
# A job that starts after training finished exits at once (it sees RUN/DONE).
# Explorer GPU types (sinfo, Dec 8): h200, a100 (8 h on "gpu"); avoid t4 and v100 for training.
set -euo pipefail
RUN=${1:-main}; shift || true
N_JOBS=${N_JOBS:-2}
GPU=${GPU:-h200}
mkdir -p logs

JID=$(sbatch --parsable --gres=gpu:"$GPU":1 slurm/train.sbatch "$RUN" "$@")
echo "train job 1: $JID ($GPU)"
for i in $(seq 2 "$N_JOBS"); do
  JID=$(sbatch --parsable --gres=gpu:"$GPU":1 --dependency=afterany:"$JID" slurm/train.sbatch "$RUN" "$@")
  echo "train job $i: $JID (after the previous one)"
done
EID=$(sbatch --parsable --gres=gpu:"$GPU":1 --dependency=afterany:"$JID" slurm/eval.sbatch "$RUN")
echo "eval job: $EID (after the last training job)"
echo "watch: squeue -u \$USER    log: tail -f logs/gpt-train-<jobid>.out"
