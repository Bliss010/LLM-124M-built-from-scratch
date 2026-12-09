#!/bin/bash
# Short GPU test (~15 minutes) before the main run. From the repo root, after prepare_data:
#   sbatch slurm/gputest.sbatch
# It checks, on the real GPU and the real data:
#   1. the GPU, bf16/fp16, torch.compile, the micro batch fitting in memory, tokens/s and MFU
#   2. SIGUSR1 -> checkpoint -> clean exit, then automatic resume (the time-limit path)
#   3. the HellaSwag eval on the GPT-2 baseline (should print acc_norm close to 0.295),
#      a quick eval of our test snapshot, samples and plots
# Read the log (logs/gpt-gputest-<jobid>.out) and look for "GPU TEST PASSED".
#
# CHECK on the cluster: partition and GPU type (`sinfo -o "%P %l %G"`), e.g. --gres=gpu:a100:1
#SBATCH --job-name=gpt-gputest
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
conda activate "$ENV_DIR"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

RUN_DIR="$RUNS_DIR/gputest"
rm -rf "$RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'bf16 capable:', torch.cuda.get_device_capability()[0] >= 8)"

ARGS=(--data_dir "$DATA_DIR" --out_dir "$RUN_DIR" --max_steps 40 --eval_every 20 --ckpt_every 1000
      --snapshot_every 40 --snapshot_steps "" --log_every 5 "$@")

echo "=== 1+2. train until step >= 12, then send SIGUSR1"
python train.py "${ARGS[@]}" &
PID=$!
for _ in $(seq 1 360); do   # wait up to 30 min (compile takes 1-3)
  sleep 5
  if ! kill -0 $PID 2>/dev/null; then break; fi
  LAST=$(grep -c '"train_loss"' "$RUN_DIR/log.jsonl" 2>/dev/null | head -n 1)
  if [ "${LAST:-0}" -ge 12 ]; then kill -USR1 $PID; break; fi
done
wait $PID; RC=$?
[ $RC -eq 0 ] && [ -f "$RUN_DIR/ckpt.pt" ] || { echo "GPU TEST FAILED: no checkpoint after SIGUSR1 (rc=$RC)"; exit 1; }
echo "=== resume to step 40"
python train.py "${ARGS[@]}" || { echo "GPU TEST FAILED: resume"; exit 1; }
grep -q '"step": 40,' "$RUN_DIR/log.jsonl" || { echo "GPU TEST FAILED: did not reach step 40"; exit 1; }

echo "=== 3. evals, samples, plots"
python eval_hellaswag.py --gpt2 --out "$RUN_DIR/eval_results.jsonl" --tasks hellaswag arc_easy || { echo "GPU TEST FAILED: eval"; exit 1; }
python eval_hellaswag.py --run_dir "$RUN_DIR" --limit 500 || { echo "GPU TEST FAILED: eval of snapshot"; exit 1; }
python sample.py --run_dir "$RUN_DIR" --max_new_tokens 30 || { echo "GPU TEST FAILED: sample"; exit 1; }
python plot.py --run_dir "$RUN_DIR" || { echo "GPU TEST FAILED: plot"; exit 1; }
echo "GPU TEST PASSED. Check tok/s and MFU above; the ETA line estimates the full 2.5B-token run."
