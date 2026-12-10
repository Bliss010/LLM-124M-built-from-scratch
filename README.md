# GPT-2 small (124M) from scratch on FineWeb-Edu

EECE 5644 team project. A GPT-2-style language model written from scratch in PyTorch, trained on
2.5B tokens of FineWeb-Edu on one cluster GPU, and compared with OpenAI's GPT-2 124M on HellaSwag
(and ARC-Easy).

| | |
|---|---|
| Model | 12 layers, 12 heads, d_model 768, context 1024, GPT-2 tokenizer (tiktoken), tied embeddings, pre-LayerNorm, GELU; 124.4M parameters (124.5M with the vocab padded to 50304 for speed) |
| Attention | `F.scaled_dot_product_attention(is_causal=True)`: the flash kernel on A100/H100 |
| Precision | bf16 autocast on Ampere and newer; fp16 with a gradient scaler on older GPUs (V100); `torch.compile` with an automatic fallback to eager |
| Data | FineWeb-Edu `sample-10BT`, streamed: 10M held-out validation tokens + 2.6B training tokens, as uint16 shards |
| Optimizer | AdamW (0.9, 0.95), weight decay 0.1 on matrices and embeddings only, peak LR 6e-4, 250 warmup steps, cosine decay to 6e-5, gradient clipping 1.0 |
| Batch | 524,288 tokens per step (2^19) through gradient accumulation; 4,769 steps for 2.5B tokens |
| Evaluation | validation loss and perplexity; HellaSwag acc_norm for every snapshot and for GPT-2; ARC-Easy at the end; text samples at early, middle and final checkpoints |

## Files

| File | What it does |
|---|---|
| `model.py` | The model. It loads OpenAI's GPT-2 weights too (`GPT.from_pretrained`), so both models go through the same eval code. |
| `prepare_data.py` | Streams FineWeb-Edu, tokenizes it with tiktoken, and writes `val_000000.bin` plus `train_*.bin` (100M tokens each). |
| `train.py` | Training with logging (loss, LR, grad norm, tokens/s, MFU), checkpoints, snapshots, and automatic resume. `--token_budget` sets the run length. |
| `eval_hellaswag.py` | HellaSwag and ARC-Easy multiple-choice accuracy (acc and acc_norm) for snapshots and GPT-2. |
| `sample.py` | Text from 4 prompts at the first, middle and last snapshot (and GPT-2), with the same seed for each, written to `samples.md`. |
| `plot.py` | PNGs: loss, perplexity, HellaSwag, ARC-Easy and throughput. |
| `smoke_test.py` | CPU smoke test (about 5 minutes). |
| `slurm/` | `setup_env.sh`, `prepare_data.sbatch`, `gputest.sbatch`, `train.sbatch`, `submit_train.sh`, `eval.sbatch`, `common.sh` |

## Time, compute and storage

Throughput figures are estimates from published nanoGPT/llm.c numbers for this model size. The
GPU test job measures the real number before you commit to the full run.

| Step | Where | Expected time |
|---|---|---|
| `setup_env.sh` | interactive `srun` session | ~10–15 min |
| `prepare_data.sbatch` (2.6B tokens) | CPU job, 16 cores | ~30–90 min (download speed) |
| `gputest.sbatch` | 1 GPU | ~15 min |
| Training, 2.5B tokens, A100 (150–190k tok/s, MFU ~35–45%) | 1 GPU | **~4–5 h** (one 8 h job) |
| Training on an H100/H200 | 1 GPU | ~2–2.5 h |
| Training on a V100 (fp16, ~50–70k tok/s) | 1 GPU | ~10–14 h (2 jobs), or use `--token_budget 1e9` (~5 h) |
| `eval.sbatch` (12 snapshots + GPT-2, samples, plots) | 1 GPU | ~20–40 min on an A100 |

Storage under `/scratch/$USER/gpt124m` (or `/cslstorage`; set `SCRATCH_DIR`):

| Item | Size |
|---|---|
| Token shards (10M val + 2.6B train) | 5.2 GB |
| `ckpt.pt` (latest full checkpoint, with optimizer state) | 1.5 GB |
| 12 weights-only snapshots (steps 100, 250, 500, 1000, … 4500, 4769) | 6.0 GB |
| HF cache (GPT-2 weights, eval sets, streaming metadata) | ~0.6 GB |
| Conda env (`$SCRATCH_DIR/envs/gpt124m`, mostly CUDA torch) | ~6 GB |
| **Total** | **~13 GB of data and runs, ~19 GB with the env** |

Streaming means the FineWeb-Edu parquet files (~25+ GB for sample-10BT) are never stored.

## Timeline to Friday, Dec 11

1. **Tue Dec 8:** copy to the cluster, run `setup_env.sh`, and submit `prepare_data.sbatch`. When it finishes, submit `gputest.sbatch`.
2. **Tue night or Wed morning:** if the GPU test passed, run `bash slurm/submit_train.sh`. It queues two chained training jobs and the eval job.
3. **Wed–Thu:** training ends after ~2–2.5 h on an H200 (~4–5 h on an A100), plus queue wait. The eval job then writes the plots and samples.
4. **Plan B:** if training is not finished by Thursday evening, run `sbatch slurm/eval.sbatch main` anyway. Every snapshot so far is a usable model, and the eval skips snapshots it has already scored.

## Run on the cluster

**1. Copy the code.** In PowerShell on the laptop (this excludes the local venv, data and runs), with `<login-host>` set to your cluster's login node:
```powershell
tar --exclude=.venv --exclude=.hf_cache --exclude=runs --exclude=data --exclude=__pycache__ -czf "$env:TEMP\gpt124m.tgz" -C "C:\Users\User\Desktop\124M LLM" .
```
```powershell
scp "$env:TEMP\gpt124m.tgz" <user>@<login-host>:~/
```
Then on the cluster:
```bash
mkdir -p ~/gpt124m && tar -xzf ~/gpt124m.tgz -C ~/gpt124m && cd ~/gpt124m
```
All later commands run from `~/gpt124m`.

**2. Cluster specifics (checked on Explorer, Dec 8).** The scripts are already set for these:
- Training runs on partition `gpu` (8 h limit) with `--gres=gpu:h200:1`. The GPU test and eval run on `gpu-short` (2 h limit, usually a shorter queue).
- Data prep runs on the default CPU partition `short` (2-day limit).
- The env uses module `anaconda3/2024.06`, and all files go under `/scratch/$USER`.
- The `gpu` partition also has T4 and V100 cards. Never train with a plain `--gres=gpu:1`, which could land on one of those.
- If the H200 queue is long, use A100s instead: `sbatch --gres=gpu:a100:1 slurm/gputest.sbatch`, then `GPU=a100 bash slurm/submit_train.sh` (A100s take ~4–5 h, still one 8 h job).

To see which GPUs are free right now (`idle` or `mix` means available):
```bash
sinfo -p gpu -o "%G %t %D" | grep -E "h200|a100"
```

**3. One-time setup in an interactive compute session** (~10–15 min). Explorer's login node kills `conda create`, so start a session first. The setup creates the env, caches HellaSwag, ARC-Easy and the GPT-2 weights, and runs the quick CPU test. Keep the window open until it prints `Setup complete.`:
```bash
srun --partition=short --cpus-per-task=4 --mem=16G --time=01:00:00 --pty /bin/bash
cd ~/gpt124m && bash slurm/setup_env.sh
exit
```
If an earlier attempt died halfway, delete the env first: `rm -rf /scratch/$USER/envs/gpt124m`.
To keep data on lab storage instead, put `SCRATCH_DIR=/cslstorage/<path>` in front of this and every later command, or edit `common.sh`.

**4. Prepare the data** (CPU job, ~30–90 min, ~5.2 GB):
```bash
sbatch slurm/prepare_data.sbatch
```
Check `logs/gpt-data-<jobid>.out`; it ends with a JSON summary (`"train_tokens": 2600000000`). If compute nodes have no internet, the job fails right away; then run the command shown in the header of `prepare_data.sbatch` on a login node.

**5. GPU test** (~15 min). It trains 40 steps on the real data, sends itself SIGUSR1 at step 12 to check the save-and-resume path, scores GPT-2 on the full HellaSwag and ARC-Easy, and runs the sample and plot scripts:
```bash
sbatch slurm/gputest.sbatch
```
In `logs/gpt-gputest-<jobid>.out`, check these lines:
- `GPU TEST PASSED` at the end.
- `torch.compile OK`. If it says `failed`, training continues without compile, about 1.3–1.5× slower.
- the step lines: `... k tok/s | MFU ...% | ETA ... h`. The ETA is for the full 2.5B-token run. If it is over ~12 h (a slow GPU), use a smaller `--token_budget`.
- `gpt2 | hellaswag | n=10042 | ... acc_norm 0.29xx`. It should be within a few tenths of the CPU reference, 29.55% (bf16 shifts a handful of answers).

**6. Train.** This submits two chained 8 h jobs (the second resumes from the checkpoint, or exits at once if training already finished), then the eval job:
```bash
bash slurm/submit_train.sh
```
Other variants:
```bash
N_JOBS=3 bash slurm/submit_train.sh main                  # slower GPU: more chained jobs
bash slurm/submit_train.sh main_1b --token_budget 1e9      # shorter run under a different name
```
Watch the run with `squeue -u $USER` and `tail -f logs/gpt-train-<jobid>.out`. If a job dies for any reason, `sbatch slurm/train.sbatch main` resumes from the last checkpoint (at most 250 steps, ~15 min, are lost). Keep the same arguments for every job of one run.

**7. Evaluate.** `submit_train.sh` queues this already; to run it by hand (it also works mid-training):
```bash
sbatch slurm/eval.sbatch main
```
Results land in `$SCRATCH_DIR/gpt124m/runs/main/`: `plots/*.png`, `samples.md` and `eval_results.jsonl`. `plot.py` also prints a summary table. Copy them to the laptop with `scp -r <user>@<login-host>:/scratch/<user>/gpt124m/runs/main/plots .`.

## Test locally (CPU)

```powershell
C:\Python313\python.exe -m venv .venv
```
```powershell
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
```
```powershell
.\.venv\Scripts\pip install -r requirements.txt
```
```powershell
.\.venv\Scripts\python smoke_test.py
```
Add `--gpt2 300` to also score OpenAI GPT-2 on 300 HellaSwag questions (~2 min, downloads ~550 MB once), or `--quick` for a 30-second check.
To test the data pipeline on a few documents, run `.\.venv\Scripts\python prepare_data.py --out_dir data\fineweb_tiny --train_tokens 2e6 --val_tokens 2e5 --shard_tokens 1e6 --num_proc 2`.

### What was tested locally (Dec 8, CPU, Windows, torch 2.15)

- The model gives the same logits as HuggingFace `GPT2LMHeadModel` from the same weights (max difference 2e-7), and GPT-2 small has exactly 124,439,808 parameters.
- `prepare_data.py` streamed real FineWeb-Edu (2M tokens), wrote val and train shards, and the shards decode back to text.
- A tiny model (2 layers) trains: validation loss falls from 10.86 (≈ ln 50257) to 2.33 in 60 steps.
- Stopping at step 25 and resuming gives exactly the same losses as an uninterrupted run (difference 0.0), so the data position and optimizer state are restored. Stale log lines are removed, and a finished run is not restarted.
- `eval_hellaswag.py` scores snapshots on HellaSwag and ARC-Easy and skips finished entries when rerun. Full CPU reference for OpenAI GPT-2 124M (fp32, Dec 8, `runs/gpt2_reference_cpu.jsonl`):
  - **HellaSwag, all 10,042 val questions: acc_norm 29.55%** (acc 28.58%). This matches the published 29.55% for this scoring method.
  - **ARC-Easy, all 2,376 test questions: acc 43.81%** (acc_norm 38.17%). This matches the lm-eval-harness number for GPT-2, 43.81%.
  - Run time: 93 min and 14 min on the laptop CPU.
- `sample.py` and `plot.py` run end to end, and the plots were checked by eye.
- The Slurm scripts pass `bash -n` (syntax only) and have LF line endings.

### Still to check on the cluster (the GPU test covers 1–6)

1. The CUDA code paths: bf16 autocast, fused AdamW, flash attention, `torch.compile`, pinned memory.
2. The auto-chosen micro batch fits in memory: 64 on 80 GB, 32 on 40 GB, 16 on 24–32 GB. On an out-of-memory error, pass `--micro_batch 16`.
3. Real throughput and MFU, and therefore the true run time.
4. SIGUSR1 delivery through the job script, and resuming.
5. GPT-2's full HellaSwag acc_norm on GPU in bf16 (29.55% on CPU in fp32).
6. The fp16 path on V100-class GPUs (only if you get one).
7. ~~Partition names, the conda module, `/scratch` paths, internet on compute nodes~~: checked on Explorer, Dec 8.
8. Streaming the full 2.6B tokens (only 2M were streamed locally).
9. `--signal=B:USR1@600` with `submit_train.sh` chaining, in a real 8 h job.

## What to expect

- **Validation loss:** about 3.3–3.4 at 2.5B tokens (perplexity ~27–30) on FineWeb-Edu. That number is not comparable with GPT-2's loss on its own WebText data, so compare the models on HellaSwag.
- **HellaSwag acc_norm:** rising from 25% (random) to roughly 28–30%. That is at or slightly below OpenAI GPT-2 124M (29.55% with this script), which saw far more tokens; FineWeb-Edu's quality makes up much of the gap. Each HellaSwag number is ±0.45 points (1 s.e.).
- **ARC-Easy (plain acc):** FineWeb-Edu models usually do relatively well here, since the data is filtered for educational content. GPT-2 124M scores 43.8% (random ≈ 25%), ±1 point. The plot uses plain acc because it is ARC's standard metric; per-token normalization favors short wrong answers and gives GPT-2 only 38.2%.
- **Not evaluated, on purpose:** ARC-Challenge and OpenBookQA sit at or near chance for any model this size (ARC-Challenge was built to defeat simple models, and OpenBookQA has only 500 questions, ±2 points).
- **Samples:** random tokens at step 100, grammatical but wandering text by ~0.5B tokens, mostly on-topic sentences at the end.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` | `--micro_batch 16` (or 8); the effective batch stays 524,288 tokens |
| `torch.compile failed ...` in the log | Training continues in eager mode automatically; or pass `--compile off` to skip the attempt |
| A job ended without `training finished` | `sbatch slurm/train.sbatch main` (same arguments): it resumes |
| `loss is nan; stopping` | Resubmit: it resumes from the last good checkpoint. If it repeats, lower `--lr` to 3e-4 |
| No A100 available for hours | Use any GPU with ≥ 24 GB, and `--token_budget 1e9` if the ETA is too long |
| `$'\r': command not found` | The scripts got Windows line endings: `sed -i 's/\r$//' slurm/*` |

## ARC-Challenge and OpenBookQA

`eval_extra.py` evaluates both models on ARC-Challenge and OpenBookQA, using the same scoring as `eval_hellaswag.py`. Run: `sbatch slurm/eval_extra.sbatch /path/to/step_004769.pt`

| | Ours | GPT-2 124M | Random |
|---|---|---|---|
| ARC-Challenge (acc) | 19.6% | 18.8% | 25% |
| OpenBookQA (acc_norm) | 29.4% | 27.0% | 25% |

Both models are near chance, as expected for this size. Ours is slightly ahead, within noise.
