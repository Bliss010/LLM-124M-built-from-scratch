# Instructions for Claude: GPT-2 124M class project

Read this file and `README.md` before doing anything. This project was built and partly run in an
earlier Claude session on a different laptop. That chat history and its memory notes are not on
this machine, so this file is the handoff.

## The project

- EECE 5644 (Intro to Machine Learning, Northeastern) team project. **The presentation is Friday,
  Dec 11, 2026.** Keep everything simple and reliable: no refactors, no new features, no clever
  changes. Make the smallest change that fixes a real problem.
- GPT-2 small (124M parameters) trained from scratch on 2.5B tokens of FineWeb-Edu (sample-10BT)
  on one GPU of Northeastern's **Explorer** cluster (Slurm), then compared with OpenAI GPT-2 124M on
  HellaSwag (main metric) and ARC-Easy (extra).
- Repo: https://github.com/Bliss010/LLM-124M-built-from-scratch (public, branch `main`).

## Files

| File | Purpose |
|---|---|
| `model.py` | GPT-2 model (pre-LN, tied embeddings, SDPA flash attention, vocab padded to 50304), HF GPT-2 weight loading, `load_checkpoint_model` |
| `prepare_data.py` | Streams FineWeb-Edu, tokenizes with tiktoken GPT-2, writes uint16 `.bin` shards (val_000000 + train_000001...) and `meta.json` |
| `train.py` | Training loop: AdamW, warmup + cosine, grad accumulation to 524,288 tokens/step, bf16, torch.compile with eager fallback, checkpoints and auto-resume, SIGUSR1 handling, `log.jsonl`, weight snapshots |
| `eval_hellaswag.py` | HellaSwag and ARC-Easy scoring for snapshots and for OpenAI GPT-2 (`--gpt2`); skips entries already scored |
| `sample.py` | Text samples from early, middle and final snapshots, written to `RUN/samples.md` |
| `plot.py` | Loss, perplexity, HellaSwag, ARC-Easy and throughput PNGs in `RUN/plots/` |
| `smoke_test.py` | CPU end-to-end test with a tiny model (exact-resume check, eval, sample, plot) |
| `slurm/` | `common.sh` (paths, conda), `setup_env.sh`, `prepare_data.sbatch`, `gputest.sbatch`, `train.sbatch`, `submit_train.sh`, `eval.sbatch` |

## How you work here

- **You cannot reach the cluster.** The user runs the commands on Explorer (in the OnDemand shell
  in the browser, or with `ssh <username>@login.explorer.northeastern.edu`) and pastes the output or
  sends screenshots. Give one step at a time, in exact copy-paste commands, and say what output to
  expect and what to send back.
- The user is not a Linux expert. Explain briefly what each command does. Don't assume they know
  Slurm.
- This laptop has no CUDA GPU worth using, so local runs are **CPU only** (smoke test, quick checks).
- **Privacy:** don't write the user's name, email or cluster username into files, commits or
  anything sent outside. Use `$USER` in paths. The repo is public.
- Keep `data/`, `runs/`, `.venv/`, `.hf_cache/`, checkpoints and `*.tgz` out of git (`.gitignore`
  covers them). Ask before pushing to GitHub.
- The `slurm/*.sh` and `*.sbatch` files must keep LF line endings (`.gitattributes` enforces this).

## Set up this Windows laptop (only if code changes or a local test are needed)

The cluster steps need nothing installed locally. For local work, in PowerShell:

```powershell
winget install Git.Git
winget install Python.Python.3.11
# reopen PowerShell
git clone https://github.com/Bliss010/LLM-124M-built-from-scratch.git
cd LLM-124M-built-from-scratch
py -3.11 -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python smoke_test.py --quick      # ~1 min; full test without --quick takes ~3-6 min
```

`smoke_test.py` prints `QUICK SMOKE TEST PASSED` (or `SMOKE TEST PASSED` for the full test) at the end. The first run downloads the small eval
datasets from Hugging Face.

## Cluster facts (checked on Explorer, Dec 8)

- Everything lives in `/scratch/$USER`: code at `~/gpt124m` (home), env at
  `/scratch/$USER/envs/gpt124m`, data at `/scratch/$USER/gpt124m/data/fineweb_edu`, runs at
  `/scratch/$USER/gpt124m/runs/<name>`, HF cache at `/scratch/$USER/hf_cache`. Slurm logs go to
  `~/gpt124m/logs/`.
- Partitions: `gpu` (8 h limit; h200, a100, v100, t4), `gpu-short` (2 h), `short` (CPU, 2 days,
  default). Training uses `gpu` with `--gres=gpu:h200:1`; the GPU test and eval use `gpu-short`.
  Never use a plain `--gres=gpu:1`, which can land on a T4 or V100.
- If the H200 queue is long, use A100s: `sbatch --gres=gpu:a100:1 slurm/gputest.sbatch` and
  `GPU=a100 bash slurm/submit_train.sh` (~4-5 h of training instead of ~2-2.5 h).
- Module `anaconda3/2024.06` (fallback `miniconda3/25.9.1`). Compute nodes have internet.
- **The login node kills `conda create` (memory limit).** `setup_env.sh` has to run in an
  interactive compute session:
  ```bash
  srun --partition=short --cpus-per-task=4 --mem=16G --time=01:00:00 --pty /bin/bash
  cd ~/gpt124m && bash slurm/setup_env.sh
  exit
  ```
  A half-built env must be deleted first: `rm -rf /scratch/$USER/envs/gpt124m`. Closing the
  terminal ends the `srun` session and stops the setup; `sbatch` jobs keep running without it.
- Files uploaded through the OnDemand file browser land in whatever folder is open there (once it
  was `~/ondemand/data/sys/dashboard/`). Check with `ls -l` that the file is where you expect.
- The code on the cluster was copied from a `.tgz` archive, not cloned with git. To update one file
  from GitHub:
  ```bash
  curl -fsSL https://raw.githubusercontent.com/Bliss010/LLM-124M-built-from-scratch/main/plot.py -o ~/gpt124m/plot.py
  ```

## Where things stood at the handoff (night of Dec 8)

Done and checked:
1. Code built and tested locally on CPU: logits match HF GPT-2 exactly, 124,439,808 parameters,
   exact resume after a stop, eval, sample and plot all work.
2. Full reference scores for OpenAI GPT-2 124M on CPU (fp32): **HellaSwag acc_norm 29.55%**
   (all 10,042 val questions) and **ARC-Easy acc 43.81%** (all 2,376 test questions). Both match the
   published numbers.
3. Code copied to `~/gpt124m` on Explorer. Partitions, module, `/scratch` and internet checked.
4. `setup_env.sh` was running in an `srun` session (conda had started downloading).

Not confirmed yet:
- Whether setup finished (`Setup complete.` at the end).
- `sbatch slurm/prepare_data.sbatch` had not been submitted yet.
- The cluster copy of `plot.py` is older than GitHub's: it plots ARC-Easy with acc_norm. Update it
  with the `curl` line above before the final plots. Nothing else differs.

**First thing to do:** have the user run this on the cluster and send the output, to see where
things are:
```bash
cd ~/gpt124m; squeue -u $USER; ls /scratch/$USER/envs/gpt124m/bin/python; cat /scratch/$USER/gpt124m/data/fineweb_edu/meta.json; ls /scratch/$USER/gpt124m/runs/ /scratch/$USER/gpt124m/runs/main/ 2>&1; ls -t logs | head
```
- No env python: setup didn't finish. Delete the env and rerun setup in `srun` (above).
- No `meta.json`: data prep hasn't finished. Check `squeue`; if no data job is running, submit
  `sbatch slurm/prepare_data.sbatch`. A rerun starts over, which is fine.
- `runs/main/DONE` exists: training is finished; go to eval and plots.

## Remaining steps (details in README "Run on the cluster")

1. Finish setup (above).
2. `sbatch slurm/prepare_data.sbatch` (CPU, ~30-90 min, ~5.2 GB). The log
   `logs/gpt-data-<jobid>.out` ends with a JSON summary including `"train_tokens": 2600000000`.
3. `sbatch slurm/gputest.sbatch` (~15 min). Look for `torch.compile OK`, the `tok/s | MFU | ETA`
   lines, GPT-2 HellaSwag acc_norm ~0.295, and `GPU TEST PASSED`.
4. `bash slurm/submit_train.sh` (or `GPU=a100 bash slurm/submit_train.sh`). It queues two chained
   8 h training jobs and the eval job. Watch with `squeue -u $USER` and
   `tail -n 20 logs/gpt-train-<jobid>.out`. If a job dies, `sbatch slurm/train.sbatch main` resumes.
5. The eval job writes `runs/main/plots/*.png`, `runs/main/samples.md` and
   `runs/main/eval_results.jsonl`; `plot.py` prints a summary table. The user downloads them through
   the OnDemand file browser for the slides.
6. **Plan B** (training not finished by Thursday evening): `sbatch slurm/eval.sbatch main` anyway.
   Every snapshot is a usable model. Or start a shorter run: `bash slurm/submit_train.sh main_1b --token_budget 1e9`.

## What results to expect

- Val loss ~3.3-3.4 at 2.5B tokens (perplexity ~27-30). Not comparable with GPT-2's own loss
  (different data), so compare the models on HellaSwag.
- HellaSwag acc_norm rising from 25% to ~28-30%, vs GPT-2's 29.55%. Each number is ±0.45 points.
- ARC-Easy acc vs GPT-2's 43.81%, ±1 point. FineWeb-Edu models often do well here.
- Throughput: H200 ~2-2.5 h, A100 ~4-5 h for the whole run (estimates; the GPU test measures it).

## Common problems

See the README troubleshooting table. The main ones: `CUDA out of memory` → `--micro_batch 16`;
`$'\r': command not found` → `sed -i 's/\r$//' slurm/*`; `loss is nan` → resubmit (it resumes),
then `--lr 3e-4` if it repeats; `torch.compile failed` → it falls back to eager automatically.
Keep the same arguments for every job of one run.
