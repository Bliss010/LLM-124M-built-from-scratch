#!/bin/bash
# One-time setup. Run on a LOGIN node from the repo root (it needs internet), ~10 minutes:
#   bash slurm/setup_env.sh
# Creates the conda env, caches the eval data (HellaSwag, ARC-Easy) and OpenAI's GPT-2 weights
# so GPU jobs can run offline, and runs a 10-second CPU check of the model code.
set -euo pipefail
source slurm/common.sh

if [ ! -d "$ENV_DIR" ]; then
  conda create -y -p "$ENV_DIR" python=3.11
fi
conda activate "$ENV_DIR"
pip install --upgrade pip
pip install -r requirements.txt      # the default Linux torch wheel includes CUDA

python model.py
python eval_hellaswag.py --download_only --data_dir "$EVAL_DATA_DIR"
python -c "import tiktoken; tiktoken.get_encoding('gpt2')"   # caches the tokenizer files
python smoke_test.py --quick
echo "Setup complete. Env: $ENV_DIR  Project: $PROJECT_DIR  HF cache: $HF_HOME"
