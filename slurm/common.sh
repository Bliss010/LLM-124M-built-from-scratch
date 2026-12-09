# Sourced by every job script. Override any variable when submitting, e.g.
#   SCRATCH_DIR=/cslstorage/$USER sbatch slurm/train.sbatch main
# Checked on Explorer (Dec 8): /scratch/$USER exists, module anaconda3/2024.06.

SCRATCH_DIR=${SCRATCH_DIR:-/scratch/$USER}
PROJECT_DIR=${PROJECT_DIR:-$SCRATCH_DIR/gpt124m}          # everything big lives here (~16 GB at the end)
ENV_DIR=${ENV_DIR:-$SCRATCH_DIR/envs/gpt124m}
DATA_DIR=${DATA_DIR:-$PROJECT_DIR/data/fineweb_edu}       # token shards, ~5.2 GB
RUNS_DIR=${RUNS_DIR:-$PROJECT_DIR/runs}                   # checkpoints, logs, plots
export EVAL_DATA_DIR=${EVAL_DATA_DIR:-$PROJECT_DIR/eval_data}
export HF_HOME=${HF_HOME:-$SCRATCH_DIR/hf_cache}          # keep downloads off the home quota
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$PROJECT_DIR/cache/inductor}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PROJECT_DIR/cache/triton}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$PROJECT_DIR" "$RUNS_DIR" "$EVAL_DATA_DIR" logs

module load anaconda3/2024.06 2>/dev/null || module load miniconda3/25.9.1 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
