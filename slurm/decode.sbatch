#!/usr/bin/env bash
# One decode shard on one GPU. Do not sbatch directly: use scripts/ada/submit_decode.sh,
# which pins the code snapshot (SALPROJ_SRC) and its git SHA (SALPROJ_GIT_SHA).
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=sal-decode
# gnode004: GPU not visible inside jobs (2026-10-17); gnode069: torch "CUDA unknown error" (2026-10-19)
#SBATCH --exclude=gnode004,gnode069
# one GPU type for all shards
#SBATCH --constraint=2080ti
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
export PYTHONNOUSERSITE=1
MODEL=$1; NSHARDS=$2; BS=$3; LIMIT=${4:-0}
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
# NeMo checkpoints (LAHAJA M1-M4) need the `nemo` env (scripts/ada/make_nemo_env.sh).
case "$MODEL" in lahaja-*) conda activate nemo ;; *) conda activate sal ;; esac
: "${SALPROJ_GIT_SHA:?set by scripts/ada/submit_decode.sh}" "${SALPROJ_SRC:?set by scripts/ada/submit_decode.sh}"
export PYTHONPATH="$SALPROJ_SRC"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Stage audio and model cache on node-local SSD.
SCR=/ssd_scratch/$USER/sal
mkdir -p "$SCR"
rsync -a data/lahaja/data/ "$SCR/lahaja/"
rsync -a data/hf_hub/ "$SCR/hf_hub/"
export HF_HUB_CACHE="$SCR/hf_hub" HF_MODULES_CACHE="$SCR/hf_modules"

# CUDA 12 / cuDNN 9 libraries for onnxruntime-gpu come from torch's nvidia wheels.
for d in "$CONDA_PREFIX"/lib/python3.1*/site-packages/nvidia/*/lib; do
  LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
export LD_LIBRARY_PATH

echo "host=$(hostname) sha=$SALPROJ_GIT_SHA model=$MODEL shard=$SLURM_ARRAY_TASK_ID/$NSHARDS bs=$BS"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -m salproj.decode run --model "$MODEL" --parquet-dir "$SCR/lahaja" \
  --out-dir outputs/decodes --shard "$SLURM_ARRAY_TASK_ID" --nshards "$NSHARDS" \
  --batch-size "$BS" --limit "$LIMIT"
