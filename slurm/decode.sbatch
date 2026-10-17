#!/usr/bin/env bash
# One decode shard on one GPU.  Submit from ~/sal-project on Ada:
#   sbatch --array=0-7 slurm/decode.sbatch whisper-large-v3 8 8
#   sbatch --array=0-7 slurm/decode.sbatch mms-1b-all 8 4
#   sbatch --array=0-7 slurm/decode.sbatch indicconformer-600m 8 1
# Smoke test (first 16 utts of shard 0):  sbatch --array=0 slurm/decode.sbatch <model> 8 <bs> 16
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=sal-decode
# gnode004: GPU not visible inside jobs (nvidia-smi: No devices found), 2026-10-17
#SBATCH --exclude=gnode004
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
MODEL=$1; NSHARDS=$2; BS=$3; LIMIT=${4:-0}
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sal
export SALPROJ_GIT_SHA=$(cat .git_sha)
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Stage audio and model cache on node-local SSD.
SCR=/ssd_scratch/$USER/sal
mkdir -p "$SCR"
rsync -a data/lahaja/data/ "$SCR/lahaja/"
rsync -a data/hf_hub/ "$SCR/hf_hub/"
export HF_HUB_CACHE="$SCR/hf_hub" HF_MODULES_CACHE="$SCR/hf_modules"

# CUDA 12 / cuDNN 9 libraries for onnxruntime-gpu come from torch's nvidia wheels.
for d in "$CONDA_PREFIX"/lib/python3.11/site-packages/nvidia/*/lib; do
  LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
export LD_LIBRARY_PATH

echo "host=$(hostname) sha=$SALPROJ_GIT_SHA model=$MODEL shard=$SLURM_ARRAY_TASK_ID/$NSHARDS bs=$BS"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -m salproj.decode run --model "$MODEL" --parquet-dir "$SCR/lahaja" \
  --out-dir outputs/decodes --shard "$SLURM_ARRAY_TASK_ID" --nshards "$NSHARDS" \
  --batch-size "$BS" --limit "$LIMIT"
