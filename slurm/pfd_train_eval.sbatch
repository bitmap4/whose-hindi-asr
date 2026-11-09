#!/usr/bin/env bash
# 1-GPU job: Train one PFD/control condition on native Hindi and evaluate zero-shot on all 19 LAHAJA L1s + FLEURS test.
# Usage: sbatch slurm/pfd_train_eval.sbatch <mode> [tag] [extra train args]
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=sal-pfd
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode004,gnode011,gnode056,gnode058,gnode068,gnode069,gnode077,gnode081,gnode084,gnode086
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export PYTHONNOUSERSITE=1
MODE=$1
TAG=${2:-$MODE}
shift $(( $# < 2 ? $# : 2 ))
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate nemo
export PYTHONPATH="$HOME/sal-project/src"
export SALPROJ_GIT_SHA="${SALPROJ_GIT_SHA:-$(cat .git_sha)}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

for d in "$CONDA_PREFIX"/lib/python3.1*/site-packages/nvidia/*/lib; do
  LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
export LD_LIBRARY_PATH

echo "host=$(hostname) date=$(date -Is) mode=$MODE tag=$TAG"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(); print('cuda_ok:', torch.cuda.get_device_name(0))"

python -m salproj.pfd.train --mode "$MODE" --tag "$TAG" "$@"
python -m salproj.pfd.eval --tag "$TAG" --ckpt "outputs/pfd/$TAG/upper_fp16.pt"
echo "DONE pfd_train_eval $TAG"
