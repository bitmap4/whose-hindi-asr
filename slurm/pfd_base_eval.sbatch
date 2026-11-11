#!/usr/bin/env bash
# 1-GPU job: Evaluate frozen Base M3 on held-out FLEURS Hindi test + LAHAJA verification.
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --job-name=sal-base-ev
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode004,gnode011,gnode056,gnode058,gnode068,gnode069,gnode077,gnode081,gnode084,gnode086
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
export PYTHONNOUSERSITE=1
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate nemo
export PYTHONPATH="$HOME/sal-project/src"
export SALPROJ_GIT_SHA="${SALPROJ_GIT_SHA:-$(cat .git_sha)}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

for d in "$CONDA_PREFIX"/lib/python3.1*/site-packages/nvidia/*/lib; do
  LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
export LD_LIBRARY_PATH

echo "host=$(hostname) date=$(date -Is)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(); print('cuda_ok:', torch.cuda.get_device_name(0))"

python -m salproj.pfd.eval --tag base_m3
echo "DONE base_m3 eval"
