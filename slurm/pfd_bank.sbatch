#!/usr/bin/env bash
# 1-GPU job: Extract 10-axis LEACE phonological feature bank at layer 6 from native Hindi speech.
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=sal-pfd-bank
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

for d in "$CONDA_PREFIX"/lib/python3.1*/site-packages/nvidia/*/lib; do
  LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
done
export LD_LIBRARY_PATH

echo "host=$(hostname) date=$(date -Is)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(); print('cuda_ok:', torch.cuda.get_device_name(0))"

LAYER=${1:-6}
OUT_BANK=${2:-outputs/pfd/leace_bank.pt}
OUT_CSV=${3:-results/pfd/bank_separability.csv}
python -m salproj.pfd.extract_bank --layer "$LAYER" --cv-dir data/cv22_hi --fleurs-dir data/fleurs_train --out-bank "$OUT_BANK" --out-csv "$OUT_CSV"
# Remove raw archives once unpacked to stay well inside home2 quota
rm -f data/cv22_hi/audio/hi/train/hi_train_0.tar data/cv22_hi/audio/hi/dev/hi_dev_0.tar data/fleurs_train/data/hi_in/audio/train.tar.gz
echo "DONE pfd_bank L$LAYER"
