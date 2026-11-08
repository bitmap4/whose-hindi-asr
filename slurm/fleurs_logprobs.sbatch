#!/usr/bin/env bash
# 1-GPU job: dump FLEURS Hindi M3 CTC logprobs (held-out detector calibration) + diagnose 63 RNN-T empties.
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --job-name=sal-fleurs-lp
#SBATCH --exclude=gnode004,gnode069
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

python -m salproj.logprobs run --fleurs-dir data/fleurs/hi_in --model lahaja-m3 --out-dir outputs/logprobs --shard 0 --nshards 1
python scripts/analysis/check_rnnt_empty.py --parquet-dir data/lahaja/data
echo "DONE fleurs_logprobs + rnnt_empty_check"
