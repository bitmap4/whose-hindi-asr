#!/usr/bin/env bash
# Unsupervised per-speaker merger detection on CPU. Usage: sbatch slurm/detect.sbatch [merger_detect args]
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=sal-detect
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lmtools
export PYTHONPATH="$HOME/sal-project/src" SALPROJ_GIT_SHA="${SALPROJ_GIT_SHA:-$(cat .git_sha)}"
python -m salproj.merger_detect detect "$@"
