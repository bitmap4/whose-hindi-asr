#!/usr/bin/env bash
# Score one merger decoding tag on CPU. Usage: sbatch slurm/merger_score.sbatch <tag>
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=sal-mscore
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
TAG=$1
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lmtools
export PYTHONPATH="$HOME/sal-project/src" SALPROJ_GIT_SHA="${SALPROJ_GIT_SHA:-$(cat .git_sha)}"
python -m salproj.merger_score score --tag "$TAG"
echo "DONE merger_score $TAG"
