#!/usr/bin/env bash
# Single-char BPE token verification for interp layer-wise linear probes (CPU).
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=sal-interp-1c
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate nemo
export PYTHONPATH="$HOME/sal-project/src" OMP_NUM_THREADS=2
export SALPROJ_GIT_SHA="${SALPROJ_GIT_SHA:-$(cat .git_sha)}"
python scripts/analysis/check_interp_singlechar.py
echo "DONE interp_singlechar"
