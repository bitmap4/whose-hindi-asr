#!/usr/bin/env bash
# One shard of merger decoding on CPU. Usage: sbatch --array=0-N slurm/merger.sbatch <nshards> <tag> [extra args]
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --job-name=sal-merger
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
NSHARDS=$1; TAG=$2; shift 2
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lmtools
export PYTHONPATH="$HOME/sal-project/src" OMP_NUM_THREADS=1 SALPROJ_GIT_SHA="${SALPROJ_GIT_SHA:-$(cat .git_sha)}"
python -m salproj.merger_run run --tag "$TAG" --shard "$SLURM_ARRAY_TASK_ID" --nshards "$NSHARDS" "$@"
