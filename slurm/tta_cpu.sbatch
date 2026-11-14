#!/usr/bin/env bash
# Lane tta: run one salproj.tta module on CPU in a given conda env.
# Usage (Ada, from ~/sal-project-tta): sbatch slurm/tta_cpu.sbatch <env> <module> [args...]
#SBATCH --account=irel
#SBATCH --qos=normal
#SBATCH --partition=u22
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --job-name=tta-cpu
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
ENV=$1; MOD=$2; shift 2
cd "$HOME/sal-project-tta"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "$ENV"
export PYTHONPATH="$HOME/sal-project-tta/src" SALPROJ_GIT_SHA="$(cat .git_sha)"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "host=$(hostname) sha=$SALPROJ_GIT_SHA env=$ENV module=$MOD"
python -m "salproj.tta.$MOD" "$@"
