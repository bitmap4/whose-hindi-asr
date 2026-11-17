#!/usr/bin/env bash
# Lane tta: run one salproj.tta module on one GPU with LAHAJA staged on node-local scratch.
# Usage (Ada, from ~/sal-project-tta): sbatch slurm/tta_gpu.sbatch <module> [args...]
#   e.g. sbatch slurm/tta_gpu.sbatch models inspect
# The parquet directory is passed as --parquet-dir by this script.
#SBATCH --account=irel
#SBATCH --qos=normal
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --job-name=tta-gpu
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode076
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
MOD=$1; shift
cd "$HOME/sal-project-tta"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export PYTHONPATH="$HOME/sal-project-tta/src" SALPROJ_GIT_SHA="$(cat .git_sha)"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
SCR=/ssd_scratch/$USER/tta
mkdir -p "$SCR"
( flock 9; rsync -a "$HOME/sal-project/data/lahaja/data/" "$SCR/lahaja/" ) 9>"$SCR/.stage.lock"
conda activate nemo
echo "host=$(hostname) sha=$SALPROJ_GIT_SHA module=$MOD"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
python -m "salproj.tta.$MOD" "$@" --parquet-dir "$SCR/lahaja"
