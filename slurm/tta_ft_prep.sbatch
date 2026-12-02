#!/usr/bin/env bash
# Lane tta, fine-tuning (docs/tta_ft.md): download the IndicVoices shards and write the run manifests.
# Usage (Ada, from ~/sal-project-tta): sbatch slurm/tta_ft_prep.sbatch
# The gated download uses the account's saved Hugging Face login (HF_TOKEN_PATH); the token is never printed.
#SBATCH --account=irel
#SBATCH --qos=normal
#SBATCH --partition=u22
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --job-name=tta-ftprep
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project-tta"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate nemo
export PYTHONPATH="$HOME/sal-project-tta/src" SALPROJ_GIT_SHA="$(cat .git_sha)"
export HF_HOME=/ssd_scratch/$USER/tta/hf HF_TOKEN_PATH=$HOME/.cache/huggingface/token HF_HUB_DISABLE_TELEMETRY=1
mkdir -p "$HF_HOME"
echo "host=$(hostname) sha=$SALPROJ_GIT_SHA"
python -m salproj.tta.finetune prep --root "/share1/$USER/tta-ft"
