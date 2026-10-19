#!/usr/bin/env bash
# Word timings for the listening clips (docs/listening_protocol.md): CTC forced alignment with
# mms-1b-all on one GPU. Only after the lead approves the protocol and the sample exists.
#   UTTS=outputs/listening/listening_utts.csv OUT=outputs/listening/timings.csv sbatch ...
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --job-name=w4-listen-align
#SBATCH --exclude=gnode004
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"; conda activate sal
: "${UTTS:?}" "${OUT:?}"
export SALPROJ_GIT_SHA=$(cat .git_sha) PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE="$HOME/sal-project/data/hf_hub"
echo "host=$(hostname) date=$(date -Is) utts=$UTTS out=$OUT"
python scripts/analysis/listening_align.py --utts "$UTTS" --parquet-dir data/lahaja/data --out "$OUT"
