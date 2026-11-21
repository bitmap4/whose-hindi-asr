#!/usr/bin/env bash
# Lane tta, O5 (docs/tta_o5.md): one array task = one shard: encode (GPU), beam (CPU pool), score (GPU).
# Usage (Ada, from ~/sal-project-tta):
#   sbatch --array=0-<N-1>%4 slurm/tta_o5.sbatch <tag> <N> <lahaja|fleurs|indicvoices> [limit]
# IndicVoices (gated) is downloaded per node into scratch with the account's saved Hugging Face login
# (HF_TOKEN_PATH points at the token file; the token is never printed or copied).
# Log-prob arrays stay on node-local scratch and are deleted at the end; only text returns to outputs/.
#SBATCH --account=irel
#SBATCH --qos=normal
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --job-name=tta-o5
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode076
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
TAG=$1; N=$2; DS=$3; LIMIT=${4:-0}
cd "$HOME/sal-project-tta"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export PYTHONPATH="$HOME/sal-project-tta/src" SALPROJ_GIT_SHA="$(cat .git_sha)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
S=${SLURM_ARRAY_TASK_ID:-0}
SCR=/ssd_scratch/$USER/tta
mkdir -p "$SCR"
PQ=$SCR/lahaja
if [ "$DS" = indicvoices ]; then
  PQ=$SCR/indicvoices/hindi
  conda activate sal
  ( flock 9; [ -f "$PQ/valid-00000-of-00001.parquet" ] || HF_HOME=$SCR/hf HF_TOKEN_PATH=$HOME/.cache/huggingface/token \
      hf download ai4bharat/IndicVoices hindi/valid-00000-of-00001.parquet --repo-type dataset \
      --local-dir "$SCR/indicvoices" > /dev/null ) 9>"$SCR/.iv.lock"
  conda deactivate
else
  ( flock 9; rsync -a "$HOME/sal-project/data/lahaja/data/" "$SCR/lahaja/" ) 9>"$SCR/.stage.lock"
fi
O=(--tag "$TAG" --dataset "$DS" --shard "$S" --nshards "$N" --limit "$LIMIT" --scratch "$SCR/o5"
   --parquet-dir "$PQ" --gazetteer "${GAZ:-results/tta/gazetteer.tsv.gz}")
echo "host=$(hostname) sha=$SALPROJ_GIT_SHA tag=$TAG dataset=$DS shard=$S/$N limit=$LIMIT"
conda activate nemo
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK python -m salproj.tta.o5 encode "${O[@]}"
conda deactivate; conda activate lmtools
python -m salproj.tta.o5 beam "${O[@]}" --workers "$SLURM_CPUS_PER_TASK"
conda deactivate; conda activate nemo
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK python -m salproj.tta.o5 score "${O[@]}"
rm -f "$SCR/o5/$TAG/$DS/lp-$S.npz"
