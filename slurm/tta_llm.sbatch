#!/usr/bin/env bash
# Lane tta, O5: Sarvam-1 scores for the n-best lists of one shard (docs/tta_o5.md).
# Usage (Ada, from ~/sal-project-tta): sbatch --array=0-<N-1>%4 slurm/tta_llm.sbatch <tag> <dataset>
#SBATCH --account=irel
#SBATCH --qos=normal
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --job-name=tta-llm
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode076
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
TAG=$1; DS=$2
cd "$HOME/sal-project-tta"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sal
export PYTHONPATH="$HOME/sal-project-tta/src" SALPROJ_GIT_SHA="$(cat .git_sha)"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false
# public model, no token; downloaded once per node into scratch
export HF_HOME=/ssd_scratch/$USER/tta/hf HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
mkdir -p "$HF_HOME"
for d in "$CONDA_PREFIX"/lib/python3.11/site-packages/nvidia/*/lib; do LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
export LD_LIBRARY_PATH
S=${SLURM_ARRAY_TASK_ID:-0}
echo "host=$(hostname) sha=$SALPROJ_GIT_SHA tag=$TAG dataset=$DS shard=$S"
( flock 9; python -c "from huggingface_hub import snapshot_download as s; print(s('sarvamai/sarvam-1'))" ) 9>"$HF_HOME/.dl.lock"
# the Sarvam-1 tokenizer config needs sentencepiece; install it (no dependencies) into scratch
PYL=/ssd_scratch/$USER/tta/pylib/spm
( flock 9; [ -d "$PYL/sentencepiece" ] || pip install --quiet --no-deps --target "$PYL" sentencepiece ) 9>"$HF_HOME/.spm.lock"
export PYTHONPATH="$PYTHONPATH:$PYL"
python -m salproj.tta.llm --tag "$TAG" --dataset "$DS" --shard "$S"
