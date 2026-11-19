#!/usr/bin/env bash
# Lane tta: O4 phone check and prosody steps on Ada (docs/acoustic_check.md section 10, salproj.tta.o4,
# salproj.tta.prosody). Usage (from ~/sal-project-tta):
#   sbatch slurm/tta_o4.sbatch wordalign            # MMS word timings for outputs/tta/o4/align_utts.csv
#   sbatch slurm/tta_o4.sbatch recognise            # espeak phone recogniser on the items
#   sbatch --gres=none slurm/tta_o4.sbatch allosaurus   # Allosaurus on the items (CPU)
#   sbatch --gres=none slurm/tta_o4.sbatch measures     # Praat measures through Parselmouth (CPU)
#   sbatch --array=0-3 slurm/tta_o4.sbatch prosody  # phone alignment of all utterances, 4 shards
#SBATCH --account=irel
#SBATCH --qos=normal
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --job-name=tta-o4
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode076
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
STEP=$1
cd "$HOME/sal-project-tta"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sal
export PYTHONPATH="$HOME/sal-project-tta/src" SALPROJ_GIT_SHA="$(cat .git_sha)"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
for d in "$CONDA_PREFIX"/lib/python3.11/site-packages/nvidia/*/lib; do LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; done
export LD_LIBRARY_PATH
SCR=/ssd_scratch/$USER/tta
mkdir -p "$SCR/hf" "$SCR/pylib"
( flock 9; rsync -a "$HOME/sal-project/data/lahaja/data/" "$SCR/lahaja/" ) 9>"$SCR/.stage.lock"
echo "host=$(hostname) sha=$SALPROJ_GIT_SHA step=$STEP task=${SLURM_ARRAY_TASK_ID:-0}"
case "$STEP" in
  wordalign)
    # mms-1b-all from the shared read-only cache, copied to scratch so nothing writes into data/
    ( flock 9; rsync -a "$HOME/sal-project/data/hf_hub/models--facebook--mms-1b-all" "$SCR/hf_mms/" ) 9>"$SCR/.mms.lock"
    HF_HUB_CACHE="$SCR/hf_mms" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      python scripts/analysis/word_align.py --utts outputs/tta/o4/align_utts.csv --parquet-dir "$SCR/lahaja" \
      --out outputs/tta/o4/timings.csv ;;
  recognise)
    HF_HOME="$SCR/hf" python -m salproj.tta.o4 recognise --parquet-dir "$SCR/lahaja" ;;
  allosaurus)
    # --no-deps: --target would otherwise download a second torch; the env provides torch, numpy, yaml, regex
    ( flock 9; [ -d "$SCR/pylib/allo/allosaurus" ] || pip install --quiet --no-deps --target "$SCR/pylib/allo" \
        allosaurus panphon editdistance unicodecsv munkres scipy resampy numba llvmlite ) 9>"$SCR/pylib/.allo.lock"
    PYTHONPATH="$PYTHONPATH:$SCR/pylib/allo" python -m salproj.tta.o4 allosaurus --parquet-dir "$SCR/lahaja" ;;
  measures)
    ( flock 9; [ -d "$SCR/pylib/pm/parselmouth" ] || pip install --quiet --no-deps --target "$SCR/pylib/pm" \
        praat-parselmouth ) 9>"$SCR/pylib/.pm.lock"
    PYTHONPATH="$PYTHONPATH:$SCR/pylib/pm" python -m salproj.tta.o4 measures --parquet-dir "$SCR/lahaja" ;;
  prosody)
    HF_HOME="$SCR/hf" python -m salproj.tta.prosody align --parquet-dir "$SCR/lahaja" \
      --shard "${SLURM_ARRAY_TASK_ID:-0}" --nshards 4 ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
esac
