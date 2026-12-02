#!/usr/bin/env bash
# Lane tta, fine-tuning (docs/tta_ft.md): train one run from M3, then decode LAHAJA, IndicVoices Hindi
# valid and FLEURS Hindi test with it. Usage: sbatch slurm/tta_ft.sbatch <exposure|control>
#SBATCH --account=irel
#SBATCH --qos=normal
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --job-name=tta-ft
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode076,gnode048,gnode084
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
RUN=$1
cd "$HOME/sal-project-tta"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate nemo
export PYTHONPATH="$HOME/sal-project-tta/src" SALPROJ_GIT_SHA="$(cat .git_sha)"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
SCR=/ssd_scratch/$USER/tta
mkdir -p "$SCR"
ROOT=/share1/$USER/tta-ft
echo "host=$(hostname) sha=$SALPROJ_GIT_SHA run=$RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -m salproj.tta.finetune train --root "$ROOT" --run "$RUN" --scratch "$SCR/ft-$RUN" --workers 6
rm -rf "$SCR/ft-$RUN"
( flock 9; rsync -a "$HOME/sal-project/data/lahaja/data/" "$SCR/lahaja/" ) 9>"$SCR/.stage.lock"
for DS in lahaja indicvoices fleurs; do
  python -m salproj.tta.finetune decode --root "$ROOT" --run "$RUN" --dataset "$DS" --parquet-dir "$SCR/lahaja"
done
