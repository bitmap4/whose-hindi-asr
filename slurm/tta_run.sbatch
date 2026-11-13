#!/usr/bin/env bash
# Lane tta: one array task = one talker (CPU). Usage (Ada, from ~/sal-project-tta):
#   sbatch slurm/tta_run.sbatch ref -                           # once: FLEURS Hindi reference statistics
#   sbatch --array=0-131 slurm/tta_run.sbatch main <tag>       # source, talker BN, talker memory
#   sbatch --array=0-131 --dependency=afterany:<jobid> slurm/tta_run.sbatch controls <tag>
# Large arrays stay on node-local /ssd_scratch/$USER/tta; only text returns to outputs/tta.
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=12:00:00
#SBATCH --job-name=tta-run
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
MODE=$1; TAG=$2
cd "$HOME/sal-project-tta"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
export PYTHONPATH="$HOME/sal-project-tta/src" SALPROJ_GIT_SHA="$(cat .git_sha)"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
T=${SLURM_ARRAY_TASK_ID:-0}
SCR=/ssd_scratch/$USER/tta
mkdir -p "$SCR"
( flock 9; rsync -a "$HOME/sal-project/data/lahaja/data/" "$SCR/lahaja/" ) 9>"$SCR/.stage.lock"
D=(--parquet-dir "$SCR/lahaja" --task "$T" --threads "$SLURM_CPUS_PER_TASK")
O=(--tag "$TAG" --scratch "$SCR/work")
run() { python -m salproj.tta.run "$@"; }
conda activate nemo
if [ "$MODE" = ref ]; then run ref --threads "$SLURM_CPUS_PER_TASK"; exit 0; fi
SPK=$(run speaker --parquet-dir "$SCR/lahaja" --task "$T")
echo "host=$(hostname) sha=$SALPROJ_GIT_SHA mode=$MODE tag=$TAG task=$T speaker=$SPK"
case "$MODE" in
  main)
    run encode "${D[@]}" "${O[@]}"
    conda deactivate; conda activate lmtools
    run lm "${O[@]}" --speaker "$SPK" --src encode --stage first --conditions none
    run lm "${O[@]}" --speaker "$SPK" --src encode --stage bn --conditions bnrel,bnrelm,bnrelh
    conda deactivate; conda activate nemo
    run adapt "${D[@]}" "${O[@]}"
    conda deactivate; conda activate lmtools
    run lm "${O[@]}" --speaker "$SPK" --src adapt --stage adapt --conditions ncmlex,ncmconf,knnlex,knnconf,ncmlexu,knnlexu,knnconfu
    rm -f "$SCR/work/$TAG/spk-$SPK.encode.npz" "$SCR/work/$TAG/spk-$SPK.adapt.npz" ;;
  controls)
    run controls "${D[@]}" "${O[@]}"
    conda deactivate; conda activate lmtools
    run lm "${O[@]}" --speaker "$SPK" --src controls --stage controls --conditions bnl1o,bnnat
    rm -f "$SCR/work/$TAG/spk-$SPK.controls.npz" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
