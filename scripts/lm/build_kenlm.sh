#!/usr/bin/env bash
# Run on Ada (CPU job). Builds KenLM (lmplz, build_binary, python module) into conda env `lmtools`.
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=sal-kenlm
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
KENLM_COMMIT=${KENLM_COMMIT:-4cb443e60b7bf2c0ddf3c745378f76cb59e254e5}
if ! conda env list | grep -q '^lmtools '; then
  conda create -y -n lmtools -c conda-forge --override-channels python=3.11 cmake make gxx_linux-64 \
    boost-cpp zlib bzip2 xz eigen numpy
fi
conda activate lmtools
mkdir -p outputs/tools && cd outputs/tools
[ -d kenlm ] || git clone https://github.com/kpu/kenlm.git
cd kenlm && git checkout -q "$KENLM_COMMIT"
mkdir -p build && cd build
cmake .. -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" -DCMAKE_BUILD_TYPE=Release
make -j "$SLURM_CPUS_PER_TASK" lmplz build_binary
cd .. && pip install --no-build-isolation .
ls -la build/bin
python -c "import kenlm; print('kenlm python ok')"
