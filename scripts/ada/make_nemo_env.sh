#!/usr/bin/env bash
# Create the conda env `nemo` on Ada for the LAHAJA Conformer checkpoints (M1-M4, NeMo hybrid RNN-T/CTC).
# A constraints file keeps pip from replacing torch (NeMo dependencies otherwise pull a newer one).
set -euo pipefail
# ~/.local/lib/python3.10/site-packages on Ada holds unrelated packages; never use it.
export PYTHONNOUSERSITE=1
CONDA="$HOME/miniconda3/bin/conda"
if "$CONDA" env list | awk '{print $1}' | grep -qx nemo; then
  echo "env nemo exists; remove it first (conda env remove -n nemo) to rebuild" >&2
  exit 1
fi
"$CONDA" create -y -n nemo --override-channels -c conda-forge python=3.10 pip sox libsndfile
"$CONDA" env config vars set -n nemo PYTHONNOUSERSITE=1
PIP=("$CONDA" run -n nemo --no-capture-output python -m pip install --no-cache-dir)
C=$(mktemp)
printf 'torch==2.2.2\ntorchaudio==2.2.2\nnumpy<2\nhuggingface_hub<0.24\nsetuptools<70\npyarrow<17\n' > "$C"
"${PIP[@]}" torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
"${PIP[@]}" "Cython<3" wheel setuptools -c "$C"
"${PIP[@]}" --no-build-isolation youtokentome -c "$C"
"${PIP[@]}" "nemo_toolkit[asr]==1.23.0" pandas rapidfuzz scikit-learn -c "$C"
"$CONDA" run -n nemo python -c "import torch, nemo; import nemo.collections.asr as a; print(torch.__version__, nemo.__version__)"
