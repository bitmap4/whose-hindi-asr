#!/usr/bin/env bash
# Create the conda env `nemo` on Ada for the LAHAJA Conformer checkpoints (M1-M4, NeMo hybrid RNN-T/CTC).
set -euo pipefail
CONDA="$HOME/miniconda3/bin/conda"
if "$CONDA" env list | awk '{print $1}' | grep -qx nemo; then
  echo "env nemo exists; remove it first (conda env remove -n nemo) to rebuild" >&2
  exit 1
fi
"$CONDA" create -y -n nemo --override-channels -c conda-forge python=3.10 pip "cython<3" sox libsndfile
"$CONDA" run -n nemo --no-capture-output python -m pip install --no-cache-dir \
  torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu121
"$CONDA" run -n nemo --no-capture-output python -m pip install --no-cache-dir \
  "nemo_toolkit[asr]==1.23.0" "numpy<2" "huggingface_hub<0.24" pandas rapidfuzz
"$CONDA" run -n nemo python -c "import torch, nemo; import nemo.collections.asr as a; print(torch.__version__, nemo.__version__)"
