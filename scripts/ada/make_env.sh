#!/usr/bin/env bash
# Create the conda env `sal` on Ada and export its full spec to envs/ada.yml.
# Uses conda-forge only (--override-channels): the Anaconda default channels
# need an interactive ToS acceptance, which we do not do.
set -euo pipefail
cd "$HOME/sal-project"
CONDA="$HOME/miniconda3/bin/conda"
if "$CONDA" env list | awk '{print $1}' | grep -qx sal; then
  echo "env sal exists; remove it first (conda env remove -n sal) to rebuild" >&2
  exit 1
fi
"$CONDA" create -y -n sal --override-channels -c conda-forge python=3.11 pip
"$CONDA" run -n sal --no-capture-output python -m pip install --no-cache-dir -r envs/ada-pip.txt
# Export; make it recreatable: no Anaconda defaults channel, PyTorch cu121 index for +cu121 wheels.
"$CONDA" env export -n sal --no-builds | grep -v '^prefix:' \
  | sed -e 's/^  - defaults$/  - nodefaults/' \
        -e 's|^  - pip:$|  - pip:\n      - --extra-index-url https://download.pytorch.org/whl/cu121|' \
  > envs/ada.yml
"$CONDA" run -n sal python -c "import torch, transformers, onnxruntime; print(torch.__version__, transformers.__version__, onnxruntime.__version__, onnxruntime.get_available_providers())"
