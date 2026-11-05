#!/usr/bin/env bash
# Download FLEURS Hindi (google/fleurs, hi_in) dev and test: native read speech outside LAHAJA,
# used only to fit probes and contrast directions for the interpretability analysis.
set -euo pipefail
REV=${FLEURS_REV:-main}
DEST="$HOME/sal-project/data/fleurs/hi_in"
mkdir -p "$DEST"
cd "$DEST"
for s in dev test; do
  [ -s "$s.tsv" ] || curl -sSfL -o "$s.tsv" "https://huggingface.co/datasets/google/fleurs/resolve/$REV/data/hi_in/$s.tsv"
  if [ ! -d "audio/$s" ]; then
    curl -sSfL -o "$s.tar.gz" "https://huggingface.co/datasets/google/fleurs/resolve/$REV/data/hi_in/audio/$s.tar.gz"
    mkdir -p audio && tar -xzf "$s.tar.gz" -C audio && rm "$s.tar.gz"
  fi
done
sha256sum dev.tsv test.tsv > SHA256SUMS
curl -sSfI "https://huggingface.co/datasets/google/fleurs/resolve/$REV/data/hi_in/test.tsv" | grep -i "x-repo-commit" > REVISION || true
wc -l dev.tsv test.tsv; ls audio/*/ | head -3; du -sh .
