#!/usr/bin/env bash
# Download the LAHAJA paper's Conformer checkpoints M1-M4 (links from github.com/AI4Bharat/Lahaja README).
set -euo pipefail
DEST="$HOME/sal-project/data/lahaja_models"
mkdir -p "$DEST"
for m in m1 m2 m3 m4; do
  [ -s "$DEST/$m.nemo" ] || curl -sSfL -o "$DEST/$m.nemo.part" "https://lahaja.objectstore.e2enetworks.net/$m.nemo" && mv -f "$DEST/$m.nemo.part" "$DEST/$m.nemo" 2>/dev/null || true
done
( cd "$DEST" && sha256sum m?.nemo > SHA256SUMS && ls -l )
