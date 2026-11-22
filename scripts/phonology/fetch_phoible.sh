#!/usr/bin/env bash
# Download the PHOIBLE 2.0 phoneme table and citation map at the tagged commit,
# into data/phoible/ (git-ignored), and verify the checksum of phoible.csv.
# Source: https://github.com/phoible/dev, tag v2.0 = commit 862bec9af5db42e3c9ceedeaa378bf4c6fa0ec8b
set -euo pipefail

COMMIT=862bec9af5db42e3c9ceedeaa378bf4c6fa0ec8b
SHA256=cc19b7a15b7614f6c10d359cb62fbbf8692da46aef53feb1de09a561e336b618
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$ROOT/data/phoible"
BASE="https://raw.githubusercontent.com/phoible/dev/$COMMIT"

mkdir -p "$OUT"
curl -fsSL -o "$OUT/phoible.csv" "$BASE/data/phoible.csv"
curl -fsSL -o "$OUT/InventoryID-Bibtex.csv" "$BASE/mappings/InventoryID-Bibtex.csv"
curl -fsSL -o "$OUT/phoible-references.bib" "$BASE/data/phoible-references.bib"

got="$(shasum -a 256 "$OUT/phoible.csv" | cut -d' ' -f1)"
if [[ "$got" != "$SHA256" ]]; then
  echo "checksum mismatch for phoible.csv: $got" >&2
  exit 1
fi
echo "PHOIBLE v2.0 ($COMMIT) in $OUT; sha256 ok"
