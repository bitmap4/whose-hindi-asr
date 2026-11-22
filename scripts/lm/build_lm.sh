#!/usr/bin/env bash
# Run on Ada (CPU job, after build_kenlm.sh). Hindi Wikipedia sentences -> 4-gram KenLM binary.
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --job-name=sal-lm
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$HOME/sal-project"
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate sal
OUT=outputs/lm/hiwiki
python scripts/lm/wiki_sentences.py w2/data/wiki/hiwiki-20261001-pages-articles.xml.bz2 "$OUT"
BIN=outputs/tools/kenlm/build/bin
# 4-gram, singleton 3- and 4-grams pruned
"$BIN/lmplz" -o 4 --prune 0 0 1 1 -S 40% -T /tmp < "$OUT/sentences.txt" > "$OUT/hiwiki.4gram.arpa"
"$BIN/build_binary" "$OUT/hiwiki.4gram.arpa" "$OUT/hiwiki.4gram.bin"
rm "$OUT/hiwiki.4gram.arpa"
ls -la "$OUT"
