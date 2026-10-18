#!/bin/bash
# Word frequencies from hiwiki-20261001 (prereg §5.1). Run from ~/sal-project/w2 after
# downloading the dump on the login node:
#   curl -fL -o data/wiki/hiwiki-20261001-pages-articles.xml.bz2 \
#     https://dumps.wikimedia.org/hiwiki/20261001/hiwiki-20261001-pages-articles.xml.bz2
#   W2_GIT_SHA=<sha> sbatch scripts/phonology/ada_word_freq.sbatch
#SBATCH --job-name=w2-wfreq
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/wfreq-%j.out
set -euo pipefail
: "${W2_GIT_SHA:?set W2_GIT_SHA}"
export W2_GIT_SHA
~/miniconda3/envs/sal/bin/python -I scripts/phonology/word_freq.py \
  data/wiki/hiwiki-20261001-pages-articles.xml.bz2 data/derived/lahaja_refs.parquet prereg/word_freq.csv
