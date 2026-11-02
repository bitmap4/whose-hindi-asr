#!/bin/bash
# Pooled text -> verbatim word differences (references only). Run from ~/sal-project/w2:
#   W2_GIT_SHA=<sha> sbatch scripts/phonology/ada_textverb.sbatch
#SBATCH --job-name=w2-textverb
#SBATCH --account=irel
#SBATCH --partition=u22
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=logs/textverb-%j.out
set -euo pipefail
: "${W2_GIT_SHA:?set W2_GIT_SHA}"
export W2_GIT_SHA
~/miniconda3/envs/sal/bin/python -I scripts/phonology/text_verbatim_pairs.py data/derived/lahaja_refs.parquet
