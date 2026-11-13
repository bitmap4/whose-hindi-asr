"""Overlap of LAHAJA references with the text of the 4-gram LM (docs/tta_o5.md).

For each utterance: does any 8-word sequence of its `text` reference (normalize_min) occur in the LM
training sentences? Reported by scenario (Read, Extempore). Run on Ada (lmtools env, CPU):

  python -m salproj.tta.contam --sentences ~/sal-project/outputs/lm/hiwiki/sentences.txt \
      --decodes results/decodes/lahaja-m3-rnnt.jsonl.gz --out results/tta/o5_contam.csv
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict

import pandas as pd

from salproj import data

N = 8


def ngrams(words: list[str], n: int = N):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sentences", required=True)
    ap.add_argument("--decodes", default="results/decodes/lahaja-m3-rnnt.jsonl.gz")
    ap.add_argument("--out", default="results/tta/o5_contam.csv")
    a = ap.parse_args()
    utts = []
    with gzip.open(a.decodes, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            utts.append((r["utt_id"], r["scenario"], data.normalize_min(r["ref_text"]).split()))
    owner = defaultdict(set)
    for u, _, w in utts:
        for g in ngrams(w):
            owner[hash(g)].add(u)
    hit = set()
    full = {" ".join(w) for _, _, w in utts if len(w) >= N}
    full_hit = set()
    n_lines = 0
    with open(a.sentences, encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            w = data.normalize_min(line).split()
            for g in ngrams(w):
                us = owner.get(hash(g))
                if us:
                    hit |= us
            if len(w) >= N:
                s = " ".join(w)
                if s in full:
                    full_hit.add(s)
    rows = []
    df = pd.DataFrame(utts, columns=["utt_id", "scenario", "words"])
    df["long"] = df.words.map(len) >= N
    df["hit"] = df.utt_id.isin(hit)
    df["full"] = df.words.map(" ".join).isin(full_hit)
    for sc, g in list(df.groupby("scenario")) + [("all", df)]:
        rows.append({"scenario": sc, "n_utts": len(g), "n_8plus_words": int(g.long.sum()),
                     "n_with_8gram_in_lm": int(g.hit.sum()),
                     "share_of_8plus": round(g.hit.sum() / max(g.long.sum(), 1), 4),
                     "n_full_sentence_in_lm": int(g.full.sum())})
    pd.DataFrame(rows).to_csv(a.out, index=False)
    data.write_meta(a.out, step="o5_contam", n=N, sentences=a.sentences, lm_lines=n_lines)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
