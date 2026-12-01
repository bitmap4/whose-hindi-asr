"""n-best oracle on half B: WER if the best candidate of every utterance were picked, next to the
baseline and the primary system (O5, docs/tta_o5.md deviation 8).

  python -m salproj.tta.oracle --tag o5v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data
from salproj.tta.o5_split import WORST1, WORST5
from salproj.tta.rerank import BASELINE, PRIMARY, Table, load, read_jsonl, word_errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="o5v1")
    a = ap.parse_args()
    dec = {r["utt_id"]: r for r in read_jsonl(Path("results/decodes/lahaja-m3-rnnt.jsonl.gz"))}
    refs = {u: r["ref_text"] for u, r in dec.items()}
    df, _ = load(a.tag, "lahaja")
    tab = Table(df, refs, ["lm"])
    ends = np.r_[tab.start[1:], len(tab.df)]
    hy = {r["utt_id"]: r for r in read_jsonl(Path("results/tta") / f"o5_{a.tag}_test_hyps.jsonl.gz")}
    l1 = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str}).set_index("speaker_id").l1_iso
    rows = []
    for i, u in enumerate(tab.utts):
        if hy[u]["half"] != "B":
            continue
        rows.append({"l1": l1[dec[u]["speaker_id"]], "n": tab.n_ref[u], "oracle": int(tab.err[tab.start[i]:ends[i]].min()),
                     "primary": word_errors(refs[u], hy[u][PRIMARY]), "base": word_errors(refs[u], hy[u][BASELINE]),
                     "ncand": int(ends[i] - tab.start[i])})
    d = pd.DataFrame(rows)
    out = []
    for name, m in (("all", d.l1 != ""), ("native", d.l1 == "hin"), ("non_native", d.l1 != "hin"),
                    ("worst1", d.l1 == WORST1), ("worst5", d.l1.isin(WORST5))):
        x = d[m]
        n = x.n.sum()
        out.append({"group": name, "words": int(n), "baseline_wer": round(100 * x.base.sum() / n, 2),
                    "primary_wer": round(100 * x.primary.sum() / n, 2), "oracle_wer": round(100 * x.oracle.sum() / n, 2),
                    "mean_candidates": round(float(x.ncand.mean()), 1)})
    res = pd.DataFrame(out)
    p = Path("results/tta") / f"o5_{a.tag}_test_oracle.csv"
    res.to_csv(p, index=False)
    data.write_meta(p, step="o5_oracle", tag=a.tag, half="B", primary=PRIMARY, baseline=BASELINE)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
