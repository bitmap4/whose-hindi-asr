"""Verify layer-wise linear probe curves on single-character SentencePiece tokens only.

In the original interp extraction (interp branch), multi-character SentencePiece pieces used
only the first aligned frame, even when the merger letter occurred later in the piece. This
script filters the extracted FLEURS and LAHAJA token states to pieces with exactly one
Devanagari character (after stripping the leading '▁') so the frame aligns unambiguously to
the target consonant, and writes results/analysis/interp_singlechar_probe.csv.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from salproj import data
from salproj.merger_run import lacking


def load(dir_: str) -> tuple[np.ndarray, pd.DataFrame]:
    vecs, rows = [], []
    for p in sorted(glob.glob(f"{dir_}/shard-*-of-*.npz")):
        if "limit" in p:
            continue
        with np.load(p) as z:
            vecs.append(z["vecs"])
        rows.append(pd.read_json(p.replace(".npz", ".rows.jsonl"), lines=True, dtype={"speaker_id": str}))
    return np.concatenate(vecs), pd.concat(rows, ignore_index=True)


def auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def speaker_ci(df: pd.DataFrame, rng: np.random.Generator, n: int = 200) -> tuple[float, float]:
    spk = df["speaker_id"].unique()
    by = {s: g for s, g in df.groupby("speaker_id")}
    vals = []
    for _ in range(n):
        pick = pd.concat([by[s] for s in rng.choice(spk, len(spk))])
        vals.append(auc(pick["label"].values, pick["score"].values))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/interp/lahaja-m3")
    ap.add_argument("--speakers", default="results/speakers.csv")
    ap.add_argument("--predictions", default="prereg/predictions.csv")
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default="results/analysis/interp_singlechar_probe.csv")
    args = ap.parse_args()

    fv, fr = load(f"{args.dir}/fleurs")
    lv, lr = load(f"{args.dir}/lahaja")
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_name"]
    lack = lacking(args.predictions)
    lr["l1"] = lr["speaker_id"].map(spk)

    def group(r) -> str:
        if r.l1 == "Hindi":
            return "native"
        if r.merger == "placebo_km":
            return "non-native"
        return "lacks" if r.merger in lack.get(r.l1, []) else "has"

    lr["group"] = [group(r) for r in lr.itertuples()]
    f_single = (fr["token"].str.replace("▁", "", regex=False).str.len() == 1).values
    l_single = (lr["token"].str.replace("▁", "", regex=False).str.len() == 1).values

    rng = np.random.default_rng(0)
    out = []
    n_layers = fv.shape[1]
    for subset_name, fm, lm in (("all_tokens", np.ones(len(fr), bool), np.ones(len(lr), bool)),
                                ("single_char", f_single, l_single)):
        for m in sorted(fr["merger"].unique()):
            fi = np.flatnonzero((fr["merger"].values == m) & fm)
            li = np.flatnonzero((lr["merger"].values == m) & lm)
            sub = lr.iloc[li].copy()
            for g, part in sub.groupby("group"):
                out.append({"subset": subset_name, "merger": m, "layer": "output", "group": g,
                            "n": len(part), "n_speakers": part["speaker_id"].nunique(),
                            "out_acc": round(float(part["p_argmax_is_token"].mean()), 4)})
            for layer in range(n_layers):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=3000,
                                                                         class_weight="balanced"))
                clf.fit(fv[fi, layer].astype(np.float32), fr["label"].values[fi])
                sub["score"] = clf.decision_function(lv[li, layer].astype(np.float32))
                for g, part in sub.groupby("group"):
                    lo, hi = speaker_ci(part, rng, args.boot)
                    out.append({"subset": subset_name, "merger": m, "layer": layer, "group": g,
                                "n": len(part), "n_speakers": part["speaker_id"].nunique(),
                                "auc": round(auc(part["label"].values, part["score"].values), 4),
                                "auc_lo": round(lo, 4), "auc_hi": round(hi, 4)})
    df = pd.DataFrame(out)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    data.write_meta(p, script="python scripts/analysis/check_interp_singlechar.py",
                    n_fleurs_all=int(len(fr)), n_fleurs_single=int(f_single.sum()),
                    n_lahaja_all=int(len(lr)), n_lahaja_single=int(l_single.sum()))
    print(df[df.layer == "output"].to_string(index=False))


if __name__ == "__main__":
    main()
