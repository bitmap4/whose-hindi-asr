"""Paired comparison of two evaluated checkpoints on LAHAJA (CPU).

  python -m salproj.pfd.compare --tag pfd_v3_L4 --controls clean_v3_L4,rand_subspace_v3_L4,specaug_v3_L4

Reads results/pfd/<tag>_lahaja_hyps.jsonl.gz for the tag and each control, scores both against the
references in the locked base decodes with the same normalisation as salproj.pfd.eval, and reports
WER(tag) - WER(control) per subset and per L1 with a speaker-cluster bootstrap 95% CI and two
paired tests over speakers (two-sided): a sign-flip permutation test on the pooled WER difference
(exact when a subset has at most 16 speakers, else 100,000 random flips, seed 2026) and a Wilcoxon
signed-rank test on per-speaker WER differences. The control `locked` is frozen M3 (the locked decodes).
Writes results/pfd/compare_<tag>.csv.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data
from salproj.decode import _counts
from salproj.pfd.eval import spk_bootstrap_delta

WORST5 = {"Assamese", "Kashmiri", "Bodo", "Nepali", "Dogri"}


def signflip_p(pn: pd.DataFrame, pb: pd.DataFrame, n_perm: int = 100_000, seed: int = 2026) -> float:
    gn = pn.groupby("speaker_id")[["n", "err"]].sum()
    gb = pb.groupby("speaker_id")[["n", "err"]].sum().loc[gn.index]
    d = (gn["err"] - gb["err"]).values.astype(float)
    obs = abs(d.sum())
    k = len(d)
    if k <= 16:
        signs = 1 - 2 * ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1)
        return float(np.mean(np.abs(signs @ d) >= obs - 1e-9))
    rng = np.random.default_rng(seed)
    stats = np.abs(rng.choice([-1.0, 1.0], size=(n_perm, k)) @ d)
    return float((1 + np.sum(stats >= obs - 1e-9)) / (1 + n_perm))


def wilcoxon_p(pn: pd.DataFrame, pb: pd.DataFrame) -> float:
    from scipy.stats import wilcoxon

    gn = pn.groupby("speaker_id")[["n", "err"]].sum()
    gb = pb.groupby("speaker_id")[["n", "err"]].sum().loc[gn.index]
    d = (gn["err"] / gn["n"] - gb["err"] / gb["n"]).values
    return float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0


def locked_hyps(ctc: Path, rnnt: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for head, path in (("ctc", ctc), ("rnnt", rnnt)):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for r in map(json.loads, f):
                out.setdefault(r["utt_id"], {})[head] = r["hyp"]
    return out


def load_hyps(path: Path) -> dict[str, dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return {r["utt_id"]: r for r in map(json.loads, f)}


def score(hyps: dict[str, dict], refs: list[dict], spk: pd.Series) -> pd.DataFrame:
    rows = []
    for r in refs:
        uid, sid = r["utt_id"], str(r["speaker_id"])
        rt = data.normalize_min(r["ref_text"])
        for head in ("ctc", "rnnt"):
            c = _counts(rt, data.normalize_min(hyps[uid][head]))
            rows.append({"utt_id": uid, "speaker_id": sid, "l1": spk[sid], "scenario": r["scenario"],
                         "head": head, "n": c["w_n"], "err": c["w_sub"] + c["w_del"] + c["w_ins"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--controls", required=True, help="comma-separated tags")
    ap.add_argument("--dir", type=Path, default=Path("results/pfd"))
    ap.add_argument("--ctc-locked", type=Path, default=Path("results/decodes/lahaja-m3-ctc.jsonl.gz"))
    ap.add_argument("--rnnt-locked", type=Path, default=Path("results/decodes/lahaja-m3-rnnt.jsonl.gz"))
    ap.add_argument("--speakers", type=Path, default=Path("results/speakers.csv"))
    args = ap.parse_args()

    with gzip.open(args.ctc_locked, "rt", encoding="utf-8") as f:
        refs = [json.loads(line) for line in f]
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_name"]
    new = score(load_hyps(args.dir / f"{args.tag}_lahaja_hyps.jsonl.gz"), refs, spk)
    out = []
    for ctl in args.controls.split(","):
        hyps = (locked_hyps(args.ctc_locked, args.rnnt_locked) if ctl == "locked"
                else load_hyps(args.dir / f"{ctl}_lahaja_hyps.jsonl.gz"))
        base = score(hyps, refs, spk)
        for head in ("ctc", "rnnt"):
            dn, db = new[new["head"] == head], base[base["head"] == head]
            subsets = [("all_19", None), ("non_native_18", dn["l1"] != "Hindi"),
                       ("native_hindi", dn["l1"] == "Hindi"), ("worst5_l1s", dn["l1"].isin(WORST5))]
            subsets += [(f"l1:{x}", dn["l1"] == x) for x in sorted(dn["l1"].unique())]
            for name, m in subsets:
                pn = dn if m is None else dn[m.values]
                pb = db if m is None else db[m.values]
                d, lo, hi, dw, si, sw = spk_bootstrap_delta(pn, pb)
                out.append({"tag": args.tag, "control": ctl, "head": head, "subset": name,
                            "wer_tag": round(100 * pn["err"].sum() / pn["n"].sum(), 2),
                            "wer_control": round(100 * pb["err"].sum() / pb["n"].sum(), 2),
                            "delta_pp": d, "ci_lo": lo, "ci_hi": hi, "delta_words": dw,
                            "spk_better": si, "spk_worse": sw, "n_spk": int(pn["speaker_id"].nunique()),
                            "p_signflip": round(signflip_p(pn, pb), 5),
                            "p_wilcoxon": round(wilcoxon_p(pn, pb), 5)})
    df = pd.DataFrame(out)
    path = args.dir / f"compare_{args.tag}.csv"
    df.to_csv(path, index=False)
    data.write_meta(path, script="python -m salproj.pfd.compare", tag=args.tag, controls=args.controls)
    keep = df["subset"].isin(["all_19", "non_native_18", "native_hindi", "worst5_l1s", "l1:Assamese"])
    print(df[keep].to_string(index=False))


if __name__ == "__main__":
    main()
