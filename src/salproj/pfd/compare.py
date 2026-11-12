"""Paired comparison of two evaluated checkpoints on LAHAJA (CPU).

  python -m salproj.pfd.compare --tag pfd_v3_L4 --controls clean_v3_L4,rand_subspace_v3_L4,specaug_v3_L4

Reads results/pfd/<tag>_lahaja_hyps.jsonl.gz for the tag and each control, scores both against the
references in the locked base decodes with the same normalisation as salproj.pfd.eval, and reports
WER(tag) - WER(control) per subset and per L1 with a speaker-cluster bootstrap 95% CI.
Writes results/pfd/compare_<tag>.csv.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd

from salproj import data
from salproj.decode import _counts
from salproj.pfd.eval import spk_bootstrap_delta

WORST5 = {"Assamese", "Kashmiri", "Bodo", "Nepali", "Dogri"}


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
    ap.add_argument("--speakers", type=Path, default=Path("results/speakers.csv"))
    args = ap.parse_args()

    with gzip.open(args.ctc_locked, "rt", encoding="utf-8") as f:
        refs = [json.loads(line) for line in f]
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_name"]
    new = score(load_hyps(args.dir / f"{args.tag}_lahaja_hyps.jsonl.gz"), refs, spk)
    out = []
    for ctl in args.controls.split(","):
        base = score(load_hyps(args.dir / f"{ctl}_lahaja_hyps.jsonl.gz"), refs, spk)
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
                            "spk_better": si, "spk_worse": sw})
    df = pd.DataFrame(out)
    path = args.dir / f"compare_{args.tag}.csv"
    df.to_csv(path, index=False)
    data.write_meta(path, script="python -m salproj.pfd.compare", tag=args.tag, controls=args.controls)
    keep = df["subset"].isin(["all_19", "non_native_18", "native_hindi", "worst5_l1s", "l1:Assamese"])
    print(df[keep].to_string(index=False))


if __name__ == "__main__":
    main()
