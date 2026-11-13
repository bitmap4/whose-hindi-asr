"""Score lane tta: WER per group, condition and search, with talker-bootstrap CIs of the change.

  score   results/tta/<tag>_wer.csv       group x search x cond: speakers, words, WER, delta vs none, CI
          results/tta/<tag>_speakers.csv  per talker x search x cond: words, errors (for later models)

Groups: each L1, `native` (Hindi), `non_native`, `all`, and `worst5` (the five L1s with the highest
baseline M3 CTC WER in the pfd branch's results/wer_by_l1.csv: asm, kas, brx, npi, dgo). The CI of a
WER change resamples talkers with replacement within the group (2,000 draws, seed 0). Text
normalisation salproj.data.normalize_min; reference field `text`.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
from pathlib import Path

import jiwer
import numpy as np
import pandas as pd

from salproj import data

WORST5 = ("asm", "kas", "brx", "npi", "dgo")


def errors(ref: str, hyp: str) -> tuple[int, int]:
    r, h = data.normalize_min(ref), data.normalize_min(hyp)
    n = len(r.split())
    if not h:
        return n, n
    o = jiwer.process_words(r, h)
    return n, o.substitutions + o.deletions + o.insertions


def load(kind_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(str(kind_dir / "*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    if not rows:
        return pd.DataFrame(columns=["utt_id"])
    df = pd.DataFrame(rows)
    return df.groupby("utt_id", as_index=False).first()  # one row per utterance, all conditions


def cmd_score(args) -> None:
    root = Path(args.out_dir) / args.tag
    with gzip.open(args.decodes, "rt", encoding="utf-8") as f:
        dec = pd.DataFrame([json.loads(line) for line in f])[["utt_id", "speaker_id", "ref_text"]]
    dec["speaker_id"] = dec["speaker_id"].astype(str)
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_iso"]
    recs = []
    for search in ("greedy", "lm"):
        df = load(root / search)
        if df.empty:
            continue
        df = df.merge(dec, on="utt_id", validate="1:1")
        conds = [c for c in df.columns if c not in ("utt_id", "speaker_id", "ref_text")]
        for r in df.itertuples(index=False):
            row = r._asdict()
            for c in conds:
                h = row[c]
                if not isinstance(h, str):
                    continue
                n, e = errors(row["ref_text"], h)
                recs.append((row["speaker_id"], search, c, n, e))
    u = pd.DataFrame(recs, columns=["speaker_id", "search", "cond", "n", "err"])
    per = u.groupby(["speaker_id", "search", "cond"], as_index=False)[["n", "err"]].sum()
    per["l1"] = per["speaker_id"].map(spk)
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / f"{args.tag}_speakers.csv", index=False)

    def groups(l1: str) -> list[str]:
        g = [l1, "all", "native" if l1 == "hin" else "non_native"]
        return g + (["worst5"] if l1 in WORST5 else [])

    g = per.assign(group=per["l1"].map(groups)).explode("group")
    rows = []
    rng = np.random.default_rng(0)
    for (grp, search), part in g.groupby(["group", "search"]):
        piv = part.pivot_table(index="speaker_id", columns="cond", values=["n", "err"], aggfunc="sum")
        if "none" not in piv["err"].columns:
            continue
        spks = piv.index.to_numpy()
        idx = rng.integers(0, len(spks), size=(2000, len(spks)))
        n_none = piv["n"]["none"].to_numpy()
        e_none = piv["err"]["none"].to_numpy()
        base = 100 * e_none.sum() / n_none.sum()
        for c in piv["err"].columns:
            ok = piv["err"][c].notna().to_numpy()
            e_c = piv["err"][c].fillna(0).to_numpy()
            n_ok = n_none * ok
            wer = 100 * e_c[ok].sum() / n_ok.sum()
            d_boot = 100 * ((e_c[idx] - e_none[idx] * ok[idx]).sum(1)) / n_ok[idx].sum(1)
            rows.append({"group": grp, "search": search, "cond": c, "speakers": int(ok.sum()),
                         "words": int(n_ok.sum()), "wer": round(wer, 2),
                         "delta": round(wer - 100 * (e_none * ok).sum() / n_ok.sum(), 2),
                         "ci_lo": round(float(np.percentile(d_boot, 2.5)), 2),
                         "ci_hi": round(float(np.percentile(d_boot, 97.5)), 2),
                         "base_wer": round(base, 2)})
    res = pd.DataFrame(rows)
    p = out / f"{args.tag}_wer.csv"
    res.to_csv(p, index=False)
    data.write_meta(p, script="python -m salproj.tta.score score", tag=args.tag, reference="text",
                    normalisation="salproj.data.normalize_min",
                    bootstrap="talkers within group, 2000 draws, seed 0", n_speakers=int(per["speaker_id"].nunique()))
    show = res[res["group"].isin(["all", "native", "non_native", "worst5", "asm"])]
    print(show.pivot_table(index=["search", "group"], columns="cond", values="delta").round(2).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--tag", default="v1")
    s.add_argument("--out-dir", default="outputs/tta")
    s.add_argument("--results-dir", default="results/tta")
    s.add_argument("--speakers", default="results/speakers.csv")
    s.add_argument("--decodes", default="results/decodes/indicconformer-600m-ctc.jsonl.gz",
                   help="any locked decode file; only ref_text and speaker_id are read")
    s.set_defaults(func=cmd_score)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
