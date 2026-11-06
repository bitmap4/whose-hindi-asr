"""Score merger-decoding outputs: WER by speaker group and within-class confusion rate per merger.

  score  outputs/merger/<tag>/shard-*.jsonl -> results/merger/<tag>_wer.csv, <tag>_confusion.csv

Speaker groups: "lacks <merger>" = non-native speakers whose L1 lacks that contrast; "has all" =
non-native speakers whose L1 lacks none of the four; "native" = Hindi L1.
Within-class confusion: over character alignments (unit-cost Levenshtein, normalize_min text) of
reference and hypothesis, the share of reference letters of a merger class that the hypothesis
replaced by another letter of the same class.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd
from rapidfuzz.distance import Levenshtein

from salproj import data
from salproj.decode import _counts
from salproj.merger import MERGERS
from salproj.merger_run import PREDICTED, lacking


def load(tag_dir: str) -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(f"{tag_dir}/shard-*.jsonl")):
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f]
    return pd.DataFrame(rows)


def confusions(ref: str, hyp: str, classes: list[str]) -> tuple[int, int]:
    """(reference letters in classes, of these replaced by another member of the same class)."""
    member = {ch: i for i, cls in enumerate(classes) for ch in cls}
    n = sum(ch in member for ch in ref)
    k = 0
    for op in Levenshtein.editops(ref, hyp):
        if op.tag == "replace":
            a, b = ref[op.src_pos], hyp[op.dest_pos]
            if a in member and member.get(b) == member[a] and a != b:
                k += 1
    return n, k


def cmd_score(args) -> None:
    df = load(Path(args.out_dir) / args.tag)
    ref = pd.read_json(args.decodes_ref, lines=True, compression="gzip")[["utt_id", "ref_text", "speaker_id"]]
    df = df.merge(ref, on="utt_id", validate="1:1")
    lack = lacking(args.predictions)
    known = ("greedy", "lm", "oracle", "detected", "all", "placebo")
    conds = [c for c in known if c in df.columns]
    conds += [c for c in df.columns if c not in conds and c not in ("utt_id", "l1", "ref_text", "speaker_id")]

    def groups(l1: str) -> list[str]:
        if l1 == "Hindi":
            return ["native"]
        ms = lack.get(l1, [])
        return [f"lacks {m}" for m in ms] if ms else ["has all"]

    wer_rows, conf_rows = [], []
    recs = []
    for r in df.itertuples(index=False):
        rt = data.normalize_min(r.ref_text)
        for c in conds:
            ht = data.normalize_min(getattr(r, c))
            cnt = _counts(rt, ht)
            rec = {"utt_id": r.utt_id, "l1": r.l1, "cond": c, "n": cnt["w_n"],
                   "err": cnt["w_sub"] + cnt["w_del"] + cnt["w_ins"]}
            for m in PREDICTED + ["placebo_km"]:
                n, k = confusions(rt, ht, MERGERS[m])
                rec[f"{m}_n"], rec[f"{m}_k"] = n, k
            recs.append(rec)
    u = pd.DataFrame(recs)
    u["group"] = u["l1"].map(lambda x: groups(x))
    u = u.explode("group")
    for (g, c), part in u.groupby(["group", "cond"]):
        wer_rows.append({"group": g, "cond": c, "n_utts": part["utt_id"].nunique(),
                         "words": int(part["n"].sum()),
                         "wer": round(100 * part["err"].sum() / part["n"].sum(), 2)})
        for m in PREDICTED + ["placebo_km"]:
            n, k = part[f"{m}_n"].sum(), part[f"{m}_k"].sum()
            conf_rows.append({"group": g, "cond": c, "merger": m, "letters": int(n), "confused": int(k),
                              "rate_pct": round(100 * k / n, 3) if n else None})
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("wer", wer_rows), ("confusion", conf_rows)):
        p = out / f"{args.tag}_{name}.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        data.write_meta(p, script="python -m salproj.merger_score score", tag=args.tag,
                        normalisation="salproj.data.normalize_min", n_utts=int(df.shape[0]))
    u.to_csv(out / f"{args.tag}_utterances.csv.gz", index=False)
    print(pd.DataFrame(wer_rows).pivot(index="group", columns="cond", values="wer").to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--tag", default="default")
    s.add_argument("--out-dir", default="outputs/merger")
    s.add_argument("--results-dir", default="results/merger")
    s.add_argument("--decodes-ref", default="results/decodes/lahaja-m3-ctc.jsonl.gz")
    s.add_argument("--predictions", default="prereg/predictions.csv")
    s.set_defaults(func=cmd_score)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
