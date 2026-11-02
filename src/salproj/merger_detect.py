"""Unsupervised per-speaker merger detection from CTC posteriors (no labels, no L1 information).

  detect  outputs/logprobs/... -> results/merger/detection.csv

For a merger, a token group is a set of tokens whose spellings differ only by letters of that merger
(▁त/▁ट, त/ट, ...). At each frame where one group holds at least half of the probability mass, the
confusability is 1 minus the share of the group's most probable member. A speaker's score is the
mean confusability over those frames, pooled over all the speaker's utterances. A speaker who keeps
the contrast gives the model clear evidence, so the score is near 0; a speaker who merges it gives
the model ambiguous evidence. Scores are standardised across all speakers in the test set with the
median and MAD; a speaker is flagged if z > --z. PHOIBLE status is attached only for evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data
from salproj.merger import merge_map, pool_symbols
from salproj.merger_run import CONTRAST_MERGER, PREDICTED, lacking, load_logprobs

MIN_FRAMES = 20


def groups_for(vocab: list[str], blank: int, merger: str) -> list[list[int]]:
    sym_of_token, _, n = pool_symbols(vocab, blank, merge_map([merger]))
    members: list[list[int]] = [[] for _ in range(n)]
    for t, s in enumerate(sym_of_token):
        if t != blank and s >= 0:
            members[s].append(t)
    return [g for g in members if len(g) > 1]


def speaker_scores(lps: list[np.ndarray], groups: list[list[int]]) -> tuple[float, int]:
    conf, n = 0.0, 0
    for lp in lps:
        p = np.exp(lp.astype(np.float64))
        for g in groups:
            sub = p[:, g]
            mass = sub.sum(1)
            keep = mass >= 0.5
            if keep.any():
                share = sub[keep].max(1) / mass[keep]
                conf += float((1 - share).sum())
                n += int(keep.sum())
    return (conf / n if n else float("nan")), n


def cmd_detect(args) -> None:
    arrays, vocab, blank = load_logprobs(args.logprobs)
    dec = pd.read_json(args.decodes, lines=True, compression="gzip")[["utt_id", "speaker_id"]]
    dec["speaker_id"] = dec["speaker_id"].astype(str)
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_name"]
    lack = lacking(args.predictions)
    rows = []
    for m in PREDICTED + ["placebo_km"]:
        groups = groups_for(vocab, blank, m)
        for s, part in dec.groupby("speaker_id"):
            score, n = speaker_scores([arrays[u] for u in part["utt_id"]], groups)
            l1 = spk[s]
            rows.append({"speaker_id": s, "l1": l1, "merger": m, "score": score, "frames": n,
                         "phoible_lack": int(m in lack.get(l1, [])) if l1 != "Hindi" else 0})
    df = pd.DataFrame(rows)
    for m, part in df.groupby("merger"):
        ok = part["frames"] >= MIN_FRAMES
        med = part.loc[ok, "score"].median()
        mad = 1.4826 * (part.loc[ok, "score"] - med).abs().median()
        df.loc[part.index, "z"] = (part["score"] - med) / mad if mad > 0 else np.nan
    df["flagged"] = ((df["z"] > args.z) & (df["frames"] >= MIN_FRAMES)).astype(int)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    data.write_meta(out, script="python -m salproj.merger_detect detect", z_threshold=args.z,
                    min_frames=MIN_FRAMES, contrasts=CONTRAST_MERGER)
    summ = df.groupby(["merger", "phoible_lack"])[["score", "flagged"]].mean().round(4)
    print(summ.to_string())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect")
    d.add_argument("--logprobs", default="outputs/logprobs/lahaja-m3-ctc")
    d.add_argument("--decodes", default="results/decodes/lahaja-m3-ctc.jsonl.gz")
    d.add_argument("--speakers", default="results/speakers.csv")
    d.add_argument("--predictions", default="prereg/predictions.csv")
    d.add_argument("--z", type=float, default=2.0)
    d.add_argument("--out", default="results/merger/detection.csv")
    d.set_defaults(func=cmd_detect)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
