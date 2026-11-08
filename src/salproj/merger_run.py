"""Decode LAHAJA from the dumped CTC log-probabilities under several merger conditions (CPU, Ada).

  run    one shard: outputs/merger/<tag>/shard-XX-of-YY.jsonl (one line per utterance, one field per condition)

Conditions:
  lm          LM fusion, no merger (baseline; the merger is the only difference to the others)
  oracle      mergers for the contrasts the speaker's L1 lacks (prereg/predictions.csv status "lack")
  all         every predicted merger for every speaker (L1-agnostic)
  placebo     the k/m pair for every speaker
  detected    mergers flagged for the speaker by salproj.merger_detect (no L1 information)
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data
from salproj.merger import Config, Decoder, WordLM

CONTRAST_MERGER = {"CORONAL_NE": "dent_retro", "SIB_SH": "sib", "BREATHY": "breathy", "VLEN": "vlen"}
PREDICTED = ["dent_retro", "sib", "breathy", "vlen"]


def lacking(pred_path: str) -> dict[str, list[str]]:
    """L1 name -> merger names for the contrasts it lacks."""
    out: dict[str, list[str]] = {}
    with open(pred_path, encoding="utf-8") as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            out.setdefault(r["l1"], [])
            if r["contrast"] in CONTRAST_MERGER and r["status"] == "lack":
                out[r["l1"]].append(CONTRAST_MERGER[r["contrast"]])
    return {k: sorted(v) for k, v in out.items()}


def load_logprobs(lp_dir: str) -> tuple[dict[str, np.ndarray], list[str], int]:
    arrays: dict[str, np.ndarray] = {}
    vocab, blank = None, None
    for p in sorted(glob.glob(f"{lp_dir}/shard-*.npz")):
        meta = json.loads(Path(p + ".meta.json").read_text())
        vocab, blank = meta["vocab"], meta["blank_id"]
        with np.load(p) as z:
            arrays.update({k: z[k] for k in z.files})
    if vocab is None:
        raise FileNotFoundError(f"no log-prob shards in {lp_dir}")
    return arrays, vocab, blank


def cmd_run(args) -> None:
    arrays, vocab, blank = load_logprobs(args.logprobs)
    with gzip.open(args.decodes, "rt", encoding="utf-8") as f:
        dec = pd.DataFrame([json.loads(line) for line in f])
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_name"]
    lack = lacking(args.predictions)
    counts = {}
    with open(args.unigrams, encoding="utf-8") as f:
        for line in f:
            w, c = line.rstrip("\n").split("\t")
            if int(c) < args.min_count:
                break
            counts[w] = int(c)
    lm = WordLM(args.lm)
    cfg = Config(beam=args.beam, alpha=args.alpha, beta=args.beta, oov_penalty=args.oov,
                 switch_penalty=args.switch_penalty)
    conds = args.conditions.split(",")
    detected: dict[str, list[str]] = {}
    if any(c.startswith("detected") for c in conds):
        det = pd.read_csv(args.detection, dtype={"speaker_id": str})
        det = det[(det["flagged"] == 1) & det["merger"].isin(PREDICTED)]
        for sid, part in det.groupby("speaker_id"):
            detected[sid] = sorted(part["merger"])

    decoders: dict[tuple[str, ...], Decoder] = {}

    def decoder(mergers: list[str]) -> Decoder:
        key = tuple(sorted(mergers))
        if key not in decoders:
            decoders[key] = Decoder(vocab, blank, list(key), counts, lm, cfg)
        return decoders[key]

    rows = dec.iloc[args.shard::args.nshards]
    if args.limit:
        rows = rows.iloc[: args.limit]
    out_dir = Path(args.out_dir) / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"shard-{args.shard:02d}-of-{args.nshards:02d}"
    t0 = time.time()
    with open(out_dir / f"{stem}.jsonl", "w", encoding="utf-8") as fo:
        for r in rows.itertuples(index=False):
            lp = arrays[r.utt_id]
            l1 = spk[r.speaker_id]
            l1_lack = lack.get(l1, [])
            det_m = detected.get(str(r.speaker_id), [])
            rec = {"utt_id": r.utt_id, "l1": l1, "greedy": r.hyp}
            for c in conds:
                mergers = {
                    "lm": [],
                    "oracle": l1_lack,
                    "oracle_dr": ["dent_retro"] if "dent_retro" in l1_lack else [],
                    "oracle_dr_sib": [m for m in l1_lack if m in ("dent_retro", "sib")],
                    "all": PREDICTED,
                    "placebo": ["placebo_km"],
                    "detected": det_m,
                    "detected_dr": ["dent_retro"] if "dent_retro" in det_m else [],
                    "detected_dr_sib": [m for m in det_m if m in ("dent_retro", "sib")],
                    "only_dr": ["dent_retro"],
                    "only_sib": ["sib"],
                    "only_breathy": ["breathy"],
                    "only_vlen": ["vlen"],
                }[c]
                rec[c] = decoder(mergers).decode(lp)
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    data.write_meta(out_dir / f"{stem}.jsonl", conditions=conds, alpha=cfg.alpha, beta=cfg.beta,
                    beam=cfg.beam, spellings=cfg.spellings, oov_penalty=cfg.oov_penalty,
                    switch_penalty=cfg.switch_penalty, token_prune=cfg.token_prune, lm=args.lm,
                    min_count=args.min_count, lexicon_size=len(counts), n_utts=len(rows),
                    seconds=round(time.time() - t0, 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--logprobs", default="outputs/logprobs/lahaja-m3-ctc")
    r.add_argument("--decodes", default="results/decodes/lahaja-m3-ctc.jsonl.gz")
    r.add_argument("--speakers", default="results/speakers.csv")
    r.add_argument("--predictions", default="prereg/predictions.csv")
    r.add_argument("--lm", default="outputs/lm/hiwiki/hiwiki.4gram.bin")
    r.add_argument("--unigrams", default="outputs/lm/hiwiki/unigrams.tsv")
    r.add_argument("--min-count", type=int, default=3)
    r.add_argument("--alpha", type=float, default=0.5)
    r.add_argument("--beta", type=float, default=1.0)
    r.add_argument("--beam", type=int, default=32)
    r.add_argument("--oov", type=float, default=-15.0)
    r.add_argument("--switch-penalty", type=float, default=0.0)
    r.add_argument("--conditions", default="lm,oracle,all,placebo")
    r.add_argument("--detection", default="results/merger/detection.csv")
    r.add_argument("--tag", default="default")
    r.add_argument("--out-dir", default="outputs/merger")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    r.set_defaults(func=cmd_run)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
