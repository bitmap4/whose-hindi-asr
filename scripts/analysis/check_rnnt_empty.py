"""Diagnose the 63 empty hypotheses in results/decodes/lahaja-m3-rnnt.jsonl.gz.

Re-decodes those 63 utterances with batch_size=1 using the exact same locked m3.nemo checkpoint
to determine whether the empty RNN-T outputs came from batched padding or from the RNN-T head.
Writes results/analysis/diagnostics/rnnt_empty_check.json.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import torch

from salproj import data
from salproj.decode import MODELS, _texts, load_nemo, nemo_encode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--decodes", default="results/decodes/lahaja-m3-rnnt.jsonl.gz")
    ap.add_argument("--out", default="results/analysis/diagnostics/rnnt_empty_check.json")
    args = ap.parse_args()

    with gzip.open(args.decodes, "rt", encoding="utf-8") as f:
        recs = [json.loads(l) for l in f]
    empty_recs = [r for r in recs if not r["hyp"].strip()]
    ids = {r["utt_id"] for r in empty_recs}
    wavs = dict(data.iter_audio(args.parquet_dir, ids))
    model = load_nemo(MODELS["lahaja-m3"], "cuda")

    rows = []
    n_nonempty_bs1 = 0
    for r in empty_recs:
        uid = r["utt_id"]
        enc, elen = nemo_encode(model, [(uid, wavs[uid])], "cuda")
        with torch.inference_mode():
            rnnt_bs1 = _texts(model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=enc, encoded_lengths=elen, return_hypotheses=False))[0].strip()
            lp = model.ctc_decoder(encoder_output=enc)
            ctc_bs1 = _texts(model.ctc_decoding.ctc_decoder_predictions_tensor(
                lp, decoder_lengths=elen, return_hypotheses=False))[0].strip()
        if rnnt_bs1:
            n_nonempty_bs1 += 1
        rows.append({"utt_id": uid, "duration": r["duration"], "ref_text": r["ref_text"],
                     "rnnt_bs1": rnnt_bs1, "ctc_bs1": ctc_bs1})

    out = {"n_empty_locked": len(empty_recs), "n_nonempty_at_bs1": n_nonempty_bs1,
           "n_still_empty_at_bs1": len(empty_recs) - n_nonempty_bs1, "examples": rows[:15]}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
