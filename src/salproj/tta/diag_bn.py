"""Diagnose talker BatchNorm statistics on M3 for a few talkers (CPU, Ada; nemo env).

For each talker: per-layer distance between the stored (source) BatchNorm statistics and the
statistics pooled over the talker's frames under the source model, and greedy WER when talker
statistics (one round, no fixed point) are installed in all layers, in the first k layers, or
per utterance (each utterance normalised by its own statistics).

  python -m salproj.tta.diag_bn --parquet-dir D --tasks 0,40 [--threads 4]
"""

from __future__ import annotations

import argparse
import json

import jiwer
import numpy as np

from salproj import data
from salproj.tta.run import _collect, _forward, _get, _install, greedy, speaker_list, utt_table


def wer(refs: list[str], hyps: list[str]) -> float:
    r = [data.normalize_min(x) for x in refs]
    h = [data.normalize_min(x) or "<empty>" for x in hyps]
    return round(100 * jiwer.wer(r, h), 2)


def main() -> None:
    import torch

    from salproj.tta.m3 import features, load_m3, vocab_of

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--speakers", default="results/speakers.csv")
    ap.add_argument("--tasks", default="0")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    meta = data.load_meta(a.parquet_dir)
    ref = dict(zip(meta["utt_id"], meta["text"]))
    utts = utt_table(a.parquet_dir, a.speakers)
    model = load_m3("cpu")
    vocab, _ = vocab_of(model)
    bns = [m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    src = _get(bns)
    print("bn eps", bns[0].eps, "momentum", bns[0].momentum, "track", bns[0].track_running_stats)
    for t in map(int, a.tasks.split(",")):
        spk = speaker_list(utts)[t]
        l1 = utts.loc[utts["speaker_id"] == spk, "l1_iso"].iloc[0]
        ids = sorted(utts.loc[utts["speaker_id"] == spk, "utt_id"])
        audio = dict(data.iter_audio(a.parquet_dir, set(ids)))
        feats = {u: features(model, audio[u]) for u in ids}
        refs = [ref[u] for u in ids]

        def decode(refs=refs, feats=feats, ids=ids):
            return wer(refs, [greedy(_forward(model, *feats[u])[1], vocab) for u in ids])

        _install(bns, src)
        out = {"speaker": spk, "l1": l1, "n_utts": len(ids), "source": decode()}
        tal = _collect(model, bns, feats)
        out["mean_shift_in_src_sd"] = [round(float(np.mean(np.abs(m - sm) / np.sqrt(sv + 1e-5))), 3)
                                       for (m, _), (sm, sv) in zip(tal, src)]
        out["var_ratio_median"] = [round(float(np.median(v / (sv + 1e-8))), 3) for (_, v), (_, sv) in zip(tal, src)]
        for k in (1, 4, 17):
            _install(bns, tal[:k] + src[k:])
            out[f"talker_first{k}"] = decode()
        # per-utterance statistics: BatchNorm in training mode on a batch of one utterance
        _install(bns, src)
        for bn in bns:
            bn.train()
        out["per_utterance"] = decode()
        for bn in bns:
            bn.eval()
        _install(bns, src)
        print(json.dumps(out))


if __name__ == "__main__":
    main()
