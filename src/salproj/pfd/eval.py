"""Zero-shot evaluation of PFD and control checkpoints across ALL 19 LAHAJA L1s + FLEURS Hindi test.

Evaluates BOTH CTC greedy and RNN-T greedy (same encoder!) against locked Base M3 decodes:
  - Overall corpus WER (6,152 utterances, 100,127 words) with speaker-cluster bootstrap 95% CI
  - Macro-average L1 WER (18 non-native L1s)
  - Worst-L1 WER, top-5 worst-L1 mean WER, best-to-worst L1 gap, native Hindi WER
  - Per-L1 WER table for all 19 L1s
  - Held-out native FLEURS Hindi test WER (418 utterances)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from salproj import data
from salproj.decode import MODELS, _counts, _texts, load_nemo, nemo_encode


def load_student(ckpt_path: Path | None):
    model = load_nemo(MODELS["lahaja-m3"], "cuda")
    if ckpt_path is not None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = model.state_dict()
        for k, v in ck["state_dict"].items():
            sd[k] = v.to(sd[k].dtype)
        model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def eval_fleurs_test(model, fleurs_dir: Path) -> dict[str, float]:
    tsv = fleurs_dir / "test.tsv"
    audio_dir = fleurs_dir / "audio" / "test"
    ctc_e, rnnt_e, tot_n = 0, 0, 0
    n_utts = 0
    with open(tsv, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            wav, _ = sf.read(audio_dir / r[1], dtype="float32")
            rt = data.normalize_min(r[3])
            enc, elen = nemo_encode(model, [(r[1], wav)], "cuda")
            with torch.inference_mode():
                lp = model.ctc_decoder(encoder_output=enc)
                hc = _texts(model.ctc_decoding.ctc_decoder_predictions_tensor(
                    lp, decoder_lengths=elen, return_hypotheses=False))[0].strip()
                hr = _texts(model.decoding.rnnt_decoder_predictions_tensor(
                    encoder_output=enc, encoded_lengths=elen, return_hypotheses=False))[0].strip()
            cc = _counts(rt, data.normalize_min(hc))
            cr = _counts(rt, data.normalize_min(hr))
            ctc_e += cc["w_sub"] + cc["w_del"] + cc["w_ins"]
            rnnt_e += cr["w_sub"] + cr["w_del"] + cr["w_ins"]
            tot_n += cc["w_n"]
            n_utts += 1
    return {
        "n_utts": n_utts, "words": tot_n,
        "ctc_wer": round(100.0 * ctc_e / tot_n, 2),
        "rnnt_wer": round(100.0 * rnnt_e / tot_n, 2),
    }


def spk_bootstrap_delta(df_new: pd.DataFrame, df_base: pd.DataFrame, n_boot: int = 10000, seed: int = 2026):
    g_n = df_new.groupby("speaker_id")[["n", "err"]].sum()
    g_b = df_base.groupby("speaker_id")[["n", "err"]].sum().loc[g_n.index]
    ea, eb, ns = g_n["err"].values, g_b["err"].values, g_n["n"].values
    diff = 100.0 * (ea.sum() - eb.sum()) / ns.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ns), size=(n_boot, len(ns)))
    boot = 100.0 * (ea[idx].sum(1) - eb[idx].sum(1)) / ns[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(float(diff), 2), round(float(lo), 2), round(float(hi), 2), int(ea.sum() - eb.sum()), int((ea < eb).sum()), int((ea > eb).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", type=Path, default=None, help="omit to evaluate frozen base M3")
    ap.add_argument("--parquet-dir", type=Path, default=Path("data/lahaja/data"))
    ap.add_argument("--fleurs-dir", type=Path, default=Path("data/fleurs/hi_in"))
    ap.add_argument("--ctc-locked", type=Path, default=Path("results/decodes/lahaja-m3-ctc.jsonl.gz"))
    ap.add_argument("--rnnt-locked", type=Path, default=Path("results/decodes/lahaja-m3-rnnt.jsonl.gz"))
    ap.add_argument("--speakers", type=Path, default=Path("results/speakers.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/pfd"))
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    model = load_student(args.ckpt)
    fleurs_res = eval_fleurs_test(model, args.fleurs_dir)
    print(f"[{args.tag}] FLEURS test (418 utts): {fleurs_res}", flush=True)

    with gzip.open(args.ctc_locked, "rt", encoding="utf-8") as f:
        ctc_recs = [json.loads(l) for l in f]
    with gzip.open(args.rnnt_locked, "rt", encoding="utf-8") as f:
        rnnt_base = {json.loads(l)["utt_id"]: json.loads(l)["hyp"] for l in f}
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_name"]

    wavs = dict(data.iter_audio(str(args.parquet_dir), {r["utt_id"] for r in ctc_recs}))
    # Sort by length for minimal padding; decode with batch_size
    items = sorted(ctc_recs, key=lambda r: -len(wavs[r["utt_id"]]))
    hyps_ctc, hyps_rnnt = {}, {}
    for i in range(0, len(items), args.batch_size):
        batch = items[i : i + args.batch_size]
        enc, elen = nemo_encode(model, [(r["utt_id"], wavs[r["utt_id"]]) for r in batch], "cuda")
        with torch.inference_mode():
            lp = model.ctc_decoder(encoder_output=enc)
            cs = _texts(model.ctc_decoding.ctc_decoder_predictions_tensor(
                lp, decoder_lengths=elen, return_hypotheses=False))
            rs = _texts(model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=enc, encoded_lengths=elen, return_hypotheses=False))
        for r, hc, hr in zip(batch, cs, rs):
            hyps_ctc[r["utt_id"]] = hc.strip()
            hyps_rnnt[r["utt_id"]] = hr.strip()

    rows_new, rows_base = [], []
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hyp_path = out_dir / f"{args.tag}_lahaja_hyps.jsonl.gz"
    with gzip.open(hyp_path, "wt", encoding="utf-8") as fo:
        for r in ctc_recs:
            uid = r["utt_id"]
            sid = str(r["speaker_id"])
            l1 = spk[sid]
            rt = data.normalize_min(r["ref_text"])
            fo.write(json.dumps({"utt_id": uid, "l1": l1, "ctc": hyps_ctc[uid], "rnnt": hyps_rnnt[uid]}, ensure_ascii=False) + "\n")
            for head, h_new, h_old in (("ctc", hyps_ctc[uid], r["hyp"]), ("rnnt", hyps_rnnt[uid], rnnt_base[uid])):
                cn = _counts(rt, data.normalize_min(h_new))
                co = _counts(rt, data.normalize_min(h_old))
                rows_new.append({"utt_id": uid, "speaker_id": sid, "l1": l1, "scenario": r["scenario"],
                                 "head": head, "n": cn["w_n"], "err": cn["w_sub"] + cn["w_del"] + cn["w_ins"],
                                 "empty": int(h_new == "")})
                rows_base.append({"utt_id": uid, "speaker_id": sid, "l1": l1, "scenario": r["scenario"],
                                  "head": head, "n": co["w_n"], "err": co["w_sub"] + co["w_del"] + co["w_ins"],
                                  "empty": int(h_old == "")})

    dfn = pd.DataFrame(rows_new)
    dfb = pd.DataFrame(rows_base)

    l1_rows = []
    summ_rows = []
    for head in ("ctc", "rnnt"):
        dn = dfn[dfn["head"] == head]
        db = dfb[dfb["head"] == head]
        # Per-L1 table
        l1_wers_n, l1_wers_b = {}, {}
        for l1, part_n in dn.groupby("l1"):
            part_b = db[db["l1"] == l1]
            wn = round(100.0 * part_n["err"].sum() / part_n["n"].sum(), 2)
            wb = round(100.0 * part_b["err"].sum() / part_b["n"].sum(), 2)
            l1_wers_n[l1] = wn
            l1_wers_b[l1] = wb
            d, lo, hi, dw, si, sw = spk_bootstrap_delta(part_n, part_b)
            l1_rows.append({
                "tag": args.tag, "head": head, "l1": l1,
                "words": int(part_n["n"].sum()), "base_wer": wb, "wer": wn,
                "delta_pp": d, "ci_lo": lo, "ci_hi": hi, "delta_words": dw,
                "spk_imp": si, "spk_wrs": sw, "empty_hyps": int(part_n["empty"].sum()),
            })
        # Aggregate subsets
        worst5 = {"Assamese", "Kashmiri", "Bodo", "Nepali", "Dogri"}
        subsets = [
            ("all_19", dn, db),
            ("non_native_18", dn[dn["l1"] != "Hindi"], db[db["l1"] != "Hindi"]),
            ("native_hindi", dn[dn["l1"] == "Hindi"], db[db["l1"] == "Hindi"]),
            ("worst5_l1s", dn[dn["l1"].isin(worst5)], db[db["l1"].isin(worst5)]),
            ("extempore", dn[dn["scenario"] == "Extempore"], db[db["scenario"] == "Extempore"]),
            ("read", dn[dn["scenario"] == "Read"], db[db["scenario"] == "Read"]),
        ]
        nn_wers = [v for k, v in l1_wers_n.items() if k != "Hindi"]
        nn_wers_b = [v for k, v in l1_wers_b.items() if k != "Hindi"]
        for sname, pn, pb in subsets:
            wn = round(100.0 * pn["err"].sum() / pn["n"].sum(), 2)
            wb = round(100.0 * pb["err"].sum() / pb["n"].sum(), 2)
            d, lo, hi, dw, si, sw = spk_bootstrap_delta(pn, pb)
            summ_rows.append({
                "tag": args.tag, "head": head, "subset": sname,
                "base_wer": wb, "wer": wn, "delta_pp": d, "ci_lo": lo, "ci_hi": hi,
                "delta_words": dw, "spk_imp": si, "spk_wrs": sw,
                "empty_hyps": int(pn["empty"].sum()),
                "macro_nn_wer": round(float(np.mean(nn_wers)), 2),
                "macro_nn_delta": round(float(np.mean(nn_wers) - np.mean(nn_wers_b)), 2),
                "worst_l1_wer": round(float(max(nn_wers)), 2),
                "best_to_worst_gap": round(float(max(nn_wers) - min(nn_wers)), 2),
                "fleurs_test_wer": fleurs_res[f"{head}_wer"],
            })

    p_l1 = out_dir / f"{args.tag}_lahaja_by_l1.csv"
    p_sum = out_dir / f"{args.tag}_lahaja_summary.csv"
    pd.DataFrame(l1_rows).to_csv(p_l1, index=False)
    pd.DataFrame(summ_rows).to_csv(p_sum, index=False)
    data.write_meta(p_sum, script="python -m salproj.pfd.eval", tag=args.tag,
                    ckpt=str(args.ckpt) if args.ckpt else None, fleurs_test=fleurs_res,
                    seconds=round(time.time() - t0, 1))
    print(pd.DataFrame(summ_rows).to_string(index=False))


if __name__ == "__main__":
    main()
