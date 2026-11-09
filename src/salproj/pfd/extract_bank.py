"""Extract frozen M3 layer-6 representations on native Hindi and fit the 10-axis LEACE bank.

Writes:
  outputs/pfd/leace_bank.pt         projectors for all 10 FEATURE_AXES at target layer(s)
  results/pfd/bank_separability.csv held-out 80/20 native linear AUC before and after LEACE
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio.functional as taf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from salproj import data
from salproj.decode import MODELS, load_nemo
from salproj.pfd.dataset import load_native_train, read_audio_16k
from salproj.pfd.features import FEATURE_AXES, fit_leace_binary, token_feature_label


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-dir", type=Path, default=Path("data/cv22_hi"))
    ap.add_argument("--fleurs-dir", type=Path, default=Path("data/fleurs_train"))
    ap.add_argument("--layer", type=int, default=6, help="1-based Conformer layer (default 6)")
    ap.add_argument("--max-per-class", type=int, default=4000)
    ap.add_argument("--max-utts", type=int, default=6000)
    ap.add_argument("--out-bank", type=Path, default=Path("outputs/pfd/leace_bank.pt"))
    ap.add_argument("--out-csv", type=Path, default=Path("results/pfd/bank_separability.csv"))
    args = ap.parse_args()

    utts = load_native_train(args.cv_dir, args.fleurs_dir)
    rng = np.random.default_rng(2026)
    order = rng.permutation(len(utts))
    utts = [utts[i] for i in order[: args.max_utts]]
    print(f"Loaded {len(utts)} native Hindi utterances for LEACE bank extraction")

    model = load_nemo(MODELS["lahaja-m3"], "cuda")
    sp = model.tokenizer
    pieces = [sp.ids_to_tokens([i])[0] for i in range(sp.vocab_size)]
    blank = len(pieces)

    # Pre-map token_id -> {axis: 0/1}
    tok_labels: dict[int, list[tuple[str, int]]] = {}
    for tid, piece in enumerate(pieces):
        hits = []
        for axis in FEATURE_AXES:
            lab = token_feature_label(piece, axis)
            if lab is not None:
                hits.append((axis, lab))
        if hits:
            tok_labels[tid] = hits

    captured: list[torch.Tensor] = []
    hook = model.encoder.layers[args.layer - 1].register_forward_hook(
        lambda m, i, o: captured.append(o.detach())
    )

    buckets: dict[str, dict[int, list[np.ndarray]]] = {
        axis: {0: [], 1: []} for axis in FEATURE_AXES
    }
    t0 = time.time()
    n_used, n_skip = 0, 0
    for idx, u in enumerate(utts):
        # Stop early once every axis has enough samples
        if all(len(buckets[a][0]) >= args.max_per_class and len(buckets[a][1]) >= args.max_per_class
               for a in FEATURE_AXES):
            break
        target = sp.text_to_ids(u.text)
        if not target:
            n_skip += 1
            continue
        try:
            w = read_audio_16k(u.audio_path)
        except Exception:
            n_skip += 1
            continue
        dur = len(w) / data.SAMPLE_RATE
        if dur < 0.5 or dur > 20.0:
            n_skip += 1
            continue
        captured.clear()
        sig = torch.from_numpy(w)[None].cuda()
        with torch.inference_mode():
            feats, flen = model.preprocessor(input_signal=sig, length=torch.tensor([len(w)], device="cuda"))
            enc, elen = model.encoder(audio_signal=feats, length=flen)
            lp = model.ctc_decoder(encoder_output=enc).float().log_softmax(-1)
        T = int(elen[0])
        if len(target) > T:
            n_skip += 1
            continue
        try:
            ali, _ = taf.forced_align(lp[:, :T], torch.tensor([target], dtype=torch.int32, device="cuda"), blank=blank)
        except RuntimeError:
            n_skip += 1
            continue
        ali_np = ali[0].cpu().numpy()
        starts = [t for t in range(T) if ali_np[t] != blank and (t == 0 or ali_np[t] != ali_np[t - 1] or ali_np[t - 1] == blank)]
        if len(starts) != len(target):
            n_skip += 1
            continue
        H = captured[0][0, :T].float().cpu().numpy()
        n_used += 1
        for tid, t in zip(target, starts):
            for axis, lab in tok_labels.get(tid, ()):
                if len(buckets[axis][lab]) < args.max_per_class:
                    buckets[axis][lab].append(H[t])
        if (idx + 1) % 500 == 0:
            mins = {a: min(len(buckets[a][0]), len(buckets[a][1])) for a in FEATURE_AXES}
            print(f"  {idx+1}/{len(utts)} ({time.time()-t0:.1f}s) min_per_class={mins}", flush=True)

    hook.remove()

    bank: dict[str, dict[str, np.ndarray]] = {}
    sep_rows = []
    for axis in FEATURE_AXES:
        X0 = np.stack(buckets[axis][0])
        X1 = np.stack(buckets[axis][1])
        X = np.concatenate([X0, X1], axis=0)
        y = np.concatenate([np.zeros(len(X0), dtype=np.int64), np.ones(len(X1), dtype=np.int64)])
        perm = rng.permutation(len(y))
        X, y = X[perm], y[perm]
        split = int(0.8 * len(y))
        X_tr, y_tr, X_te, y_te = X[:split], y[:split], X[split:], y[split:]

        # Fit LEACE on train split to verify held-out erasure, then refit on all samples for bank
        pr_tr = fit_leace_binary(X_tr, y_tr)
        clf_raw = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced"))
        clf_raw.fit(X_tr, y_tr)
        auc_before = float(roc_auc_score(y_te, clf_raw.decision_function(X_te)))

        X_tr_e = X_tr - ((X_tr - pr_tr["mu"]) @ pr_tr["w"])[:, None] * pr_tr["delta"]
        X_te_e = X_te - ((X_te - pr_tr["mu"]) @ pr_tr["w"])[:, None] * pr_tr["delta"]
        clf_er = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced"))
        clf_er.fit(X_tr_e, y_tr)
        auc_after = float(roc_auc_score(y_te, clf_er.decision_function(X_te_e)))

        bank[axis] = fit_leace_binary(X, y)
        sep_rows.append({
            "axis": axis, "layer": args.layer, "n0": len(X0), "n1": len(X1),
            "auc_before": round(auc_before, 4), "auc_after_leace": round(auc_after, 4),
        })

    args.out_bank.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"layer": args.layer, "bank": bank}, args.out_bank)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(sep_rows)
    df.to_csv(args.out_csv, index=False)
    data.write_meta(args.out_csv, script="python -m salproj.pfd.extract_bank",
                    layer=args.layer, n_used=n_used, n_skip=n_skip, seconds=round(time.time() - t0, 1))
    print(df.to_string(index=False))
    print(f"Saved LEACE bank ({len(bank)} axes) to {args.out_bank}")


if __name__ == "__main__":
    main()
