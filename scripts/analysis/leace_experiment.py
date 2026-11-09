"""Early-layer phonological concept erasure (LEACE) on LAHAJA M3 (CTC and RNN-T).

Fits closed-form LEACE projectors (Belrose et al. 2023) strictly on external native Hindi speech
(FLEURS hi_in), with zero accented training data and zero weight updates:

  Part A (geometry): measures per-layer class-0 vs class-1 score distributions along the native
    LDA/LEACE axis for Assamese/Bodo (lacks), other non-natives (has), and native Hindi. Tests
    whether L2 merged stops produce falsely confident wrong-pole cues in early layers.
  Part B (causal decode): applies rank-1 (or rank-2) LEACE erasure inside frozen M3 Conformer
    layers on Assamese, Bodo (642 utts) and native Hindi (575 utts), both ungated and gated by
    pass-1 coronal CTC posterior mass, and scores both CTC and RNN-T greedy WER + confusion rate.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data
from salproj.decode import MODELS, _counts, _texts, load_nemo, nemo_encode
from salproj.merger import MERGERS
from salproj.merger_run import lacking
from salproj.merger_score import confusions


# ---------------------------------------------------------------------------
# Closed-form LEACE (Belrose et al. 2023)
# ---------------------------------------------------------------------------
def fit_leace_binary(X: np.ndarray, y: np.ndarray, reg: float = 1e-3) -> dict[str, np.ndarray]:
    """Closed-form class-balanced binary LEACE projector on (N, D) states with y in {0, 1}.

    Returns:
      mu:    (D,) balanced midpoint 0.5 * (mu0 + mu1)
      delta: (D,) class mean difference mu1 - mu0
      w:     (D,) whitened projection vector Sigma^{-1} delta / (delta^T Sigma^{-1} delta)
             so P(h - mu) = ((h - mu) @ w) * delta satisfies w^T (h_tilde - mu) = 0 at alpha=1.
      u:     (D,) unit vector delta / ||delta|| for orthogonal baseline comparison.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    X0, X1 = X[y == 0], X[y == 1]
    mu0, mu1 = X0.mean(0), X1.mean(0)
    mu = 0.5 * (mu0 + mu1)
    delta = mu1 - mu0
    # Balanced total covariance = 0.5*(Cov0 + Cov1) + 0.25 * outer(delta, delta)
    c0 = np.cov(X0, rowvar=False, ddof=0)
    c1 = np.cov(X1, rowvar=False, ddof=0)
    sigma = 0.5 * (c0 + c1) + 0.25 * np.outer(delta, delta)
    D = sigma.shape[0]
    sigma_reg = sigma + reg * (np.trace(sigma) / D) * np.eye(D)
    v = np.linalg.solve(sigma_reg, delta)
    denom = float(delta @ v)
    w = v / denom
    u = delta / max(float(np.linalg.norm(delta)), 1e-12)
    return {"mu": mu, "delta": delta, "w": w, "u": u}


def apply_leace(H: np.ndarray, proj: dict[str, np.ndarray], alpha: float = 1.0,
                orthogonal: bool = False) -> np.ndarray:
    """Erase the linear concept subspace from (..., D) hidden states."""
    centered = H - proj["mu"]
    if orthogonal:
        coeff = centered @ proj["u"]
        return H - alpha * coeff[..., None] * proj["u"]
    coeff = centered @ proj["w"]
    return H - alpha * coeff[..., None] * proj["delta"]


def load_interp(dir_: str) -> tuple[np.ndarray, pd.DataFrame]:
    vecs, rows = [], []
    for p in sorted(glob.glob(f"{dir_}/shard-*-of-*.npz")):
        if "limit" in p:
            continue
        with np.load(p) as z:
            vecs.append(z["vecs"])
        rows.append(pd.read_json(p.replace(".npz", ".rows.jsonl"), lines=True, dtype={"speaker_id": str}))
    return np.concatenate(vecs), pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Part A: Geometry & bias analysis
# ---------------------------------------------------------------------------
def run_geometry(fv: np.ndarray, fr: pd.DataFrame, lv: np.ndarray, lr: pd.DataFrame,
                 spk: pd.Series, lack: dict[str, list[str]], out_dir: Path) -> dict[tuple[str, int], dict]:
    lr = lr.copy()
    lr["l1"] = lr["speaker_id"].map(spk)

    def grp(r) -> str:
        if r.l1 == "Hindi":
            return "native"
        if r.merger == "placebo_km":
            return "non-native"
        return "lacks" if r.merger in lack.get(r.l1, []) else "has"

    lr["group"] = [grp(r) for r in lr.itertuples()]
    n_layers = fv.shape[1]
    projectors: dict[tuple[str, int], dict] = {}
    geo_rows = []

    for m in ("dent_retro", "sib", "placebo_km"):
        fi = np.flatnonzero(fr["merger"].values == m)
        li = np.flatnonzero(lr["merger"].values == m)
        fy = fr["label"].values[fi]
        sub = lr.iloc[li]
        for layer in range(n_layers):
            Xf = fv[fi, layer].astype(np.float64)
            proj = fit_leace_binary(Xf, fy)
            projectors[(m, layer)] = proj
            # Verify exact erasure on FLEURS
            Xf_erased = apply_leace(Xf, proj, alpha=1.0)
            # Signed score s = (h - mu) @ w: native class 0 sits at -0.5, class 1 at +0.5
            sf = (Xf - proj["mu"]) @ proj["w"]
            sf_e = (Xf_erased - proj["mu"]) @ proj["w"]
            Xl = lv[li, layer].astype(np.float64)
            sl = (Xl - proj["mu"]) @ proj["w"]
            for g, part in sub.groupby("group"):
                idx = np.flatnonzero(sub["group"].values == g)
                sg = sl[idx]
                yg = part["label"].values
                s0, s1 = sg[yg == 0], sg[yg == 1]
                # False-pole rate: class 0 with score > 0 (classified as class 1),
                # class 1 with score < 0 (classified as class 0)
                geo_rows.append({
                    "merger": m, "layer": layer, "group": g,
                    "n0": int(len(s0)), "n1": int(len(s1)),
                    "mean_s0": round(float(s0.mean()), 4), "sd_s0": round(float(s0.std()), 4),
                    "mean_s1": round(float(s1.mean()), 4), "sd_s1": round(float(s1.std()), 4),
                    "err0_to_1": round(float((s0 > 0).mean()), 4),
                    "err1_to_0": round(float((s1 < 0).mean()), 4),
                    "fleurs_sep": round(float(sf[fy == 1].mean() - sf[fy == 0].mean()), 4),
                    "fleurs_erased_sep": round(float(sf_e[fy == 1].mean() - sf_e[fy == 0].mean()), 6),
                })

    gdf = pd.DataFrame(geo_rows)
    p = out_dir / "leace_geometry.csv"
    gdf.to_csv(p, index=False)
    data.write_meta(p, script="python scripts/analysis/leace_experiment.py")
    print("Wrote", p)
    for m in ("dent_retro", "sib"):
        print(f"\n--- Geometry {m} (layers 0, 2, 4, 6, 8, 12, 17) ---")
        t = gdf[(gdf.merger == m) & (gdf.layer.isin([0, 2, 4, 6, 8, 12, 17]))]
        print(t[["layer", "group", "mean_s0", "mean_s1", "err0_to_1", "err1_to_0"]].to_string(index=False))
    return projectors


# ---------------------------------------------------------------------------
# Part B: Causal decode on M3 (CTC + RNN-T)
# ---------------------------------------------------------------------------
def merger_token_mask(vocab: list[str], mergers: list[str]) -> np.ndarray:
    chars = {ch for m in mergers for cls in MERGERS[m] for ch in cls}
    return np.array([any(ch in chars for ch in tok) for tok in vocab] + [False], dtype=bool)


def run_decode(projectors: dict[tuple[str, int], dict], args, out_dir: Path) -> None:
    import torch

    with gzip.open(args.ctc_decodes, "rt", encoding="utf-8") as f:
        ctc_recs = [json.loads(l) for l in f]
    with gzip.open(args.rnnt_decodes, "rt", encoding="utf-8") as f:
        rnnt_map = {json.loads(l)["utt_id"]: json.loads(l)["hyp"] for l in f}
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_name"]

    target_l1s = set(args.l1s.split(","))
    recs = [r for r in ctc_recs if spk[str(r["speaker_id"])] in target_l1s]
    if args.limit:
        recs = recs[: args.limit]
    print(f"Decoding {len(recs)} utterances from L1s={sorted(target_l1s)}")

    wav = dict(data.iter_audio(args.parquet_dir, {r["utt_id"] for r in recs}))
    model = load_nemo(MODELS["lahaja-m3"], "cuda")
    sp = model.tokenizer
    vocab = [sp.ids_to_tokens([i])[0] for i in range(sp.vocab_size)]
    layers = model.encoder.layers

    # Pre-build torch projector tensors on CUDA
    tproj: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
    for k, pr in projectors.items():
        tproj[k] = {name: torch.tensor(val, dtype=torch.float32, device="cuda") for name, val in pr.items()}

    masks = {
        "dent_retro": torch.tensor(merger_token_mask(vocab, ["dent_retro"]), device="cuda"),
        "sib": torch.tensor(merger_token_mask(vocab, ["sib"]), device="cuda"),
        "placebo_km": torch.tensor(merger_token_mask(vocab, ["placebo_km"]), device="cuda"),
    }

    # Intervention specs: (name, merger_list, layer_indices_1based, alpha, gated, orthogonal)
    specs = [
        ("base_check", ["dent_retro"], [4], 0.0, False, False),
        # Single-layer ungated LEACE sweep (dent_retro)
        ("dr_L2_ung_a1", ["dent_retro"], [2], 1.0, False, False),
        ("dr_L4_ung_a1", ["dent_retro"], [4], 1.0, False, False),
        ("dr_L6_ung_a1", ["dent_retro"], [6], 1.0, False, False),
        ("dr_L8_ung_a1", ["dent_retro"], [8], 1.0, False, False),
        ("dr_L12_ung_a1", ["dent_retro"], [12], 1.0, False, False),
        # Gated by pass-1 CTC posterior mass of coronal tokens (leaves non-coronal frames untouched)
        ("dr_L4_gat_a05", ["dent_retro"], [4], 0.5, True, False),
        ("dr_L4_gat_a1", ["dent_retro"], [4], 1.0, True, False),
        ("dr_L6_gat_a1", ["dent_retro"], [6], 1.0, True, False),
        ("dr_L8_gat_a1", ["dent_retro"], [8], 1.0, True, False),
        # Orthogonal projection comparison vs LEACE
        ("dr_L4_gat_orth_a1", ["dent_retro"], [4], 1.0, True, True),
        # Multi-layer band (prevents adjacent-frame conv re-injection)
        ("dr_L3-5_gat_a1", ["dent_retro"], [3, 4, 5], 1.0, True, False),
        ("dr_L4-6_gat_a1", ["dent_retro"], [4, 5, 6], 1.0, True, False),
        ("dr_L4-6_ung_a1", ["dent_retro"], [4, 5, 6], 1.0, False, False),
        # Joint dent_retro + sib
        ("dr+sib_L4_gat_a1", ["dent_retro", "sib"], [4], 1.0, True, False),
        ("dr+sib_L4-6_gat_a1", ["dent_retro", "sib"], [4, 5, 6], 1.0, True, False),
        # Placebo control (k/m)
        ("plac_L4_gat_a1", ["placebo_km"], [4], 1.0, True, False),
        ("plac_L4_ung_a1", ["placebo_km"], [4], 1.0, False, False),
    ]

    active = {"mergers": [], "layers": set(), "alpha": 0.0, "gated": False,
              "orthogonal": False, "gates": {}}

    def make_hook(layer_1based: int):
        def hook(mod, inp, out):
            if layer_1based not in active["layers"] or active["alpha"] == 0.0:
                return out
            h = out.float()
            for m in active["mergers"]:
                pr = tproj[(m, layer_1based)]
                centered = h - pr["mu"]
                if active["orthogonal"]:
                    upd = (centered @ pr["u"]).unsqueeze(-1) * pr["u"]
                else:
                    upd = (centered @ pr["w"]).unsqueeze(-1) * pr["delta"]
                if active["gated"]:
                    g = active["gates"][m][:, : h.shape[1], :]  # (1, T, 1)
                    h = h - active["alpha"] * g * upd
                else:
                    h = h - active["alpha"] * upd
            return h.to(out.dtype)
        return hook

    hooks = [lay.register_forward_hook(make_hook(i + 1)) for i, lay in enumerate(layers)]

    # Pre-compute pass-1 acoustic gates and verify base_check
    t0 = time.time()
    # Accumulate per-utterance results per condition
    utt_rows = []
    ctc_mism, rnnt_mism = 0, 0
    sample_diffs = []

    for idx_u, r in enumerate(recs):
        uid = r["utt_id"]
        l1 = spk[str(r["speaker_id"])]
        rt = data.normalize_min(r["ref_text"])
        w = wav[uid]

        # Pass 1: clean encode to get frame gates + verify zero-hook equivalence
        active["layers"] = set()
        active["alpha"] = 0.0
        enc0, elen = nemo_encode(model, [(uid, w)], "cuda")
        with torch.inference_mode():
            lp0 = model.ctc_decoder(encoder_output=enc0)
            p0 = lp0[0, : int(elen[0])].float().log_softmax(-1).exp()  # (T, V+1)
            # Soft frame gate: total probability mass on tokens containing a letter of merger m,
            # dilated by +-1 frame (kernel 3 max-pool) to cover CTC peak jitter
            gates = {}
            for m, msk in masks.items():
                mass = p0[:, msk].sum(-1)  # (T,)
                mass_dil = torch.nn.functional.max_pool1d(mass[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
                # Pad back to enc0 length if needed
                T_full = lp0.shape[1]
                g_full = torch.zeros(T_full, device="cuda", dtype=torch.float32)
                g_full[: len(mass_dil)] = mass_dil.clamp(0.0, 1.0)
                gates[m] = g_full[None, :, None]
        active["gates"] = gates

        # Record locked greedy baselines first
        for head, hyp_raw in (("ctc", r["hyp"]), ("rnnt", rnnt_map[uid])):
            ht = data.normalize_min(hyp_raw)
            cnt = _counts(rt, ht)
            n_dr, k_dr = confusions(rt, ht, MERGERS["dent_retro"])
            utt_rows.append({
                "utt_id": uid, "speaker_id": str(r["speaker_id"]), "l1": l1,
                "head": head, "cond": "locked_greedy",
                "n": cnt["w_n"], "err": cnt["w_sub"] + cnt["w_del"] + cnt["w_ins"],
                "dr_n": n_dr, "dr_k": k_dr,
            })

        # Run each intervention spec
        for name, ms, ls, alpha, gated, orth in specs:
            active["mergers"] = ms
            active["layers"] = set(ls)
            active["alpha"] = alpha
            active["gated"] = gated
            active["orthogonal"] = orth
            enc, elen2 = nemo_encode(model, [(uid, w)], "cuda")
            with torch.inference_mode():
                lp = model.ctc_decoder(encoder_output=enc)
                h_ctc = _texts(model.ctc_decoding.ctc_decoder_predictions_tensor(
                    lp, decoder_lengths=elen2, return_hypotheses=False))[0].strip()
                h_rnnt = _texts(model.decoding.rnnt_decoder_predictions_tensor(
                    encoder_output=enc, encoded_lengths=elen2, return_hypotheses=False))[0].strip()
            if name == "base_check":
                if h_ctc != r["hyp"]:
                    ctc_mism += 1
                if h_rnnt != rnnt_map[uid]:
                    rnnt_mism += 1
            for head, hyp_raw in (("ctc", h_ctc), ("rnnt", h_rnnt)):
                ht = data.normalize_min(hyp_raw)
                cnt = _counts(rt, ht)
                n_dr, k_dr = confusions(rt, ht, MERGERS["dent_retro"])
                utt_rows.append({
                    "utt_id": uid, "speaker_id": str(r["speaker_id"]), "l1": l1,
                    "head": head, "cond": name,
                    "n": cnt["w_n"], "err": cnt["w_sub"] + cnt["w_del"] + cnt["w_ins"],
                    "dr_n": n_dr, "dr_k": k_dr,
                })
                if name in ("dr_L4_gat_a1", "dr_L4-6_gat_a1") and head == "ctc" and l1 in ("Assamese", "Bodo") and hyp_raw != r["hyp"] and len(sample_diffs) < 40:
                    sample_diffs.append({"cond": name, "l1": l1, "utt_id": uid,
                                         "ref": r["ref_text"], "base": r["hyp"], "new": hyp_raw})

        if (idx_u + 1) % 200 == 0:
            print(f"  processed {idx_u + 1}/{len(recs)} ({time.time() - t0:.1f}s)", flush=True)

    for h in hooks:
        h.remove()

    df = pd.DataFrame(utt_rows)
    df["group"] = np.where(df["l1"] == "Hindi", "native", "lacks_dent_retro")
    df.to_csv(out_dir / "leace_utterances.csv.gz", index=False)

    # Aggregate summary with speaker-level bootstrap CI vs locked_greedy
    rng = np.random.default_rng(2026)
    summ = []
    for (head, grp), part in df.groupby(["head", "group"]):
        base = part[part["cond"] == "locked_greedy"].groupby("speaker_id")[["n", "err", "dr_n", "dr_k"]].sum()
        base_wer = 100.0 * base["err"].sum() / base["n"].sum()
        for cond, cp in part.groupby("cond"):
            cur = cp.groupby("speaker_id")[["n", "err", "dr_n", "dr_k"]].sum().loc[base.index]
            wer = 100.0 * cur["err"].sum() / cur["n"].sum()
            diff = wer - base_wer
            ea, eb, ns = cur["err"].values, base["err"].values, base["n"].values
            idx = rng.integers(0, len(ns), size=(5000, len(ns)))
            boot = 100.0 * (ea[idx].sum(1) - eb[idx].sum(1)) / ns[idx].sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            summ.append({
                "head": head, "group": grp, "cond": cond,
                "words": int(cur["n"].sum()), "wer": round(wer, 2),
                "delta_pp": round(diff, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2),
                "delta_words": int(ea.sum() - eb.sum()),
                "spk_imp": int((ea < eb).sum()), "spk_wrs": int((ea > eb).sum()),
                "dr_conf_k": int(cur["dr_k"].sum()),
                "dr_conf_pct": round(100.0 * cur["dr_k"].sum() / max(int(cur["dr_n"].sum()), 1), 3),
            })
    sdf = pd.DataFrame(summ).sort_values(["head", "group", "wer"])
    p = out_dir / "leace_wer.csv"
    sdf.to_csv(p, index=False)
    data.write_meta(p, script="python scripts/analysis/leace_experiment.py",
                    n_utts=len(recs), ctc_base_mismatches=ctc_mism, rnnt_base_mismatches=rnnt_mism,
                    seconds=round(time.time() - t0, 1))
    (out_dir / "leace_sample_diffs.json").write_text(
        json.dumps(sample_diffs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nbase_check mismatches: ctc={ctc_mism}, rnnt={rnnt_mism}")
    for head in ("ctc", "rnnt"):
        print(f"\n=== {head.upper()} SUMMARY ===")
        print(sdf[sdf["head"] == head].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interp-dir", default="outputs/interp/lahaja-m3")
    ap.add_argument("--parquet-dir", default="data/lahaja/data")
    ap.add_argument("--ctc-decodes", default="results/decodes/lahaja-m3-ctc.jsonl.gz")
    ap.add_argument("--rnnt-decodes", default="results/decodes/lahaja-m3-rnnt.jsonl.gz")
    ap.add_argument("--speakers", default="results/speakers.csv")
    ap.add_argument("--predictions", default="prereg/predictions.csv")
    ap.add_argument("--l1s", default="Assamese,Bodo,Hindi")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default="results/leace")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fv, fr = load_interp(f"{args.interp_dir}/fleurs")
    lv, lr = load_interp(f"{args.interp_dir}/lahaja")
    spk = pd.read_csv(args.speakers, dtype={"speaker_id": str}).set_index("speaker_id")["l1_name"]
    lack = lacking(args.predictions)

    projectors = run_geometry(fv, fr, lv, lr, spk, lack, out_dir)
    run_decode(projectors, args, out_dir)


if __name__ == "__main__":
    main()
