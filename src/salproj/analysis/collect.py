"""Decisions and result tables from the R fits (prereg §2, §5.2, §5.6, §6.1, §7).

Reads ``<run>/variants.csv`` and ``<run>/fits/*.json``; writes small CSV/JSON
tables to the results directory (default ``results/analysis``).

Decision rules (literal):

* P1 test p of a confirmatory contrast: the one-sided LRT p, or the one-sided
  p_perm when the final model is level 5 (no T slope by L1). A contrast whose
  model cannot be fitted (or, at level 5, whose permutation model cannot be
  fitted) gets p = 1 (not supported).
* Holm over the K = 3 confirmatory contrasts; supported iff beta3 > 0 and the
  Holm-adjusted p < 0.05. Contrary: beta3 < 0 and the 95 % CI below 0.
* Specific: S(c, c) > median over c' != c of S(c, c') (6 candidates).
* Gate: transfer-rule augmentation iff >= 2 of 3 supported, CORONAL_NE
  counting only if also specific.
* Robust: supported, p_perm < 0.05, beta3 > 0 for mms-1b-all (R8), and
  beta3 > 0 in every R1–R6, R14 and R9 variant (a variant that cannot be
  fitted is not > 0); CORONAL_NE also needs "specific".
* H1 (O1): beta_X > 0, one-sided LRT p < 0.05 and p_perm < 0.05.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from salproj.analysis import ALPHA, CANDIDATES, CONFIRMATORY
from salproj.analysis.provenance import write_csv, write_json

ROBUST_PREFIXES = ("R1_", "R2_", "R3_", "R4_", "R5_", "R6_", "R14_", "R9_")


def holm(p: dict[str, float]) -> dict[str, float]:
    keys = sorted(p, key=lambda k: p[k])
    m = len(keys)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def _f(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def load(run: Path, fits_subdir: str = "fits") -> tuple[pd.DataFrame, dict[str, dict]]:
    var = pd.read_csv(run / "variants.csv", keep_default_na=False)
    fits = {}
    for p in sorted((run / fits_subdir).glob("*.json")):
        fits[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return var, fits


def fit_row(v: dict, f: dict | None) -> dict:
    r = {"model": v["model"], "contrast": v["contrast"], "variant": v["variant"],
         "pass": v["pass"], "key": v["key"], "skip": v["skip"]}
    if not v["key"]:
        r["status"] = "skipped: " + v["skip"]
        return r
    if f is None:
        r["status"] = "missing fit"
        return r
    r["status"] = "ok" if f.get("fit_ok") else "no model fits"
    r["n_rows"] = f.get("n_rows")
    r["level"] = f.get("level")
    for k in ("beta", "se", "p_one", "p_lrt_two", "chisq"):
        r[k] = _f(f.get(k))
    ci = f.get("ci") or [None, None]
    r["ci_lo"], r["ci_hi"] = ci[0], ci[1]
    r["ci_method"] = f.get("ci_method")
    if r.get("beta") is not None:
        r["or"] = math.exp(r["beta"])
        r["or_lo"] = math.exp(ci[0]) if ci[0] is not None else None
        r["or_hi"] = math.exp(ci[1]) if ci[1] is not None else None
    perm = f.get("perm") or {}
    r["p_perm"] = _f(perm.get("p_perm"))
    r["perm_min_p"] = _f(perm.get("min_p"))
    r["perm_n"] = perm.get("n_assignments") or perm.get("n_perm")
    r["perm_level"] = perm.get("level")
    cp = f.get("cell_probs") or {}
    for k, val in cp.items():
        r["p_" + k] = val
    return r


def specificity_table(fits_by_contrast: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for c, f in fits_by_contrast.items():
        spec = ((f or {}).get("perm") or {}).get("specificity") or {}
        for c2 in CANDIDATES:
            rows.append({"target_set": c, "lack_assignment": c2, "S": _f(spec.get(c2))})
    return pd.DataFrame(rows)


def is_specific(spec: pd.DataFrame, c: str) -> bool | None:
    s = spec[spec.target_set == c].set_index("lack_assignment").S
    if c not in s or s[c] is None or pd.isna(s[c]):
        return None
    others = s.drop(c).dropna()
    if others.empty:
        return None
    return bool(s[c] > float(np.median(others)))


def collect(run: Path, out: Path, simulated: bool = False, extra_prov: dict | None = None,
            fits_subdir: str = "fits") -> dict:
    run, out = Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    var, fits = load(run, fits_subdir=fits_subdir)
    rows = [fit_row(v, fits.get(v["key"])) for v in var.to_dict("records") if v["model"] != "H2"]
    allfits = pd.DataFrame(rows)
    prov = {"simulated": simulated, "run_dir": str(run), "fits_subdir": fits_subdir, **(extra_prov or {})}
    write_csv(allfits, out / "all_fits.csv", **prov)

    def get(model, contrast, variant):
        m = allfits[(allfits.model == model) & (allfits.contrast == contrast)
                    & (allfits.variant == variant)]
        return m.iloc[0].to_dict() if len(m) else None

    # --- atlas: P1 primary for every contrast, s1 primary
    atlas = allfits[allfits.variant.eq("primary") & allfits.model.isin(["P1", "S1"])].copy()
    atlas["confirmatory"] = atlas.contrast.isin(CONFIRMATORY)
    write_csv(atlas, out / "h1_atlas.csv", **prov)

    # per-L1 slopes
    per = []
    for r in atlas.itertuples():
        f = fits.get(r.key) or {}
        for x in ((f.get("perm") or {}).get("per_l1") or []):
            per.append({"contrast": r.contrast, **x})
    write_csv(pd.DataFrame(per), out / "h1_atlas_per_l1.csv", **prov)

    # --- specificity (P1/S1 permutation models of the candidates)
    spec_fits = {c: fits.get((get("P1" if c != "SCHWA_FINAL" else "S1", c, "primary") or {})
                             .get("key", "")) for c in CANDIDATES}
    spec = specificity_table(spec_fits)
    write_csv(spec, out / "h1_specificity.csv", **prov)

    # --- confirmatory decisions
    conf = []
    p_used = {}
    for c in CONFIRMATORY:
        r = get("P1", c, "primary") or {"status": "missing"}
        ok = r.get("status") == "ok"
        lvl = r.get("level")
        if not ok:
            p, src = 1.0, "no model fits"
        elif lvl == 5:
            p, src = (r["p_perm"], "p_perm (level 5)") if r.get("p_perm") is not None else \
                (1.0, "level 5, permutation model failed")
        else:
            p, src = r["p_one"], "LRT"
        p_used[c] = p
        conf.append({"contrast": c, **{k: r.get(k) for k in (
            "n_rows", "level", "beta", "or", "or_lo", "or_hi", "ci_method", "p_one", "p_perm",
            "perm_min_p", "perm_n", "p_T0_L0", "p_T0_L1", "p_T1_L0", "p_T1_L1", "status")},
            "p_used": p, "p_source": src})
    ph = holm(p_used)
    robust_tab = []
    for d in conf:
        c = d["contrast"]
        d["p_holm"] = ph[c]
        b = d.get("beta")
        d["supported"] = bool(b is not None and b > 0 and ph[c] < ALPHA)
        lo_hi = (d.get("or_lo"), d.get("or_hi"))
        d["contrary"] = bool(b is not None and b < 0 and lo_hi[1] is not None and lo_hi[1] < 1)
        d["specific"] = is_specific(spec, c)
        d["counts_for_gate"] = d["supported"] and (c != "CORONAL_NE" or d["specific"] is True)
        # robustness components
        comp = {"supported": d["supported"],
                "p_perm_lt_0.05": d.get("p_perm") is not None and d["p_perm"] < ALPHA}
        mms = get("P1", c, "R8_mms")
        comp["mms_beta_gt_0"] = bool(mms and mms.get("beta") is not None and mms["beta"] > 0)
        sub = allfits[(allfits.contrast == c) & allfits.variant.str.startswith(ROBUST_PREFIXES)]
        for v in sub.itertuples():
            ok = v.status == "ok" and v.beta is not None and not pd.isna(v.beta) and v.beta > 0
            robust_tab.append({"contrast": c, "variant": v.variant, "model": v.model,
                               "beta": v.beta, "status": v.status, "beta_gt_0": bool(ok)})
            comp.setdefault("variants_beta_gt_0", True)
            comp["variants_beta_gt_0"] &= bool(ok)
        comp.setdefault("variants_beta_gt_0", False)
        if c == "CORONAL_NE":
            comp["specific"] = d["specific"] is True
        d["robust"] = all(bool(x) for x in comp.values())
        d["robust_components"] = json.dumps(comp)
        d["l1_confounded"] = c == "CORONAL_NE"
    conf_df = pd.DataFrame(conf)
    write_csv(conf_df, out / "h1_confirmatory.csv", **prov)
    write_csv(pd.DataFrame(robust_tab), out / "h1_robust_components.csv", **prov)
    n_gate = int(conf_df.counts_for_gate.sum())
    gate = {"K": len(CONFIRMATORY), "n_supported_counting": n_gate,
            "augment_transfer_rule": n_gate >= 2,
            "rule": "augment iff >= 2 of 3 supported; CORONAL_NE counts only if specific"}

    # --- O1 omnibus
    o1 = get("O1", "OMNIBUS", "primary") or {}
    h1 = {"beta_X": o1.get("beta"), "p_one": o1.get("p_one"), "p_perm": o1.get("p_perm"),
          "level": o1.get("level"), "status": o1.get("status")}
    h1["supported"] = bool(o1.get("status") == "ok" and (o1.get("beta") or 0) > 0
                           and (o1.get("p_one") or 1) < ALPHA and (o1.get("p_perm") or 1) < ALPHA)

    # --- robustness table, native, placebo, D1, W1, SCHWA_FINAL
    rob = allfits[allfits.contrast.isin(CONFIRMATORY) & ~allfits.variant.eq("primary")
                  & allfits.model.isin(["P1", "W1", "CLOGIT"])]
    write_csv(rob, out / "h1_robustness.csv", **prov)
    for name, mask in (
        ("h1_native_baseline", allfits.model.eq("NATIVE")),
        ("h1_placebo", allfits.variant.str.startswith("placebo_")),
        ("h1_direction_d1", allfits.model.eq("D1")),
        ("h1_word_level_w1", allfits.model.eq("W1")),
        ("h1_schwa_final", allfits.model.eq("S1")),
    ):
        write_csv(allfits[mask], out / f"{name}.csv", **prov)

    # --- H2
    h2 = fits.get("H2")
    h2_summary = None
    if h2:
        recs = [("primary", h2["primary"])] + list(h2.get("robustness", {}).items())
        h2_rows = []
        for name, s in recs:
            sd = s["slope_d"]
            h2_rows.append({"variant": name, "n_L1": s["n_L1"], "d_column": s["dcol"],
                            "slope_d": sd["beta"], "ci_lo": sd["ci"][0], "ci_hi": sd["ci"][1],
                            "df": sd["df"], **{f"lolo_rmse_{k}": v for k, v in
                                               s["lolo_rmse"].items()},
                            **{f"aicc_{k}": v for k, v in s["aicc"].items()},
                            "spearman_rho": s["spearman"]["rho"],
                            "spearman_p": s["spearman"]["p_two"], "supported": s["supported"]})
        h2_summary = pd.DataFrame(h2_rows)
        write_csv(h2_summary, out / "h2_summary.csv", **prov)
        write_csv(pd.DataFrame(h2["primary"]["lolo_pred"]).drop(columns="fallback",
                                                                 errors="ignore"),
                  out / "h2_lolo_predictions.csv", **prov)
        write_csv(pd.DataFrame(h2["l1_table"]), out / "h2_l1_table.csv", **prov)

    # --- counts
    for f in ("rows_summary.csv", "exclusions.csv"):
        if (run / f).exists():
            write_csv(pd.read_csv(run / f, keep_default_na=False), out / f, **prov)

    decision = {"h1_omnibus": h1, "confirmatory": conf_df[[
        "contrast", "beta", "or", "or_lo", "or_hi", "level", "p_used", "p_source", "p_holm",
        "supported", "specific", "counts_for_gate", "robust", "contrary"]].to_dict("records"),
        "gate": gate, "h2_supported": (h2 or {}).get("supported"),
        "h2_speaker_lmm": (h2 or {}).get("speaker_lmm"),
        "n_fits": len(fits), "n_missing_fits": int((allfits.status == "missing fit").sum())}
    write_json(out / "decisions.json", decision, **prov)
    return decision
