"""Evaluation of the L1-exposure fine-tuning (protocol: docs/tta_ft.md).

WER of M3 (baseline, RNN-T greedy), the exposure model and the control model by speaker group, on all 132
LAHAJA speakers and on half B, and on the native Hindi sets. CIs: speaker bootstrap of WER differences
(2000 draws, seed 0) and sign-flip tests; the exposure effect is also compared with the other non-native
speakers (difference of differences, speakers resampled within each group).

  python -m salproj.tta.ft_eval
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data
from salproj.tta.o5_split import WORST1, WORST5
from salproj.tta.rerank import bootstrap, word_errors

EXPOSED = ("asm", "ben", "ory", "npi", "brx", "tam")
RUNS = ("exposure", "control")


def read(p: Path) -> list[dict]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def lahaja_errors() -> pd.DataFrame:
    """One row per utterance: speaker, L1, half, words, errors of baseline and of each run."""
    dec = {r["utt_id"]: r for r in read(Path("results/decodes/lahaja-m3-rnnt.jsonl.gz"))}
    spk = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str}).set_index("speaker_id").l1_iso
    half = pd.read_csv("results/tta/o5_split.csv", dtype={"speaker_id": str}).set_index("speaker_id").half
    rows = {u: {"utt_id": u, "speaker": r["speaker_id"], "l1": spk[r["speaker_id"]], "half": half[r["speaker_id"]],
                "words": len(data.normalize_min(r["ref_text"]).split()),
                "base": word_errors(r["ref_text"], r["hyp"])} for u, r in dec.items()}
    for run in RUNS:
        for r in read(Path("outputs/tta/ft") / run / "lahaja.jsonl.gz"):
            rows[r["utt_id"]][run] = word_errors(dec[r["utt_id"]]["ref_text"], r["rnnt"])
    df = pd.DataFrame(rows.values())
    if df[list(RUNS)].isna().any().any():
        raise RuntimeError("missing decodes")
    return df


def groups(df: pd.DataFrame) -> dict[str, pd.Series]:
    nat = df.l1 == "hin"
    return {"all": df.l1 != "", "native": nat, "non_native": ~nat, "exposed6": df.l1.isin(EXPOSED),
            "other_non_native": ~nat & ~df.l1.isin(EXPOSED), "worst1": df.l1 == WORST1,
            "worst5": df.l1.isin(WORST5)}


def did(a: pd.DataFrame, b: pd.DataFrame, x: str, y: str, draws: int = 2000, seed: int = 0):
    """(x - y WER difference in a) minus (the same in b), speakers resampled within a and b."""
    rng = np.random.default_rng(seed)
    out = []
    for g in (a, b):
        s = g.groupby("speaker")[[x, y, "words"]].sum()
        idx = rng.integers(0, len(s), size=(draws, len(s)))
        X, Y, N = s[x].to_numpy(), s[y].to_numpy(), s.words.to_numpy()
        out.append(100 * (X[idx].sum(1) - Y[idx].sum(1)) / N[idx].sum(1))
    d = out[0] - out[1]
    sa = a.groupby("speaker")[[x, y, "words"]].sum()
    sb = b.groupby("speaker")[[x, y, "words"]].sum()
    point = (100 * (sa[x].sum() - sa[y].sum()) / sa.words.sum()) - (100 * (sb[x].sum() - sb[y].sum()) / sb.words.sum())
    lo, hi = np.percentile(d, [2.5, 97.5])
    return round(float(point), 2), round(float(lo), 2), round(float(hi), 2)


def native(ds: str) -> dict:
    """Native Hindi set: WER of the baseline (from the O5 greedy records) and of both runs."""
    base = {}
    for p in sorted((Path("outputs/tta/o5/o5v1") / ds).glob("greedy-*.jsonl.gz")):
        for r in read(p):
            base[r["utt_id"]] = (r["ref"], r["rnnt_m3"], r.get("speaker_id", r["utt_id"]))
    out = {"dataset": ds}
    errs = {}
    for run in RUNS:
        errs[run] = {r["utt_id"]: word_errors(r["ref"], r["rnnt"]) for r in read(Path("outputs/tta/ft") / run / f"{ds}.jsonl.gz")}
    utts = sorted(set(base) & set(errs["exposure"]) & set(errs["control"]))
    df = pd.DataFrame({"unit": [base[u][2] for u in utts],
                       "words": [len(data.normalize_min(base[u][0]).split()) for u in utts],
                       "base": [word_errors(base[u][0], base[u][1]) for u in utts],
                       **{run: [errs[run][u] for u in utts] for run in RUNS}})
    s = df.groupby("unit").sum()
    out["utts"], out["units"], out["words"] = len(utts), len(s), int(s.words.sum())
    for k in ("base", *RUNS):
        out[f"wer_{k}"] = round(100 * s[k].sum() / s.words.sum(), 2)
    for x, y in (("exposure", "base"), ("control", "base"), ("exposure", "control")):
        lo, hi, p = bootstrap(s[x].to_numpy(), s[y].to_numpy(), s.words.to_numpy())
        out[f"{x}_vs_{y}_ci"] = [round(lo, 2), round(hi, 2)]
        out[f"{x}_vs_{y}_p"] = round(p, 4)
    return out


def main() -> None:
    df = lahaja_errors()
    rows = []
    for scope, sel in (("all", df.half != ""), ("B", df.half == "B")):
        d = df[sel]
        for gname, m in groups(d).items():
            g = d[m]
            s = g.groupby("speaker")[["words", "base", *RUNS]].sum()
            n = s.words.sum()
            row = {"scope": scope, "group": gname, "speakers": len(s), "words": int(n)}
            for k in ("base", *RUNS):
                row[f"wer_{k}"] = round(100 * s[k].sum() / n, 2)
            for x, y in (("exposure", "base"), ("control", "base"), ("exposure", "control")):
                lo, hi, p = bootstrap(s[x].to_numpy(), s[y].to_numpy(), s.words.to_numpy())
                row[f"{x}_vs_{y}"] = round(100 * (s[x].sum() - s[y].sum()) / n, 2)
                row[f"{x}_vs_{y}_ci"] = f"[{lo:.2f}, {hi:.2f}]"
                row[f"{x}_vs_{y}_p"] = round(p, 4)
            rows.append(row)
        gm = groups(d)
        point, lo, hi = did(d[gm["exposed6"]], d[gm["other_non_native"]], "exposure", "control")
        rows.append({"scope": scope, "group": "did_exposed6_minus_other_non_native", "exposure_vs_control": point,
                     "exposure_vs_control_ci": f"[{lo:.2f}, {hi:.2f}]"})
    res = pd.DataFrame(rows)
    out = Path("results/tta")
    res.to_csv(out / "ft_lahaja.csv", index=False)
    data.write_meta(out / "ft_lahaja.csv", step="ft_eval", runs=RUNS, exposed=EXPOSED, baseline="lahaja-m3-rnnt")
    nat = pd.DataFrame([native(ds) for ds in ("indicvoices", "fleurs")])
    nat.to_csv(out / "ft_native.csv", index=False)
    data.write_meta(out / "ft_native.csv", step="ft_eval", runs=RUNS)
    for run in RUNS:
        p = Path("outputs/tta/ft") / run / "prep_stats.json"
        if p.exists():
            st = json.loads(p.read_text())
            (out / f"ft_{run}_data.json").write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
        p = Path("outputs/tta/ft") / run / "train_log.json"
        if p.exists():
            lg = json.loads(p.read_text())
            (out / f"ft_{run}_train.json").write_text(json.dumps({k: v for k, v in lg.items() if k != "log"} |
                                                                 {"last": lg["log"][-3:]}, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(res[["scope", "group", "speakers", "wer_base", "wer_exposure", "wer_control", "exposure_vs_control",
               "exposure_vs_control_ci", "exposure_vs_control_p"]].to_string(index=False))
    print(nat.to_string(index=False))


if __name__ == "__main__":
    main()
