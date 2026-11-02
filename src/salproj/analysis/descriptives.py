"""Exploratory descriptive tables (prereg §12; docs/pipeline.md notes for W4). No tests.

* O3 level shares per L1 from ``salproj.tagger``: prediction-free tagger
  (primary for every level-share claim), default ``PREDICTED_PAIRS`` run
  (sensitivity), and the prediction-free delta sweep; the WER-gap
  decomposition against the Hindi-L1 baseline.
* Target-phone confusions of the P1 rows under unit cost (co-optimal ``hyp``)
  and feature cost (``phone_pairs``), by L_s group.
* Assamese s -> x.
* Nukta check for the loan contrasts Z, F.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from salproj.analysis import CONFIRMATORY, NATIVE_L1
from salproj.analysis import meta as M
from salproj.analysis.build import PassData
from salproj.analysis.provenance import write_csv

TAG_COLS = ("tag_free", "tag_default", "tag_free_d0.25", "tag_free_d0.5", "tag_free_d1.0")


def o3_shares(pd_: PassData) -> pd.DataFrame:
    e = pd_.eligible
    rows = []
    for col in TAG_COLS:
        if col not in e:
            continue
        for l1, g in e.groupby("l1"):
            n = len(g)
            err = g[g[col].fillna("") != ""]
            for tag, k in err[col].value_counts().items():
                rows.append({"tagger": col, "l1": l1, "tag": tag, "n": int(k),
                             "per_token": k / n, "n_tokens": n})
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    base = t[t.l1 == NATIVE_L1].set_index(["tagger", "tag"]).per_token
    t["gap_vs_native"] = [r.per_token - base.get((r.tagger, r.tag), 0.0)
                          for r in t.itertuples()]
    return t


def confusions(pd_: PassData) -> pd.DataFrame:
    ph = pd_.phones
    rows = []
    for c in CONFIRMATORY + ("SIB_SH", "FLAP"):
        lm = M.l_map(c)
        d = ph[ph.p1.astype(bool) & (ph["role_" + c] == "T") & ph.l1.isin(lm)
               & (ph.y_no_single_vowel == 1)]
        d = d.assign(L=d.l1.map(lm))
        for cost, col in (("unit", "hyp"), ("feature", "hyp_pairs")):
            g = d.assign(h=d[col].fillna("").replace("", "<del or ambiguous>"))
            for (L, p, h), k in g.groupby(["L", "phone", "h"]).size().items():
                rows.append({"contrast": c, "cost": cost, "L": L, "ref": p, "hyp": h, "n": int(k)})
    return pd.DataFrame(rows)


def s_to_x(pd_: PassData) -> pd.DataFrame:
    ph = pd_.phones
    d = ph[ph.p1.astype(bool) & (ph.phone == "s") & (ph.l1 != NATIVE_L1)]
    d = d.assign(group=d.l1.where(d.l1 == "asm", "other"))
    return d.groupby("group").agg(n_s=("phone", "size"),
                                  n_changed=("y_no_single_vowel", lambda s: int((s == 1).sum())),
                                  n_to_x=("hyp", lambda s: int((s == "x").sum()))).reset_index()


def write_descriptives(run: Path, out: Path, prov: dict) -> None:
    pd_ = PassData(Path(run), "primary", M.speakers())
    out = Path(out) / "descriptives"
    write_csv(o3_shares(pd_), out / "o3_level_shares.csv", **prov)
    write_csv(confusions(pd_), out / "confusions_unit_vs_feature.csv", **prov)
    write_csv(s_to_x(pd_), out / "assamese_s_to_x.csv", **prov)
    u = pd_.utts
    write_csv(pd.DataFrame([{"nukta_ref": int(u.nukta_ref.sum()), "nukta_hyp": int(u.nukta_hyp.sum()),
                             "loan_contrasts_scored": bool(u.nukta_hyp.sum()
                                                           >= 0.5 * u.nukta_ref.sum())}]),
              out / "nukta_check.csv", **prov)
