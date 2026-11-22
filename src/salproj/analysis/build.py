"""Model row tables, the R job list and the row-count summary (prereg §5–§7, §9).

Input: the pass tables of :mod:`salproj.analysis.extract` in ``<run>/passes``.
Output in ``<run>``:

``rows/<key>.parquet``  row table of one model (canonical copy)
``rows/<key>.csv``      the same rows for R
``jobs.jsonl``          one R job per distinct row table and model
``variants.csv``        (model, contrast, variant) -> job key (identical tables share a job)
``rows_summary.csv``    rows, dropped rows (ambiguous / None) and group sizes per table
``exclusions.csv``      §9 exclusion counts per pass (pooled and per L1)
``h2_l1.csv``, ``h2_speaker.csv``  H2 tables
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from salproj.analysis import (
    BODO,
    CANDIDATES,
    CONFIRMATORY,
    EXPLORATORY_P1,
    NATIVE_L1,
    O1_DROP_IF_LACK,
    PLACEBO,
    PRIMARY_SYSTEM,
    SEED,
    URDU,
)
from salproj.analysis import meta as M
from salproj.analysis.extract import PASSES, load_pass

LOAN_CONTRASTS = ("Z", "F")  # English-glossed tokens excluded; nukta condition (prereg §12)
D1_CONTRASTS = CONFIRMATORY + ("SIB_SH", "FLAP", "Z", "F", "NASAL_LEX", "SIB_S", "ASP",
                               "DENT_RETRO", "AFFRIC")
R5_TIE = ("lack", "have")


# ---------------------------------------------------------------------------
# joined token / phone frames
# ---------------------------------------------------------------------------
class PassData:
    """Tokens and phones of one pass joined with utterance and speaker metadata."""

    def __init__(self, run_dir: Path, name: str, spk: pd.DataFrame):
        t = load_pass(run_dir, name)
        self.name = name
        self.utts = t["utts"].merge(
            spk[["speaker_id", "l1_iso", "age_group", "gender", "belt"]],
            left_on="speaker", right_on="speaker_id", how="left", validate="m:1")
        if self.utts.l1_iso.isna().any():
            bad = sorted(self.utts[self.utts.l1_iso.isna()].speaker.unique())[:5]
            raise ValueError(f"speakers missing from speakers.csv: {bad}")
        self.utts = self.utts.drop(columns="speaker_id").rename(columns={"l1_iso": "l1"})
        tok = t["tokens"].merge(self.utts[["utt_id", "speaker", "scen", "rate", "l1", "age_group",
                                           "gender", "belt"]], on="utt_id", validate="m:1")
        self.tokens = tok
        self.eligible = tok[tok.excl == ""].copy()
        ph = t["phones"]
        if len(ph):
            ph = ph.merge(tok[["tok", "word", "utt_id", "p1", "s_ok", "err_string", "eng",
                               "speaker", "scen", "l1"]], on="tok", validate="m:1")
        self.phones = ph


def _token_filter(ph: pd.DataFrame, elig: str) -> pd.Series:
    if elig == "err_phone":
        return ph.p1.astype(bool)
    if elig == "err_string":
        return ph.s_ok.astype(bool) & (ph.err_string == 1)
    raise ValueError(elig)


# ---------------------------------------------------------------------------
# table specs
# ---------------------------------------------------------------------------
@dataclass
class Table:
    model: str  # P1 S1 O1 W1 D1 NATIVE CLOGIT
    contrast: str
    variant: str
    rows: pd.DataFrame
    counts: dict
    opts: dict = field(default_factory=dict)


def p1_rows(pd_: PassData, contrast: str, lmap: dict[str, float], *, view="no_single_vowel",
            y_col: str | None = None, elig="err_phone", add_native=False, only_native=False,
            scen: str | None = None, drop_l1=(), words_both=False) -> tuple[pd.DataFrame, dict]:
    """P1 rows (prereg §5.2) for one contrast and L map; ambiguous rows dropped and counted."""
    ph = pd_.phones
    cols = ["y", "T", "L", "pos", "mclass", "scen", "word", "token", "speaker", "L1"]
    if ph.empty:
        return pd.DataFrame(columns=cols), {"n_rows": 0, "n_dropped_ambiguous": 0}
    role = ph["role_" + contrast]
    m = _token_filter(ph, elig) & role.isin(["T", "C"])
    if contrast in LOAN_CONTRASTS:
        m &= ph.eng != 1
    if only_native:
        m &= ph.l1 == NATIVE_L1
        L = pd.Series(0.0, index=ph.index)
    else:
        lm = dict(lmap)
        if add_native:
            lm[NATIVE_L1] = 0.0
        for d in drop_l1:
            lm.pop(d, None)
        m &= ph.l1.isin(lm)
        L = ph.l1.map(lm)
    if scen:
        m &= ph.scen == scen
    d = ph[m]
    y = d[y_col or ("y_" + view)]
    n_amb = int(y.isna().sum())
    d = d[y.notna()]
    out = pd.DataFrame({
        "y": d[y_col or ("y_" + view)].astype(int), "T": (d["role_" + contrast] == "T").astype(int),
        "L": L[d.index].astype(float), "pos": d.pos, "mclass": d.mclass, "scen": d.scen,
        "word": d.word, "token": d.tok, "speaker": d.speaker, "L1": d.l1})
    if words_both:
        g = out.groupby("word").L.agg(lambda s: set(s.round(6)))
        both = g[g.map(lambda s: {0.0, 1.0} <= s)].index
        out = out[out.word.isin(both)]
    return out.reset_index(drop=True), {"n_dropped_ambiguous": n_amb}


def s1_rows(pd_: PassData, lmap: dict[str, float], view="no_single_vowel"):
    """SCHWA_FINAL token rows (prereg §5.2.1); y = None rows dropped and counted."""
    t = pd_.tokens
    m = (t.excl == "") & t.p1.astype(bool) & t.schwa_role.isin(["T", "C"]) & t.l1.isin(lmap)
    d = t[m]
    y = d["schwa_y_" + view]
    n_none = int(y.isna().sum())
    d = d[y.notna()]
    out = pd.DataFrame({"y": d["schwa_y_" + view].astype(int),
                        "T": (d.schwa_role == "T").astype(int), "L": d.l1.map(lmap).astype(float),
                        "nph": d.nph.astype(float), "logf": d.logf.astype(float), "scen": d.scen,
                        "word": d.word, "speaker": d.speaker, "L1": d.l1})
    return out.reset_index(drop=True), {"n_dropped_none": n_none}


def o1_rows(pd_: PassData, prof: pd.DataFrame):
    """O1 rows (prereg §5.3): every phone of the P1-eligible tokens, non-native speakers."""
    ph = pd_.phones
    ph = ph[ph.p1.astype(bool) & (ph.l1 != NATIVE_L1)]
    X = np.zeros(len(ph), dtype=int)
    drop = np.zeros(len(ph), dtype=bool)
    l1 = ph.l1.to_numpy()
    for c in CONFIRMATORY:
        is_t = (ph["role_" + c] == "T").to_numpy()
        st = np.array([prof.at[x, c] for x in l1])
        X |= (is_t & (st == "lack")).astype(int)
        drop |= is_t & (st == "tie")
    for c in O1_DROP_IF_LACK:
        is_t = (ph["role_" + c] == "T").to_numpy()
        st = np.array([prof.at[x, c] for x in l1])
        drop |= is_t & (st == "lack")
    n_drop_target = int(drop.sum())
    d = ph[~drop]
    X = X[~drop]
    y = d.y_no_single_vowel
    n_amb = int(y.isna().sum())
    keep = y.notna().to_numpy()
    d, X = d[keep], X[keep]
    out = pd.DataFrame({"y": d.y_no_single_vowel.astype(int), "X": X, "phone": d.phone,
                        "pos": d.pos, "scen": d.scen, "word": d.word, "token": d.tok,
                        "speaker": d.speaker, "L1": d.l1})
    # phone -> contrasts it is a target of (any position), for the profile permutation
    member = {}
    for c in CONFIRMATORY + O1_DROP_IF_LACK:
        for p in ph.loc[ph["role_" + c] == "T", "phone"].unique():
            member.setdefault(p, []).append(c)
    return out.reset_index(drop=True), {"n_dropped_ambiguous": n_amb,
                                        "n_dropped_tie_or_noncandidate_target": n_drop_target}, member


def speaker_acc(pd_: PassData, prof: pd.DataFrame) -> dict[str, float]:
    """acc (prereg §5.4): logit of the speaker's err_phone rate on eligible tokens with no
    target of any confirmatory contrast that the speaker's L1 lacks; (k + 0.5) / (n + 1)."""
    e = pd_.eligible
    e = e[e.l1 != NATIVE_L1]
    has = np.zeros(len(e), dtype=bool)
    for c in CONFIRMATORY:
        lack = e.l1.map(lambda x, c=c: prof.at[x, c] == "lack").to_numpy()
        has |= lack & (e["cw_" + c] == 1).to_numpy()
    g = e[~has].groupby("speaker").err_phone.agg(["sum", "count"])
    return {s: float(np.log((r["sum"] + 0.5) / (r["count"] - r["sum"] + 0.5)))
            for s, r in g.iterrows()}


def w1_rows(pd_: PassData, contrast: str, lmap: dict[str, float], acc: dict[str, float],
            scen: str | None = None):
    e = pd_.eligible
    e = e[e.l1.isin(lmap)]
    if scen:
        e = e[e.scen == scen]
    if e.logf.isna().any():
        raise ValueError("log f_w missing for some eligible reference words")
    out = pd.DataFrame({"e": e.err_phone.astype(int), "C": e["cw_" + contrast].astype(int),
                        "L": e.l1.map(lmap).astype(float), "nph": e.nph.astype(float),
                        "logf": e.logf.astype(float), "eng": e.eng.astype(int), "scen": e.scen,
                        "acc": e.speaker.map(acc).astype(float), "rate": e.rate.astype(float),
                        "age_group": e.age_group, "gender": e.gender, "belt": e.belt.astype(int),
                        "word": e.word, "speaker": e.speaker, "L1": e.l1})
    return out.reset_index(drop=True), {}


def build_d1(pd_: PassData, contrast: str, lmap: dict[str, float], subs: dict):
    ph = pd_.phones
    m = ph.p1.astype(bool) & (ph["role_" + contrast] == "T") & ph.l1.isin(lmap) & \
        (ph.y_no_single_vowel == 1)
    if contrast in LOAN_CONTRASTS:
        m &= ph.eng != 1
    d = ph[m]
    n_none = int(d.hyp.isna().sum())
    d = d[d.hyp.notna()]
    lacking = [x for x, v in lmap.items() if v == 1.0]

    def pred(l1, p):
        if lmap[l1] == 1.0:
            return subs.get((l1, contrast, p), frozenset())
        s = frozenset()
        for x in lacking:
            s |= subs.get((x, contrast, p), frozenset())
        return s

    z = [int(h in pred(l1, p)) for l1, p, h in zip(d.l1, d.phone, d.hyp, strict=True)]
    out = pd.DataFrame({"z": z, "L": d.l1.map(lmap).astype(float), "pos": d.pos,
                        "speaker": d.speaker, "L1": d.l1})
    return out.reset_index(drop=True), {"n_dropped_hyp_none": n_none}


# ---------------------------------------------------------------------------
# counts
# ---------------------------------------------------------------------------
def table_counts(model: str, rows: pd.DataFrame) -> dict:
    c = {"n_rows": len(rows)}
    if rows.empty:
        return c
    if "speaker" in rows:
        c["n_speakers"] = rows.speaker.nunique()
    if "L1" in rows:
        c["n_L1"] = rows.L1.nunique()
    if "L" in rows:
        c["n_L1_lack"] = rows.loc[rows.L == 1, "L1"].nunique() if "L1" in rows else None
        c["n_speakers_lack"] = rows.loc[rows.L == 1, "speaker"].nunique()
    if "T" in rows:
        c["n_T"] = int(rows["T"].sum())
        if "L" in rows:
            c["n_T_lack"] = int(((rows["T"] == 1) & (rows.L == 1)).sum())
    if "y" in rows:
        c["mean_y"] = round(float(rows.y.mean()), 4)
    if "X" in rows:
        c["n_X"] = int(rows.X.sum())
    if "e" in rows:
        c["mean_e"] = round(float(rows.e.mean()), 4)
    if "z" in rows:
        c["mean_z"] = round(float(rows.z.mean()), 4)
    return c


def exclusion_counts(pd_: PassData) -> pd.DataFrame:
    """§9 counts per pass: pooled and per L1."""
    t = pd_.tokens
    out = []
    for l1, g in [("ALL", t)] + list(t.groupby("l1")):
        u = pd_.utts if l1 == "ALL" else pd_.utts[pd_.utts.l1 == l1]
        e = g[g.excl == ""]
        d = {"pass": pd_.name, "l1": l1, "utts": len(u),
             "utts_excl_empty_hyp": int((u.excl == "empty_hyp").sum()),
             "utts_excl_long_hyp": int((u.excl == "long_hyp").sum()),
             "tokens": len(g), "eligible": len(e)}
        for r in ("utt_empty_hyp", "utt_long_hyp", "non_devanagari", "g2p_error", "g2p_flag",
                  "std_pair"):
            d["excl_" + r] = int((g.excl == r).sum())
        d["eligible_err_phone"] = int(e.err_phone.sum())
        d["eligible_S"] = int((e.op == "S").sum())
        d["eligible_hyp_malformed"] = int(e.hyp_malformed.astype(bool).sum())
        d["eligible_hyp_latin"] = int(e.hyp_latin.astype(bool).sum())
        d["p1_tokens"] = int(e.p1.astype(bool).sum())
        d["insertions"] = int(u.loc[u.excl == "", "n_ins"].sum())
        out.append(d)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# H2 tables (prereg §7)
# ---------------------------------------------------------------------------
def h2_tables(pd_: PassData, spk: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    e = pd_.eligible
    u = pd_.utts[pd_.utts.excl == ""]
    dist = M.distances().set_index("l1_code")
    regions = M.l1_regions(spk)

    def agg(g_e, g_u):
        n = len(g_e)
        k = int(g_e.err_phone.sum()) + int(g_u.n_ins.sum())
        return {"n_tokens": n, "n_err": int(g_e.err_phone.sum()), "n_ins": int(g_u.n_ins.sum()),
                "rate": k / n if n else np.nan, "read_share": float((g_e.scen == "Read").mean()),
                "mean_logf": float(g_e.logf.mean()), "eng_share": float(g_e.eng.mean()),
                "k": k}

    rows = []
    for l1, g in e.groupby("l1"):
        d = {"l1": l1, **agg(g, u[u.l1 == l1]), "n_speakers": g.speaker.nunique(),
             "family": dist.at[l1, "family"], "region": regions[l1],
             "native": int(l1 == NATIVE_L1)}
        for c in ("d_contrast_graded_candidates", "d_contrast_graded_tested",
                  "d_contrast_mechanical_tested", "d_jaccard_inventory", "d_feature_hindi_to_l1"):
            d[c] = float(dist.at[l1, c])
        rows.append(d)
    l1t = pd.DataFrame(rows)
    l1t["y"] = np.log(l1t.rate)
    srows = []
    for s, g in e.groupby("speaker"):
        srows.append({"speaker": s, "l1": g.l1.iloc[0], "age_group": g.age_group.iloc[0],
                      "gender": g.gender.iloc[0], **agg(g, u[u.speaker == s])})
    st = pd.DataFrame(srows)
    zero = bool((st.k == 0).any())
    st["y"] = np.log((st.k + 0.5) / (st.n_tokens + 1)) if zero else np.log(st.k / st.n_tokens)
    st["y_zero_adjusted"] = int(zero)
    st["d"] = st.l1.map(dict(zip(l1t.l1, l1t.d_contrast_graded_candidates, strict=True)))
    return l1t, st


# ---------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------
def _hash(df: pd.DataFrame) -> str:
    h = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    h.update(",".join(df.columns).encode())
    return h.hexdigest()[:16]


def _lack_count(lmap):
    return sum(v == 1.0 for v in lmap.values())


class Builder:
    def __init__(self, run_dir: Path, passes: tuple[str, ...], perm_seed: int = SEED):
        self.run = Path(run_dir)
        self.spk = M.speakers()
        self.prof = M.l1_profiles(CANDIDATES)
        self.subs = M.substitutions()
        self.passes = {p: PassData(self.run, p, self.spk) for p in passes}
        self.jobs: dict[str, dict] = {}
        self.variants: list[dict] = []
        self.summary: list[dict] = []
        self.seed = perm_seed
        (self.run / "rows").mkdir(parents=True, exist_ok=True)

    # -- job bookkeeping ------------------------------------------------------
    def add(self, model: str, contrast: str, variant: str, rows: pd.DataFrame, extra_counts: dict,
            pass_name: str, **opts) -> str | None:
        counts = {**table_counts(model, rows), **extra_counts}
        rec = {"model": model, "contrast": contrast, "variant": variant, "pass": pass_name}
        skip = ""
        if rows.empty:
            skip = "no rows"
        elif "L" in rows and model not in ("NATIVE",) and opts.get("L_kind") != "continuous" \
                and rows.L.nunique() < 2:
            skip = "L constant (no lacking or no having L1 in the rows)"
        if skip:
            self.variants.append({**rec, "key": "", "skip": skip})
            self.summary.append({**rec, "key": "", "skip": skip, **counts})
            return None
        key_hash = _hash(rows) + "_" + hashlib.sha256(
            json.dumps({k: opts[k] for k in sorted(opts) if k != "label"}, sort_keys=True,
                       default=str).encode()).hexdigest()[:6]
        key = f"{model}_{contrast}_{key_hash}"
        if key not in self.jobs:
            base = self.run / "rows" / key
            rows.to_parquet(str(base) + ".parquet", index=False)
            rows.to_csv(str(base) + ".csv", index=False)
            self.jobs[key] = {"key": key, "model": model, "contrast": contrast,
                              "variant": variant, "rows": f"rows/{key}.csv",
                              "out": f"fits/{key}.json", "seed": self.seed, **opts}
        self.variants.append({**rec, "key": key, "skip": ""})
        self.summary.append({**rec, "key": key, "skip": "", **counts})
        return key

    def spec_status(self, l1s) -> dict:
        """Statuses of the 6 candidates for the L1s of a model (specificity, prereg §5.6)."""
        return {c: {l1: self.prof.at[l1, c] for l1 in l1s if l1 in self.prof.index}
                for c in CANDIDATES}

    # -- H1 ---------------------------------------------------------------------
    def p1(self, contrast, variant, pass_name="primary", lmap=None, perm=False, profile=False,
           L_kind="binary", model="P1", **kw):
        pdx = self.passes[pass_name]
        lmap = M.l_map(contrast) if lmap is None else lmap
        rows, extra = p1_rows(pdx, contrast, lmap, **kw)
        # vowel contrasts have no manner class (prereg §5.2: "VLEN: no mclass")
        opts = {"has_mclass": contrast not in ("VLEN", "NASAL_LEX"),
                "has_scen": bool(rows.scen.nunique() > 1) if len(rows) else False,
                "L_kind": L_kind, "perm": perm, "profile_ci": profile}
        if perm:
            opts["spec_status"] = self.spec_status(sorted(rows.L1.unique()))
        return self.add(model, contrast, variant, rows, extra, pass_name, **opts)

    def build_h1(self, robustness: bool = True, exploratory: bool = True):
        P = "primary"
        nuk = self.passes[P].utts
        loan_ok = bool(nuk.nukta_hyp.sum() >= 0.5 * nuk.nukta_ref.sum())
        self.loan_ok = {"nukta_ref": int(nuk.nukta_ref.sum()), "nukta_hyp": int(nuk.nukta_hyp.sum()),
                        "loan_contrasts_scored": loan_ok}
        # P1 primary: confirmatory + exploratory, with permutation and profile CI
        contrasts = list(CONFIRMATORY) + (list(EXPLORATORY_P1) if exploratory else [])
        for c in contrasts:
            if c in LOAN_CONTRASTS and not loan_ok:
                self.variants.append({"model": "P1", "contrast": c, "variant": "primary",
                                      "pass": P, "key": "",
                                      "skip": "hypothesis nukta count < 0.5 x reference"})
                continue
            self.p1(c, "primary", perm=True, profile=True)
        # SCHWA_FINAL (s1): primary + R14/R15
        lm = M.l_map("SCHWA_FINAL")
        for v, view in (("primary", "no_single_vowel"), ("R14_exact", "exact"),
                        ("R15_fuzzy", "fuzzy")):
            rows, extra = s1_rows(self.passes[P], lm, view)
            opts = {"has_scen": rows.scen.nunique() > 1, "L_kind": "binary",
                    "perm": v == "primary", "profile_ci": v == "primary"}
            if v == "primary":
                opts["spec_status"] = self.spec_status(sorted(rows.L1.unique()))
            self.add("S1", "SCHWA_FINAL", v, rows, extra, P, **opts)
        # native baseline (Hindi-L1 speakers), placebo
        for c in CONFIRMATORY:
            self.p1(c, "native_baseline", lmap={}, only_native=True, model="NATIVE")
        for c in CONFIRMATORY:
            self.p1(PLACEBO, f"placebo_{c}", lmap=M.l_map(c))
        # O1
        rows, extra, member = o1_rows(self.passes[P], self.prof)
        prof = {l1: {c: self.prof.at[l1, c] for c in CONFIRMATORY + O1_DROP_IF_LACK}
                for l1 in self.prof.index}
        self.add("O1", "OMNIBUS", "primary", rows, extra, P, has_scen=rows.scen.nunique() > 1,
                 member=member, profiles=prof, perm=True, n_perm=50_000)
        # D1
        for c in D1_CONTRASTS:
            if c in LOAN_CONTRASTS and not loan_ok:
                continue
            rows, extra = build_d1(self.passes[P], c, M.l_map(c), self.subs)
            self.add("D1", c, "primary", rows, extra, P, profile_ci=True)
        # W1 (R1)
        acc = speaker_acc(self.passes[P], self.prof)
        for c in CONFIRMATORY:
            rows, extra = w1_rows(self.passes[P], c, M.l_map(c), acc)
            self.add("W1", c, "R1_W1", rows, extra, P, has_scen=True)
        if robustness:
            self.build_robustness(acc)

    def build_robustness(self, acc):
        """R2–R16 for the confirmatory contrasts (R1 = W1 is built in build_h1)."""
        P = "primary"
        for c in CONFIRMATORY:
            lm = M.l_map(c)
            self.p1(c, "R2_hindi_in_have", add_native=True)
            self.p1(c, "R3_extempore", scen="Extempore")
            self.p1(c, "R4_graded", lmap=M.l_map(c, "graded"), L_kind="continuous")
            for tie in R5_TIE:
                self.p1(c, f"R4_tie_{tie}", lmap=M.l_map(c, "status", tie))
            for rule in M.R5_RULES:
                for tie in R5_TIE:
                    self.p1(c, f"R5_{rule}_tie_{tie}", lmap=M.l_map(c, rule, tie))
            if "R6_verbatim" in self.passes:
                self.p1(c, "R6_verbatim", pass_name="R6_verbatim")
            self.p1(c, "R7_err_string", elig="err_string")
            for pn in ("R7_strip_loan", "R7_strip_all", "R16_fuzzy_unit", "R8_mms", "R8_whisper",
                       "R8_rnnt"):
                if pn in self.passes:
                    self.p1(c, pn, pass_name=pn)
            for l1 in sorted(k for k, v in lm.items() if v == 1.0):
                self.p1(c, f"R9_drop_{l1}", drop_l1=(l1,))
            # R10: conditional logistic regression on the primary rows
            rows, extra = p1_rows(self.passes[P], c, lm)
            self.add("CLOGIT", c, "R10_clogit", rows, extra, P,
                     has_mclass=c not in ("VLEN", "NASAL_LEX"))
            self.p1(c, "R11_words_both", words_both=True)
            self.p1(c, "R12_phone_pairs", y_col="y_pairs")
            self.p1(c, "R13_no_urdu", drop_l1=(URDU,))
            self.p1(c, "R14_exact", view="exact")
            self.p1(c, "R15_fuzzy", view="fuzzy")

    # -- H2 ---------------------------------------------------------------------
    def build_h2(self):
        l1t, st = h2_tables(self.passes["primary"], self.spk)
        l1t.to_csv(self.run / "h2_l1.csv", index=False)
        st.to_csv(self.run / "h2_speaker.csv", index=False)
        self.jobs["H2"] = {"key": "H2", "model": "H2", "contrast": "", "variant": "primary",
                           "rows": "h2_l1.csv", "speaker_rows": "h2_speaker.csv",
                           "out": "fits/H2.json", "bodo": BODO, "urdu": URDU,
                           "native": NATIVE_L1, "seed": self.seed}
        self.variants.append({"model": "H2", "contrast": "", "variant": "primary",
                              "pass": "primary", "key": "H2", "skip": ""})

    def write(self, extra_meta: dict | None = None):
        from salproj.analysis.provenance import write_csv, write_json

        jobs = list(self.jobs.values())
        # heavy jobs first so the array finishes sooner
        order = {"W1": 0, "O1": 1, "P1": 2, "S1": 3, "NATIVE": 4, "D1": 5, "CLOGIT": 6, "H2": 7}
        jobs.sort(key=lambda j: (order.get(j["model"], 9), j["key"]))
        with open(self.run / "jobs.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps({"index": i, **j}, ensure_ascii=False) + "\n" for i, j in enumerate(jobs))
        write_csv(pd.DataFrame(self.variants), self.run / "variants.csv")
        write_csv(pd.DataFrame(self.summary), self.run / "rows_summary.csv")
        exc = pd.concat([exclusion_counts(p) for p in self.passes.values()])
        write_csv(exc, self.run / "exclusions.csv")
        write_json(self.run / "build.json",
                   {"n_jobs": len(jobs), "passes": sorted(self.passes),
                    "loan_check": getattr(self, "loan_ok", None), **(extra_meta or {})})
        return len(jobs)


def build_all(run_dir: Path, passes=tuple(PASSES), robustness=True, exploratory=True,
              minimal=False, extra_meta=None) -> int:
    """All tables and jobs. ``minimal`` (validation replicates only): P1 of the K = 3
    confirmatory contrasts with the L1 permutation (Wald CI) and H2."""
    present = tuple(p for p in passes if (Path(run_dir) / "passes" / p / "tokens.parquet").exists())
    if "primary" not in present:
        raise FileNotFoundError(f"no primary pass in {run_dir}/passes")
    b = Builder(run_dir, present)
    if minimal:
        for c in CONFIRMATORY:
            b.p1(c, "primary", perm=True, profile=False)
    else:
        b.build_h1(robustness=robustness, exploratory=exploratory)
    b.build_h2()
    return b.write({**(extra_meta or {}), "minimal": minimal})


__all__ = [
    "PRIMARY_SYSTEM",
    "Builder",
    "build_all",
    "build_d1",
    "h2_tables",
    "o1_rows",
    "p1_rows",
    "s1_rows",
    "speaker_acc",
    "w1_rows",
]
