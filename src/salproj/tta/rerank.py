"""O5 reranking: weights chosen on half A, one test on half B (docs/tta_o5.md). Runs locally.

Each system is a set of features. Its weights are found by coordinate search over fixed grids (4 passes,
start from the M3 + LM setting) to minimise the total word errors of the A speakers. The chosen weights
are then applied once to B (and, as a secondary estimate, the weights from B to A: cross-fitting).

  python -m salproj.tta.rerank --tag o5v1
Writes results/tta/o5_<tag>_{wer,speakers,weights}.csv and o5_<tag>_hyps.jsonl.gz.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from salproj import data
from salproj.tta.o5_split import WORST1, WORST5

GRIDS = {
    "ctc_m3": [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
    "rnnt_m3": [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
    "ctc_m1": [0, 0.1, 0.25, 0.5, 0.75, 1.0],
    "ctc_m2": [0, 0.1, 0.25, 0.5, 0.75, 1.0],
    "ctc_m4": [0, 0.1, 0.25, 0.5, 0.75, 1.0],
    "rnnt_m1": [0, 0.1, 0.25, 0.5, 0.75, 1.0],
    "rnnt_m4": [0, 0.1, 0.25, 0.5, 0.75, 1.0],
    "lm": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5],
    "nw": [-2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4],
    "noov": [-5, -3, -2, -1, -0.5, 0],
    "nent": [0, 0.5, 1, 2, 3],
    "llm": [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0],
    "chan_pool": [0, 0.05, 0.1, 0.25, 0.5, 1.0],
    "chan_l1": [0, 0.25, 0.5, 1.0, 2.0, 3.0],
    "lm_d": [-0.3, -0.15, 0, 0.15, 0.3, 0.5, 0.8],
    "llm_d": [-0.3, -0.15, 0, 0.15, 0.3, 0.5, 0.8],
    "m2_d": [-0.5, -0.25, 0, 0.25, 0.5, 1.0],
}
START = {"ctc_m3": 1.0, "lm": 0.5, "nw": 1.0}
LM_BASE = ["ctc_m3", "lm", "nw", "noov"]
SYSTEMS = {
    # name: features (the protocol's full system is "full"; the rest are ablations)
    "lm_only": LM_BASE,
    "lm_rnnt": LM_BASE + ["rnnt_m3"],
    "exposure_m2": LM_BASE + ["rnnt_m3", "ctc_m2"],
    "extra_hindi_m1m4": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m4", "rnnt_m1", "rnnt_m4"],
    "all_models": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m2", "ctc_m4", "rnnt_m1", "rnnt_m4"],
    "no_m2": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m4", "rnnt_m1", "rnnt_m4", "nent", "llm"],
    "no_entity": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m2", "ctc_m4", "rnnt_m1", "rnnt_m4", "llm"],
    "no_llm": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m2", "ctc_m4", "rnnt_m1", "rnnt_m4", "nent"],
    "full": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m2", "ctc_m4", "rnnt_m1", "rnnt_m4", "nent", "llm"],
    # deviation 8: phonological channel from the confusion matrices, without and with the speaker's L1
    "full_chan": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m2", "ctc_m4", "rnnt_m1", "rnnt_m4", "nent", "llm",
                            "chan_pool"],
    "full_chan_l1": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m2", "ctc_m4", "rnnt_m1", "rnnt_m4", "nent", "llm",
                               "chan_pool", "chan_l1"],
    # deviation 9: LM, Sarvam-1 and M2 weights that grow with the L1's phonological distance from Hindi
    "full_dist": LM_BASE + ["rnnt_m3", "ctc_m1", "ctc_m2", "ctc_m4", "rnnt_m1", "rnnt_m4", "nent", "llm",
                            "lm_d", "llm_d", "m2_d"],
}
CHAN = ("chan_pool", "chan_l1", "chan_wrong")
DIST = {"lm_d": "lm", "llm_d": "llm", "m2_d": "ctc_m2"}
CONTROL = {"chan_l1": "chan_wrong", "lm_d": "lm_dw", "llm_d": "llm_dw", "m2_d": "m2_dw"}   # another L1's value
DIST_COL = "d_contrast_graded_candidates"   # the registered primary distance of H2


def l1_distance(l1s: list[str], seed: int = 0) -> tuple[dict[str, float], dict[str, float]]:
    """Per L1: H2's primary phonological distance from Hindi, scaled to [0, 1] by the largest value,
    Hindi set to 0 (the reference); and the control, the distances permuted among the non-native L1s
    with no L1 keeping its own value (seed 0)."""
    t = pd.read_csv("results/analysis/h2_l1_table.csv").set_index("l1")[DIST_COL]
    d = {x: (0.0 if x == "hin" else float(t[x]) / float(t.max())) for x in l1s}
    nn = sorted(x for x in l1s if x != "hin")
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(nn)
        if all(a != b for a, b in zip(nn, perm, strict=True)):
            break
    dw = {**{a: d[b] for a, b in zip(nn, perm, strict=True)}, "hin": 0.0}
    return d, dw
PRIMARY = "full"
MBR_TEMPS = (0.25, 0.5, 1.0, 2.0, 4.0)
BASELINE = "greedy_rnnt_m3"


def read_jsonl(p: Path) -> list[dict]:
    with gzip.open(p, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load(tag: str, dataset: str, root: Path = Path("outputs/tta/o5"), chan: str = "") -> tuple[pd.DataFrame, dict]:
    """One row per (utterance, hypothesis) with all features; and the greedy records by utterance.
    chan: dev or test, the L1 channel features of that mode (salproj.tta.l1chan), if present."""
    d = root / tag / dataset
    greedy, rows = {}, []
    for p in sorted(d.glob("nbest-*.jsonl.gz")):
        s = p.name.split("-")[1].split(".")[0]
        g = {r["utt_id"]: r for r in read_jsonl(d / f"greedy-{s}.jsonl.gz")}
        greedy.update(g)
        ft = {r["utt_id"]: r for r in read_jsonl(d / f"feats-{s}.jsonl.gz")}
        llm_p = d / f"llm-{s}.jsonl.gz"
        llm = {r["utt_id"]: r for r in read_jsonl(llm_p)} if llm_p.exists() else {}
        ch_p = d / f"chan-{chan}-{s}.jsonl.gz"
        ch = {r["utt_id"]: r for r in read_jsonl(ch_p)} if chan and ch_p.exists() else {}
        for r in read_jsonl(p):
            u = r["utt_id"]
            f = ft[u]
            for k, h in enumerate(r["hyps"]):
                row = {"utt_id": u, "k": k, "text": h["text"], "src": "|".join(h["src"]),
                       "lm": h["lm"], "nw": h["nw"], "noov": h["noov"], "nent": h["nent"]}
                for key in ("ctc_m1", "ctc_m2", "ctc_m3", "ctc_m4", "rnnt_m1", "rnnt_m3", "rnnt_m4"):
                    row[key] = f[key][k]
                row["llm"] = llm[u]["llm"][k] if u in llm else np.nan
                for key in CHAN:
                    row[key] = ch[u][key][k] if u in ch else np.nan
                rows.append(row)
    return pd.DataFrame(rows), greedy


MONTHS_DAYS = ("जनवरी फ़रवरी फरवरी मार्च अप्रैल मई जून जुलाई अगस्त सितंबर सितम्बर अक्टूबर अक्तूबर नवंबर नवम्बर "
               "दिसंबर दिसम्बर सोमवार मंगलवार बुधवार गुरुवार बृहस्पतिवार शुक्रवार शनिवार रविवार चैत्र वैशाख ज्येष्ठ "
               "आषाढ़ श्रावण सावन भाद्रपद भादों आश्विन कार्तिक मार्गशीर्ष अगहन पौष माघ फाल्गुन फागुन तारीख़ तारीख")


def entity_vocab(ent_path: Path) -> tuple[set[str], set[str], set[str]]:
    """(number words, date words, name words). Names: the gazetteer word list (common LM words removed)."""
    import unicodedata

    from salproj.normalize import _HINDI_0_99, _SCALES

    nums = set(_HINDI_0_99) | {w for _, w in _SCALES} | {"हज़ार", "करोड़", "करोड", "डेढ़", "ढाई", "सवा", "साढ़े", "पौने"}
    nums = {unicodedata.normalize("NFC", w) for x in nums for w in x.split()}
    dates = {unicodedata.normalize("NFC", w) for w in MONTHS_DAYS.split()}
    names = set(ent_path.read_text(encoding="utf-8").split()) if ent_path.exists() else set()
    return nums, dates, names - nums - dates


def entity_errors(ref: str, hyp: str, vocab: tuple[set[str], set[str], set[str]]) -> dict[str, int]:
    """Reference entity tokens (numbers incl. digit strings, dates, names) and how many of them the
    hypothesis does not match in the word alignment."""
    r, h = data.normalize_min(ref).split(), data.normalize_min(hyp).split()
    nums, dates, names = vocab
    kind = []
    for w in r:
        if any(ch.isdigit() for ch in w) or w in nums:
            kind.append("number")
        elif w in dates:
            kind.append("date")
        elif w in names:
            kind.append("name")
        else:
            kind.append("")
    ok = [False] * len(r)
    for op in Levenshtein.opcodes(r, h):
        if op.tag == "equal":
            for k in range(op.src_start, op.src_end):
                ok[k] = True
    out = {}
    for c in ("number", "date", "name"):
        idx = [k for k, x in enumerate(kind) if x == c]
        out[f"n_{c}"], out[f"wrong_{c}"] = len(idx), sum(not ok[k] for k in idx)
    return out


def word_errors(ref: str, hyp: str) -> int:
    return Levenshtein.distance(data.normalize_min(ref).split(), data.normalize_min(hyp).split())


class Table:
    """Feature matrix grouped by utterance, with word errors of every hypothesis."""

    def __init__(self, df: pd.DataFrame, refs: dict[str, str], feats: list[str]):
        df = df.sort_values(["utt_id", "k"]).reset_index(drop=True)
        self.df = df
        self.utts = df.utt_id.drop_duplicates().to_numpy()
        self.start = np.flatnonzero(np.r_[True, df.utt_id.to_numpy()[1:] != df.utt_id.to_numpy()[:-1]])
        self.err = np.array([word_errors(refs[u], t) for u, t in zip(df.utt_id, df.text, strict=True)])
        self.n_ref = {u: len(data.normalize_min(refs[u]).split()) for u in self.utts}
        self.X = {f: df[f].to_numpy(dtype=np.float64) for f in feats}

    def pairwise(self) -> list[np.ndarray]:
        """Word edit distance between every two hypotheses of each utterance (computed once)."""
        if getattr(self, "_pw", None) is None:
            words = [data.normalize_min(t).split() for t in self.df.text]
            ends = np.r_[self.start[1:], len(self.df)]
            self._pw = [np.array([[Levenshtein.distance(words[i], words[j]) for j in range(st, en)]
                                  for i in range(st, en)], dtype=np.float32)
                        for st, en in zip(self.start, ends, strict=True)]
        return self._pw

    def scores(self, w: dict[str, float]) -> np.ndarray:
        s = np.zeros(len(self.df))
        for f, v in w.items():
            if v:
                s += v * np.nan_to_num(self.X[f], nan=0.0)
        return s

    def pick_mbr(self, w: dict[str, float], temp: float) -> np.ndarray:
        """Minimum Bayes risk: the hypothesis with the lowest expected word errors under
        p(h) proportional to exp(score / temp) over the n-best list."""
        s = self.scores(w)
        out = np.empty(len(self.start), dtype=np.int64)
        for u, (st, pw) in enumerate(zip(self.start, self.pairwise(), strict=True)):
            x = s[st:st + len(pw)] / temp
            p = np.exp(x - x.max())
            p /= p.sum()
            out[u] = st + int(np.argmin(pw @ p))
        return out

    def pick(self, w: dict[str, float]) -> np.ndarray:
        """Row index of the chosen hypothesis of every utterance (first maximum on ties)."""
        s = np.zeros(len(self.df))
        for f, v in w.items():
            if v:
                s += v * np.nan_to_num(self.X[f], nan=0.0)
        mx = np.maximum.reduceat(s, self.start)
        is_max = s == np.repeat(mx, np.diff(np.r_[self.start, len(s)]))
        idx = np.flatnonzero(is_max)
        first = np.searchsorted(idx, self.start)
        return idx[first]


def tune(tab: Table, feats: list[str], mask: np.ndarray, passes: int = 4) -> tuple[dict, int]:
    """Coordinate search on the utterances where mask is True; returns weights and A errors."""
    w = {f: START.get(f, 0.0) for f in feats}

    def cost(w):
        return int(tab.err[tab.pick(w)][mask].sum())

    best = cost(w)
    for _ in range(passes):
        changed = False
        for f in feats:
            for v in GRIDS[f]:
                if v == w[f]:
                    continue
                c = cost({**w, f: v})
                if c < best:
                    best, w, changed = c, {**w, f: v}, True
        if not changed:
            break
    return w, best


def bootstrap(err_s: np.ndarray, err_b: np.ndarray, n_s: np.ndarray, draws: int = 2000, seed: int = 0):
    """Speaker bootstrap of the WER difference (points), and a sign-flip p over speakers."""
    rng = np.random.default_rng(seed)
    k = len(n_s)
    idx = rng.integers(0, k, size=(draws, k))
    d = 100 * (err_s[idx].sum(1) - err_b[idx].sum(1)) / n_s[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    diff = err_s - err_b
    obs = abs(diff.sum())
    if k <= 16:
        signs = np.array([[1 if (m >> j) & 1 else -1 for j in range(k)] for m in range(2 ** k)])
    else:
        signs = rng.choice([-1, 1], size=(20000, k))
    p = float(np.mean(np.abs((signs * diff).sum(1)) >= obs - 1e-9))
    return float(lo), float(hi), p


def groups(spk: pd.DataFrame) -> dict[str, list[str]]:
    g = {"all": list(spk.speaker_id), "non_native": list(spk.speaker_id[spk.l1_iso != "hin"]),
         "native": list(spk.speaker_id[spk.l1_iso == "hin"]), "worst1": list(spk.speaker_id[spk.l1_iso == WORST1]),
         "worst5": list(spk.speaker_id[spk.l1_iso.isin(WORST5)])}
    for l1 in sorted(spk.l1_iso.unique()):
        g[f"l1:{l1}"] = list(spk.speaker_id[spk.l1_iso == l1])
    return g


NATIVE_NAME = {"fleurs": "fleurs_hi_test", "indicvoices": "indicvoices_hi_valid"}
PAIRS = [("full_chan", "full"), ("full_chan_l1", "full_chan"), ("full_chan_l1_wrongl1", "full_chan_l1"),
         ("full_dist", "full"), ("full_dist_wrongl1", "full_dist")]


def paired(spk_rows: pd.DataFrame, spk: pd.DataFrame, test: str = "B") -> pd.DataFrame:
    """WER difference of system a against system b (deviations 8 and 9), per speaker group, with the
    speaker bootstrap CI and sign-flip test."""
    G = groups(spk)
    rows = []
    for a, b in PAIRS:
        x = spk_rows[(spk_rows.system == a) & (spk_rows.test == test)].set_index("speaker_id")
        y = spk_rows[(spk_rows.system == b) & (spk_rows.test == test)].set_index("speaker_id")
        if x.empty or y.empty:
            continue
        for gname in ("all", "non_native", "native", "worst5", "worst1"):
            m = [s for s in G[gname] if s in x.index]
            e, f, n = x.errors[m].to_numpy(), y.errors[m].to_numpy(), x.words[m].to_numpy()
            lo, hi, pv = bootstrap(e, f, n)
            rows.append({"system": a, "against": b, "group": gname, "speakers": len(m),
                         "wer": round(100 * e.sum() / n.sum(), 2), "wer_against": round(100 * f.sum() / n.sum(), 2),
                         "delta": round(100 * (e.sum() - f.sum()) / n.sum(), 2), "ci_lo": round(lo, 2),
                         "ci_hi": round(hi, 2), "p_signflip": round(pv, 4)})
    return pd.DataFrame(rows)


def entity_table(utts: list[str], texts: dict[str, list[str]], refs: dict[str, str], l1s: list[str],
                 ent_path: Path) -> pd.DataFrame:
    """Entity error rate (numbers, dates, names) per system, for all test utterances and for the worst-5
    L1s against the other L1s."""
    ev = entity_vocab(ent_path)
    erows = []
    for key, hyps in texts.items():
        tot: dict[tuple[str, str], int] = {}
        for u, h, l1 in zip(utts, hyps, l1s, strict=True):
            e = entity_errors(refs[u], h, ev)
            for gname in ("all", "worst5" if l1 in WORST5 else "other"):
                for k2, v in e.items():
                    tot[(gname, k2)] = tot.get((gname, k2), 0) + v
        for gname in ("all", "worst5", "other"):
            n = sum(tot.get((gname, f"n_{c}"), 0) for c in ("number", "date", "name"))
            w = sum(tot.get((gname, f"wrong_{c}"), 0) for c in ("number", "date", "name"))
            row = {"system": key, "group": gname, "entity_tokens": n, "entity_wrong": w,
                   "entity_error_rate": round(100 * w / max(n, 1), 2)}
            for c in ("number", "date", "name"):
                row[f"n_{c}"] = tot.get((gname, f"n_{c}"), 0)
                row[f"err_rate_{c}"] = round(100 * tot.get((gname, f"wrong_{c}"), 0) / max(row[f"n_{c}"], 1), 2)
            erows.append(row)
    return pd.DataFrame(erows)


def entity_only(tag: str, mode: str, ent_path: Path) -> pd.DataFrame:
    """Entity error rate of the saved test-half hypotheses (o5_<tag>_<mode>_hyps.jsonl.gz) with another
    name list; no reranking. Output: o5_<tag>_<mode>_entity_<list stem>.csv."""
    dec = {r["utt_id"]: r for r in read_jsonl(Path("results/decodes/lahaja-m3-rnnt.jsonl.gz"))}
    spk = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str})
    l1 = dict(zip(spk.speaker_id, spk.l1_iso, strict=True))
    hy = [r for r in read_jsonl(Path("results/tta") / f"o5_{tag}_{mode}_hyps.jsonl.gz") if r["half"] == "B"]
    keys = [k for k in (BASELINE, "lm_only", PRIMARY, f"{PRIMARY}_mbr", "no_llm_mbr") if all(k in r for r in hy)]
    ent = entity_table([r["utt_id"] for r in hy], {k: [r[k] for r in hy] for k in keys},
                       {u: r["ref_text"] for u, r in dec.items()},
                       [l1[dec[r["utt_id"]]["speaker_id"]] for r in hy], ent_path)
    p = Path("results/tta") / f"o5_{tag}_{mode}_entity_{ent_path.stem}.csv"
    ent.to_csv(p, index=False)
    data.write_meta(p, step="o5_entity_only", tag=tag, mode=mode, names=str(ent_path))
    return ent


def apply_native(tag: str, mode: str, ds: str, ent_p: Path) -> pd.DataFrame:
    """Native Hindi check: the weights tuned on A (A1 in dev mode), read from
    results/tta/o5_<tag>_<mode>_weights.csv, applied unchanged to FLEURS Hindi test or IndicVoices Hindi
    valid. The gazetteer-word count is recomputed with the same word list as on LAHAJA. CI: bootstrap
    of the WER difference over speakers (IndicVoices) or utterances (FLEURS has no speaker ids)."""
    wt = pd.read_csv(Path("results/tta") / f"o5_{tag}_{mode}_weights.csv")
    wt = wt[wt.tuned_on == "A"]
    df, g = load(tag, ds)
    for f in DIST:   # native Hindi speakers: distance 0, so the distance terms vanish
        df[f] = 0.0
        df[CONTROL[f]] = 0.0
    ents = set(ent_p.read_text(encoding="utf-8").split())
    df["nent"] = [sum(w in ents for w in t.split()) for t in df.text]
    refs = {u: r["ref"] for u, r in g.items()}
    tab = Table(df, refs, sorted({f for fs in SYSTEMS.values() for f in fs}))
    src = tab.df.src.to_numpy()
    counts = np.diff(np.r_[tab.start, len(tab.df)])
    base = np.array([st + next(i for i in range(n) if "greedy_rnnt_m3" in src[st + i].split("|"))
                     for st, n in zip(tab.start, counts, strict=True)])
    unit = np.array([g[u].get("speaker_id", u) for u in tab.utts])
    n_ref = np.array([tab.n_ref[u] for u in tab.utts])
    nw = pd.Series(n_ref).groupby(unit).sum()
    berr = pd.Series(tab.err[base]).groupby(unit).sum()
    picks = {BASELINE: base}
    for r in wt.itertuples():
        fs = SYSTEMS[r.system.removesuffix("_mbr")]
        w = {f: float(getattr(r, f)) for f in fs}
        mbr = r.system.endswith("_mbr")
        picks[r.system] = tab.pick_mbr(w, float(r.mbr_temp)) if mbr else tab.pick(w)
    rows = []
    for key, p in picks.items():
        err = pd.Series(tab.err[p]).groupby(unit).sum()
        e, b, n = err[nw.index].to_numpy(), berr[nw.index].to_numpy(), nw.to_numpy()
        lo, hi, pv = bootstrap(e, b, n) if key != BASELINE else (0.0, 0.0, 1.0)
        wer, bwer = 100 * e.sum() / n.sum(), 100 * b.sum() / n.sum()
        rows.append({"system": key, "dataset": NATIVE_NAME[ds], "utts": len(tab.utts), "units": len(nw),
                     "unit": "speaker" if "speaker_id" in g[tab.utts[0]] else "utterance",
                     "words": int(n.sum()), "wer": round(wer, 2), "base_wer": round(bwer, 2),
                     "rel": round(100 * (wer - bwer) / bwer, 1), "ci_lo": round(lo, 2), "ci_hi": round(hi, 2),
                     "p_signflip": round(pv, 4)})
    out = pd.DataFrame(rows)
    p = Path("results/tta") / f"o5_{tag}_{mode}_{ds}.csv"
    out.to_csv(p, index=False)
    data.write_meta(p, step="o5_native_check", tag=tag, mode=mode, dataset=NATIVE_NAME[ds],
                    weights=f"results/tta/o5_{tag}_{mode}_weights.csv, tuned on " + ("A1" if mode == "dev" else "A"),
                    names=str(ent_p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fleurs", action="store_true", help="also apply the A weights to FLEURS Hindi test")
    ap.add_argument("--native-only", choices=["fleurs", "indicvoices"],
                    help="only apply the saved A weights of --mode to this native Hindi set (LAHAJA not read)")
    ap.add_argument("--entity-only", action="store_true",
                    help="only recompute the entity error rate of the saved test hypotheses with --entity-words")
    ap.add_argument("--entity-words", default="results/tta/o5_entity_words.txt",
                    help="name list for the gazetteer-word feature and the entity error rate")
    ap.add_argument("--mode", choices=["dev", "test"], default="dev",
                    help="dev: half A only, split again into A1 (as A) and A2 (as B); half B is not read. "
                         "test: the one evaluation on half B")
    a = ap.parse_args()
    if a.native_only:
        print(apply_native(a.tag, a.mode, a.native_only, Path(a.entity_words)).to_string(index=False))
        return
    if a.entity_only:
        print(entity_only(a.tag, a.mode, Path(a.entity_words)).to_string(index=False))
        return
    out = Path("results/tta")
    dec = {r["utt_id"]: r for r in read_jsonl(Path("results/decodes/lahaja-m3-rnnt.jsonl.gz"))}
    refs = {u: r["ref_text"] for u, r in dec.items()}
    split = pd.read_csv("results/tta/o5_split.csv", dtype={"speaker_id": str})
    spk = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str})[["speaker_id", "l1_iso"]]
    spk = spk.merge(split[["speaker_id", "half"]], on="speaker_id")
    if a.mode == "dev":
        # within half A, the same per-L1 rule with another seed: A1 plays A, A2 plays B; B is dropped
        from salproj.tta.o5_split import split as do_split

        sub = do_split(spk[spk.half == "A"].drop(columns="half"), seed=2027)
        spk = spk[spk.half == "A"].drop(columns="half").merge(sub[["speaker_id", "half"]], on="speaker_id")
    df, _ = load(a.tag, "lahaja", chan=a.mode)
    ent_p = Path(a.entity_words)
    if ent_p.exists():   # full gazetteer list (may be larger than the one the beam stage used)
        ents = set(ent_p.read_text(encoding="utf-8").split())
        df["nent"] = [sum(w in ents for w in t.split()) for t in df.text]
    keep_spk = set(spk.speaker_id)
    df = df[df.utt_id.map(lambda u: dec[u]["speaker_id"] in keep_spk)].copy()
    d_of, dw_of = l1_distance(sorted(spk.l1_iso.unique()))
    l1_by_spk = dict(zip(spk.speaker_id, spk.l1_iso, strict=True))
    du = df.utt_id.map(lambda u: d_of[l1_by_spk[dec[u]["speaker_id"]]])
    dwu = df.utt_id.map(lambda u: dw_of[l1_by_spk[dec[u]["speaker_id"]]])
    for f, base_f in DIST.items():
        df[f] = df[base_f] * du
        df[CONTROL[f]] = df[base_f] * dwu
    have_llm = df.llm.notna().all()
    have_chan = df.chan_l1.notna().all()
    feats_all = sorted({f for fs in SYSTEMS.values() for f in fs} | set(CHAN) | set(CONTROL.values()))
    tab = Table(df, refs, feats_all)
    utt_spk = np.array([dec[u]["speaker_id"] for u in tab.utts])
    spk_l1 = dict(zip(spk.speaker_id, spk.l1_iso, strict=True))
    half = dict(zip(spk.speaker_id, spk.half))
    utt_half = np.array([half[s] for s in utt_spk])
    counts = np.diff(np.r_[tab.start, len(tab.df)])
    srcs = tab.df.src.to_numpy()
    # baseline: the row whose sources include the M3 RNN-T greedy output (equal to the locked decode)
    base_rows = []
    for u, st, n in zip(tab.utts, tab.start, counts, strict=True):
        hit = [st + i for i in range(n) if "greedy_rnnt_m3" in srcs[st + i].split("|")]
        if data.normalize_min(tab.df.text[hit[0]]) != data.normalize_min(dec[u]["hyp"]):
            raise RuntimeError(f"{u}: RNN-T greedy differs from the locked decode")
        base_rows.append(hit[0])
    picks = {BASELINE: np.array(base_rows)}
    weights, w_A = [], {}
    for name, fs in SYSTEMS.items():
        if ("llm" in fs and not have_llm) or ("chan_pool" in fs and not have_chan):
            continue
        chosen, wrong = {}, {}
        for train in ("A", "B"):
            w, c = tune(tab, fs, utt_half == train)
            weights.append({"system": name, "tuned_on": train, "train_errors": c, **w})
            chosen[train] = tab.pick(w)
            if any(f in CONTROL for f in w):   # control: the same weights with another L1's values
                wrong[train] = tab.pick({CONTROL.get(f, f): v for f, v in w.items()})
            if train == "A":
                w_A[name] = w
        picks[name] = np.where(utt_half == "B", chosen["A"], -1)                   # main test: A weights on B
        picks[f"{name}@xfit"] = np.where(utt_half == "B", chosen["A"], chosen["B"])  # each half by the other
        if wrong:
            picks[f"{name}_wrongl1"] = np.where(utt_half == "B", wrong["A"], -1)
            picks[f"{name}_wrongl1@xfit"] = np.where(utt_half == "B", wrong["A"], wrong["B"])
    # MBR on top of the primary system's weights (or no_llm before the Sarvam-1 scores exist); the
    # temperature is chosen on the training half
    base = PRIMARY if PRIMARY in w_A else "no_llm"
    if base in w_A:
        chosen = {}
        for train in ("A", "B"):
            wt = {k: v for k, v in next(x for x in weights if x["system"] == base and x["tuned_on"] == train).items()
                  if k not in ("system", "tuned_on", "train_errors")}
            best = None
            for temp in MBR_TEMPS:
                c = int(tab.err[tab.pick_mbr(wt, temp)][utt_half == train].sum())
                if best is None or c < best[0]:
                    best = (c, temp)
            weights.append({"system": f"{base}_mbr", "tuned_on": train, "train_errors": best[0],
                            "mbr_temp": best[1], **wt})
            chosen[train] = tab.pick_mbr(wt, best[1])
        picks[f"{base}_mbr"] = np.where(utt_half == "B", chosen["A"], -1)
        picks[f"{base}_mbr@xfit"] = np.where(utt_half == "B", chosen["A"], chosen["B"])
    # cross-fitted systems: test rows from both directions; main systems use B rows only
    rows, spk_rows = [], []
    n_ref = np.array([tab.n_ref[u] for u in tab.utts])
    G = groups(spk)
    for key, p in picks.items():
        for test_half in ("B", "all") if key == BASELINE else (("B",) if "@xfit" not in key else ("all",)):
            sel = (utt_half == "B") if test_half == "B" else np.ones(len(tab.utts), bool)
            if (p[sel] < 0).any():
                raise RuntimeError(f"{key}: missing picks on {test_half}")
            err = pd.Series(np.where(sel, tab.err[np.where(p >= 0, p, 0)], 0)).groupby(utt_spk).sum()
            nw = pd.Series(np.where(sel, n_ref, 0)).groupby(utt_spk).sum()
            berr = pd.Series(np.where(sel, tab.err[picks[BASELINE]], 0)).groupby(utt_spk).sum()
            for gname, members in G.items():
                m = [s for s in members if nw.get(s, 0) > 0]
                if not m:
                    continue
                e, b, n = err[m].to_numpy(), berr[m].to_numpy(), nw[m].to_numpy()
                wer, bwer = 100 * e.sum() / n.sum(), 100 * b.sum() / n.sum()
                lo, hi, pv = bootstrap(e, b, n) if key != BASELINE else (0.0, 0.0, 1.0)
                rows.append({"system": key, "test": test_half, "group": gname, "speakers": len(m),
                             "words": int(n.sum()), "wer": round(wer, 2), "base_wer": round(bwer, 2),
                             "delta": round(wer - bwer, 2), "rel": round(100 * (wer - bwer) / bwer, 1),
                             "ci_lo": round(lo, 2), "ci_hi": round(hi, 2), "p_signflip": round(pv, 4)})
            for s in nw.index:
                if nw[s] > 0:
                    spk_rows.append({"system": key, "test": test_half, "speaker_id": s, "words": int(nw[s]),
                                     "errors": int(err[s]), "base_errors": int(berr[s])})
    res = pd.DataFrame(rows)
    res.to_csv(out / f"o5_{a.tag}_{a.mode}_wer.csv", index=False)
    pd.DataFrame(spk_rows).to_csv(out / f"o5_{a.tag}_{a.mode}_speakers.csv", index=False)
    pr = paired(pd.DataFrame(spk_rows), spk)
    pr.to_csv(out / f"o5_{a.tag}_{a.mode}_l1aware.csv", index=False)
    data.write_meta(out / f"o5_{a.tag}_{a.mode}_l1aware.csv", step="o5_l1aware", tag=a.tag, mode=a.mode,
                    pairs=PAIRS, test="B (A2 in dev mode)")
    print(pr.to_string(index=False))
    pd.DataFrame(weights).to_csv(out / f"o5_{a.tag}_{a.mode}_weights.csv", index=False)
    # best-to-worst gap over non-native L1s
    gap = []
    for (key, test), r in res[res.group.str.startswith("l1:") & (res.group != "l1:hin")].groupby(["system", "test"]):
        gap.append({"system": key, "test": test, "best_l1": r.loc[r.wer.idxmin(), "group"],
                    "worst_l1": r.loc[r.wer.idxmax(), "group"], "gap": round(r.wer.max() - r.wer.min(), 2)})
    pd.DataFrame(gap).to_csv(out / f"o5_{a.tag}_{a.mode}_gap.csv", index=False)
    with gzip.open(out / f"o5_{a.tag}_{a.mode}_hyps.jsonl.gz", "wt", encoding="utf-8") as f:
        for i, u in enumerate(tab.utts):
            rec = {"utt_id": u, "half": utt_half[i]}
            for key in (BASELINE, PRIMARY, f"{PRIMARY}_mbr", "no_llm_mbr", "lm_only"):
                if key in picks and picks[key][i] >= 0:
                    rec[key] = tab.df.text[picks[key][i]]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    for p in ("wer", "speakers", "weights", "gap", "hyps"):
        ext = "jsonl.gz" if p == "hyps" else "csv"
        data.write_meta(out / f"o5_{a.tag}_{a.mode}_{p}.{ext}", step="o5_rerank", tag=a.tag, mode=a.mode,
                        llm=bool(have_llm),
                        grids=GRIDS, start=START, systems=SYSTEMS, primary=PRIMARY, baseline=BASELINE)
    # entity error rate (proposal O5): numbers, dates and names, on the test half
    test_sel = utt_half == "B"
    texts = {key: [tab.df.text[picks[key][i]] for i in np.flatnonzero(test_sel)]
             for key in (BASELINE, "lm_only", PRIMARY, f"{PRIMARY}_mbr", "no_llm_mbr") if key in picks}
    ent = entity_table([tab.utts[i] for i in np.flatnonzero(test_sel)], texts, refs,
                       [spk_l1[utt_spk[i]] for i in np.flatnonzero(test_sel)], Path(a.entity_words))
    ent.to_csv(out / f"o5_{a.tag}_{a.mode}_entity.csv", index=False)
    data.write_meta(out / f"o5_{a.tag}_{a.mode}_entity.csv", step="o5_rerank_entity", tag=a.tag, mode=a.mode,
                    names=a.entity_words)
    print(ent.to_string(index=False))
    for ds in (["fleurs"] if a.fleurs else []):
        print(apply_native(a.tag, a.mode, ds, Path(a.entity_words)).to_string(index=False))
    show = res[(res.group.isin(["all", "native", "worst1", "worst5", "non_native"]))]
    print(show.to_string(index=False))
    print(pd.DataFrame(gap).to_string(index=False))


if __name__ == "__main__":
    main()
