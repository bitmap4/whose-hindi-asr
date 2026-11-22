"""H3 site tables (prereg §8 as changed by ``prereg/amendment-01.md``): automatic, exploratory.

No human judgement enters. Steps:

1. ``sites``: every word of the ``verbatim`` reference (tags removed, then
   ``normalize_orthographic(nukta="keep", digits="words")``) that is in the
   closed agreement list, for every speaker (non-native and the Hindi-L1
   baseline), with L1, gender typology and G.
2. ``aligned_rows``: for each site and each source (the ``text`` reference and
   each ASR system), the word aligned to the site (``align`` defaults) and its
   class: ``same`` (the site form), ``counterpart`` (its gender counterpart),
   ``other`` (another word) or ``deleted`` (no aligned word).
3. ``summary``: class shares per source and L1 group, with counts.

Whether a site form is standard Hindi is not judged. The ``verbatim`` form is
taken as what the speaker said; the transcribers may have normalised it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from salproj.align import align
from salproj.analysis import NATIVE_L1, SYSTEMS
from salproj.analysis import meta as M
from salproj.normalize import normalize_orthographic

TEXT_SOURCE = "reference_text"
CLASSES = ("same", "counterpart", "other", "deleted")

# (masc. -ā, masc. obl./pl. -e, fem. -ī); variants after the slash
_TRIPLES = """मेरा मेरे मेरी|तेरा तेरे तेरी|हमारा हमारे हमारी|तुम्हारा तुम्हारे तुम्हारी|अपना अपने अपनी|
उसका उसके उसकी|इसका इसके इसकी|उनका उनके उनकी|इनका इनके इनकी|किसका किसके किसकी|का के की|था थे थी|
रहा रहे रही|गया गए/गये गई/गयी|हुआ हुए हुई|सकता सकते सकती|वाला वाले वाली|लगा लगे लगी"""


def _norm(w: str) -> str:
    return M.nfc(normalize_orthographic(w, nukta="keep", digits="words").text)


def counterparts() -> dict[str, frozenset[str]]:
    """form -> its gender counterparts (prereg §8), normalised."""
    out: dict[str, set[str]] = {}
    for tri in _TRIPLES.replace("\n", "").split("|"):
        a, e, i = ([_norm(x) for x in part.split("/")] for part in tri.split())
        for w in a + e:
            out.setdefault(w, set()).update(i)
        for w in i:
            out.setdefault(w, set()).update(a + e)
    return {k: frozenset(v) for k, v in out.items()}


# ---------------------------------------------------------------------------
# sites and aligned words
# ---------------------------------------------------------------------------
def gender_typology(l1: str) -> str:
    if l1 in M.H3_NO_GENDER:
        return "none"
    if l1 in M.H3_SEMANTIC:
        return "semantic"
    return "grammatical"


def sites(refs: pd.DataFrame, speakers: pd.DataFrame | None = None) -> pd.DataFrame:
    """All closed-list sites of the ``verbatim`` reference, every speaker in ``speakers``."""
    spk = (M.speakers() if speakers is None else speakers).set_index("speaker_id")
    forms = set(counterparts())
    rows = []
    for r in refs.itertuples():
        sp = str(r.sp_id)
        if sp not in spk.index:
            continue
        words = normalize_orthographic(M.strip_tags(r.verbatim), nukta="keep",
                                       digits="words").text.split()
        for i, w in enumerate(words):
            w = M.nfc(w)
            if w in forms:
                rows.append({"speaker": sp, "row": int(r.row), "word_index": i, "form": w})
    out = pd.DataFrame(rows, columns=["speaker", "row", "word_index", "form"])
    out["L1"] = out.speaker.map(spk.l1_iso)
    out["native"] = (out.L1 == NATIVE_L1).astype(int)
    out["typology"] = out.L1.map(gender_typology).where(out.native == 0, "native")
    out["G"] = ((out.native == 0) & (out.typology != "grammatical")).astype(int)
    out.insert(0, "site", [f"s{k:05d}" for k in range(len(out))])
    return out


_SIM = re.compile(r"^sim(\d+)$")


def row_to_record(refs: pd.DataFrame, recs: list[dict]) -> dict[int, dict]:
    """LAHAJA reference row -> decode record (real: speaker, fname, duration, verbatim)."""
    if recs and all(_SIM.match(r["utt_id"]) for r in recs):
        return {int(_SIM.match(r["utt_id"]).group(1)): r for r in recs}
    idx = {}
    for r in recs:
        k = (str(r["speaker_id"]), r["utt_id"].split("_f")[0], round(float(r["duration"]), 3),
             r["ref_verbatim"])
        if k in idx:
            raise ValueError(f"ambiguous decode key {k[:3]}")
        idx[k] = r
    out = {}
    for x in refs.itertuples():
        k = (str(x.sp_id), str(x.fname), round(float(x.duration), 3), x.verbatim)
        if k not in idx:
            raise ValueError(f"reference row {x.row} not found in the decodes")
        out[int(x.row)] = idx[k]
    return out


def classify(form: str, word: str | None, cp: dict[str, frozenset[str]]) -> str:
    if word is None:
        return "deleted"
    if word == form:
        return "same"
    return "counterpart" if word in cp.get(form, ()) else "other"


def baseline_sites(refs: pd.DataFrame, speakers: pd.DataFrame | None = None) -> pd.DataFrame:
    """Acoustic baseline of prereg §8 (amendment 01): non-agreement words of the ``verbatim``
    reference that end in the vowel sign ा (aː) or ी (iː), are not in the closed list and have
    at least two letters. Their "counterpart" is the same word with the final ा and ी swapped."""
    spk = (M.speakers() if speakers is None else speakers).set_index("speaker_id")
    forms = set(counterparts())
    rows = []
    for r in refs.itertuples():
        sp = str(r.sp_id)
        if sp not in spk.index:
            continue
        words = normalize_orthographic(M.strip_tags(r.verbatim), nukta="keep",
                                       digits="words").text.split()
        for i, w in enumerate(words):
            w = M.nfc(w)
            if w in forms or len(w) < 2 or w[-1] not in _SWAP:
                continue
            rows.append({"speaker": sp, "row": int(r.row), "word_index": i, "form": w})
    out = pd.DataFrame(rows, columns=["speaker", "row", "word_index", "form"])
    out["L1"] = out.speaker.map(spk.l1_iso)
    out["native"] = (out.L1 == NATIVE_L1).astype(int)
    out["typology"] = out.L1.map(gender_typology).where(out.native == 0, "native")
    out["G"] = ((out.native == 0) & (out.typology != "grammatical")).astype(int)
    out.insert(0, "site", [f"b{k:06d}" for k in range(len(out))])
    return out


_SWAP = {"\u093e": "\u0940", "\u0940": "\u093e"}  # ा <-> ी


def swap_counterparts(forms) -> dict[str, frozenset[str]]:
    return {f: frozenset({M.nfc(f[:-1] + _SWAP[f[-1]])}) for f in set(forms)}


def aligned_rows(site_df: pd.DataFrame, refs: pd.DataFrame, decodes_dir: Path,
                 systems=SYSTEMS, cp: dict[str, frozenset[str]] | None = None) -> pd.DataFrame:
    """One row per (site, source). Sources: the ``text`` reference (read from the first
    system's decode records) and each ASR hypothesis, aligned to the ``verbatim`` words."""
    from salproj.analysis.extract import read_decodes

    cp = counterparts() if cp is None else cp
    rows = []
    for k, system in enumerate(systems):
        recs = read_decodes(Path(decodes_dir) / f"{system}.jsonl.gz")
        r2r = row_to_record(refs, recs)
        sources = ((TEXT_SOURCE, "ref_text"), (system, "hyp")) if k == 0 else ((system, "hyp"),)
        for source, field in sources:
            cache: dict[int, object] = {}
            for s in site_df.itertuples():
                rec = r2r[int(s.row)]
                if int(s.row) not in cache:
                    ref = normalize_orthographic(M.strip_tags(rec["ref_verbatim"]), nukta="keep",
                                                 digits="words").text.split()
                    hyp = normalize_orthographic(rec[field] or "", nukta="keep",
                                                 digits="words").text.split()
                    cache[int(s.row)] = (ref, align(ref, hyp))
                ref, al = cache[int(s.row)]
                if M.nfc(ref[s.word_index]) != M.nfc(s.form):
                    raise ValueError(f"site {s.site}: word {ref[s.word_index]!r} != form "
                                     f"{s.form!r}")
                tok = al.tokens[s.word_index]
                hw = M.nfc(tok.hyp_words[0]) if tok.op in ("C", "S") and tok.hyp_words else None
                rows.append({"site": s.site, "source": source, "speaker": s.speaker, "L1": s.L1,
                             "typology": s.typology, "G": s.G, "form": s.form, "op": tok.op,
                             "word": hw or "", "cls": classify(M.nfc(s.form), hw, cp)})
    return pd.DataFrame(rows)


def summary(rows: pd.DataFrame, by=("source", "typology")) -> pd.DataFrame:
    """Counts and shares of each class per group (descriptive)."""
    by = list(by)
    n = rows.groupby(by + ["cls"]).size().unstack("cls", fill_value=0)
    n = n.reindex(columns=list(CLASSES), fill_value=0)
    out = n.copy()
    out["n"] = n.sum(axis=1)
    for c in CLASSES:
        out["share_" + c] = n[c] / out["n"]
        lo, hi = wilson(n[c], out["n"])
        out["ci_lo_" + c], out["ci_hi_" + c] = lo, hi
    return out.reset_index()


def wilson(k, n, z: float = 1.959963984540054):
    """95 % Wilson score interval (prereg §8, amendment 01)."""
    import numpy as np

    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


MODEL_SYSTEMS = ("whisper-large-v3", "lahaja-m3-ctc")


def model_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows of the exploratory model glmer(counterpart ~ G * system + (1 | speaker) +
    (1 | form)): non-native sites, the two systems of prereg §8; deleted sites count 0."""
    d = rows[rows.source.isin(MODEL_SYSTEMS) & (rows.typology != "native")]
    return pd.DataFrame({"counterpart": (d.cls == "counterpart").astype(int), "G": d.G,
                         "system": d.source, "speaker": d.speaker, "form": d.form,
                         "L1": d.L1, "site": d.site}).reset_index(drop=True)
