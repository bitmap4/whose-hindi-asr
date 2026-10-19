"""H3 up to the annotation step (prereg §8): export, import, Cohen's kappa, tables.

Flow (no model is fitted here; H3a/H3b models need the final human labels):

1. ``export``: one CSV per annotator from the sampler's item file
   (``scripts/phonology/h3_sample_sites.py``): item id, the ``verbatim``
   sentence with the site word marked ``⟦…⟧``, the form, an empty ``label``.
   Rows are shuffled per annotator (seed 2026 + annotator number). The files
   hold no L1, speaker or ASR column (blind, §8).
2. ``kappa``: validates both label files (labels ``standard`` / ``non-standard``
   / ``cannot judge``; short codes s / n / c accepted), writes Cohen's kappa
   (3 labels; and 2 labels over items that neither annotator marked "cannot
   judge"), the confusion matrix, and ``disagreements.csv`` with an empty
   ``resolved`` column for the discussion.
3. ``resolve``: agreed labels + the resolved disagreements -> final labels;
   "cannot judge" is dropped. For the pilot: forms with > 50 % "cannot judge"
   (final pilot labels) are listed for removal before the main annotation.
4. ``tables``: H3a rows (site, speaker, L1, G, gender typology, form, nonstd)
   and H3b rows (site, system, aligned hypothesis word, r = counterpart) for
   ``whisper-large-v3`` and ``indicconformer-600m-ctc``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from salproj.align import align
from salproj.analysis import NATIVE_L1, PRIMARY_SYSTEM, SEED
from salproj.analysis import meta as M
from salproj.normalize import normalize_orthographic

LABELS = ("standard", "non-standard", "cannot judge")
_ALIASES = {"s": "standard", "standard": "standard", "std": "standard",
            "n": "non-standard", "non-standard": "non-standard", "nonstandard": "non-standard",
            "non standard": "non-standard", "ns": "non-standard",
            "c": "cannot judge", "cannot judge": "cannot judge", "cannot_judge": "cannot judge",
            "cj": "cannot judge"}
H3B_SYSTEMS = ("whisper-large-v3", PRIMARY_SYSTEM)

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


def norm_label(x) -> str | None:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return None
    return _ALIASES.get(str(x).strip().lower())


# ---------------------------------------------------------------------------
# export / import
# ---------------------------------------------------------------------------
def mark(sentence: str, idx: int) -> str:
    w = sentence.split()
    w[idx] = f"⟦{w[idx]}⟧"
    return " ".join(w)


def export(items_csv: Path, out_dir: Path, annotators=("A", "B"), seed: int = SEED) -> list[Path]:
    it = pd.read_csv(items_csv, dtype=str, keep_default_na=False)
    need = {"item", "sentence", "word_index", "form"}
    if not need <= set(it.columns) or set(it.columns) - need:
        raise ValueError(f"item file must have exactly {sorted(need)}, got {list(it.columns)}")
    it["sentence_marked"] = [mark(s, int(i)) for s, i in zip(it.sentence, it.word_index,
                                                             strict=True)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, a in enumerate(annotators):
        order = np.random.default_rng(seed + k + 1).permutation(len(it))
        df = it.iloc[order][["item", "sentence_marked", "form"]].assign(label="", note="")
        p = out_dir / f"{Path(items_csv).stem}_annotator_{a}.csv"
        df.to_csv(p, index=False)
        paths.append(p)
    (out_dir / "README_annotators.txt").write_text(
        "Label each marked word (⟦…⟧) from the sentence only: is its gender/number agreement "
        "standard Hindi?\nlabel = standard | non-standard | cannot judge (or s | n | c).\n"
        "Do not look up the speaker, the audio or any ASR output. Work alone.\n", encoding="utf-8")
    return paths


def read_labels(path: Path, items: pd.Series | None = None) -> pd.Series:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "item" not in df or "label" not in df:
        raise ValueError(f"{path}: need columns item, label")
    lab = df.label.map(norm_label)
    bad = df[lab.isna()]
    if len(bad):
        raise ValueError(f"{path}: {len(bad)} missing or invalid labels, e.g. "
                         f"{bad[['item', 'label']].head(5).to_dict('records')}")
    if df.item.duplicated().any():
        raise ValueError(f"{path}: duplicated items")
    s = pd.Series(lab.to_numpy(), index=df.item, name=Path(path).stem)
    if items is not None and set(s.index) != set(items):
        raise ValueError(f"{path}: item set differs from the item file")
    return s


def cohen_kappa(a: pd.Series, b: pd.Series, labels=LABELS) -> float:
    a, b = a.align(b, join="inner")
    n = len(a)
    if n == 0:
        return float("nan")
    po = float((a == b).mean())
    pe = sum(float((a == x).mean()) * float((b == x).mean()) for x in labels)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def kappa_report(a: pd.Series, b: pd.Series) -> dict:
    a, b = a.align(b, join="inner")
    both = (a != "cannot judge") & (b != "cannot judge")
    cm = pd.crosstab(a.rename("A"), b.rename("B")).reindex(index=LABELS, columns=LABELS,
                                                           fill_value=0)
    return {"n_items": len(a), "agreement": float((a == b).mean()),
            "kappa_3": cohen_kappa(a, b),
            "n_items_2": int(both.sum()),
            "kappa_2": cohen_kappa(a[both], b[both], LABELS[:2]),
            "confusion": cm.to_dict()}


def disagreements(a: pd.Series, b: pd.Series, items_csv: Path) -> pd.DataFrame:
    it = pd.read_csv(items_csv, dtype=str, keep_default_na=False).set_index("item")
    a, b = a.align(b, join="inner")
    d = a.index[a != b]
    return pd.DataFrame({"item": d, "sentence_marked": [mark(it.at[i, "sentence"],
                                                             int(it.at[i, "word_index"]))
                                                        for i in d],
                         "form": [it.at[i, "form"] for i in d], "label_A": a[d].to_numpy(),
                         "label_B": b[d].to_numpy(), "resolved": ""})


def resolve(a: pd.Series, b: pd.Series, resolved_csv: Path | None) -> pd.Series:
    a, b = a.align(b, join="inner")
    final = a.where(a == b)
    if (a != b).any():
        if resolved_csv is None:
            raise ValueError(f"{int((a != b).sum())} disagreements need a resolution file")
        r = pd.read_csv(resolved_csv, dtype=str, keep_default_na=False)
        lab = r.set_index("item").resolved.map(norm_label)
        missing = [i for i in final.index[final.isna()] if pd.isna(lab.get(i))]
        if missing:
            raise ValueError(f"unresolved items: {missing[:10]}")
        final = final.fillna(lab)
    return final.rename("label")


def pilot_drop_forms(final: pd.Series, items_csv: Path) -> pd.DataFrame:
    it = pd.read_csv(items_csv, dtype=str, keep_default_na=False).set_index("item")
    d = pd.DataFrame({"form": it.loc[final.index, "form"], "cj": final == "cannot judge"})
    g = d.groupby("form").cj.agg(["size", "mean"]).reset_index()
    g.columns = ["form", "n", "share_cannot_judge"]
    g["drop"] = g.share_cannot_judge > 0.5
    return g


# ---------------------------------------------------------------------------
# H3a / H3b tables
# ---------------------------------------------------------------------------
def gender_typology(l1: str) -> str:
    if l1 in M.H3_NO_GENDER:
        return "none"
    if l1 in M.H3_SEMANTIC:
        return "semantic"
    return "grammatical"


def h3a_rows(final: pd.Series, key_csv: Path, drop_forms=()) -> pd.DataFrame:
    key = pd.read_csv(key_csv, dtype=str, keep_default_na=False).set_index("item")
    spk = M.speakers().set_index("speaker_id")
    f = final[final != "cannot judge"]
    k = key.loc[f.index]
    out = pd.DataFrame({"item": f.index, "speaker": k.speaker.to_numpy(), "row": k.row.to_numpy(),
                        "word_index": k.word_index.astype(int).to_numpy(),
                        "form": k.form.to_numpy(), "nonstd": (f == "non-standard").astype(int)
                        .to_numpy()})
    out["L1"] = out.speaker.map(spk.l1_iso)
    out = out[(out.L1 != NATIVE_L1) & ~out.form.isin(drop_forms)]
    out["typology"] = out.L1.map(gender_typology)
    out["G"] = (out.typology != "grammatical").astype(int)
    return out.reset_index(drop=True)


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


def h3b_rows(h3a: pd.DataFrame, refs: pd.DataFrame, decodes_dir: Path,
             systems=H3B_SYSTEMS) -> pd.DataFrame:
    from salproj.analysis.extract import read_decodes

    cp = counterparts()
    rows = []
    for system in systems:
        recs = read_decodes(Path(decodes_dir) / f"{system}.jsonl.gz")
        r2r = row_to_record(refs, recs)
        cache: dict[int, object] = {}
        for s in h3a.itertuples():
            rec = r2r[int(s.row)]
            if int(s.row) not in cache:
                ref = normalize_orthographic(M.strip_tags(rec["ref_verbatim"]), nukta="keep",
                                             digits="words").text.split()
                hyp = normalize_orthographic(rec["hyp"] or "", nukta="keep",
                                             digits="words").text.split()
                cache[int(s.row)] = (ref, align(ref, hyp))
            ref, al = cache[int(s.row)]
            if M.nfc(ref[s.word_index]) != M.nfc(s.form):
                raise ValueError(f"site {s.item}: word {ref[s.word_index]!r} != form {s.form!r}")
            tok = al.tokens[s.word_index]
            hw = M.nfc(tok.hyp_words[0]) if tok.op in ("C", "S") and tok.hyp_words else None
            rows.append({"item": s.item, "system": system, "speaker": s.speaker, "L1": s.L1,
                         "G": s.G, "form": s.form, "nonstd": s.nonstd, "op": tok.op,
                         "hyp_word": hw or "",
                         "r": None if hw is None else int(hw in cp.get(M.nfc(s.form), ()))})
    return pd.DataFrame(rows)
