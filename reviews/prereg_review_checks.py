"""Reference-only and inventory-only checks behind reviews/prereg_review.md.

Inputs: PHOIBLE 2.0 (data/phoible), prereg/*.csv, results/speakers.csv and the
LAHAJA reference columns `text`, `normalized`, `verbatim` (no audio).
It reads no ASR output and computes no error statistic. The only L1-split
output is the count of target tokens per L_s group (reference composition).

Usage (from the repository root):
  .venv/bin/python reviews/prereg_review_checks.py refstats    # C_w prevalence, length, loans
  .venv/bin/python reviews/prereg_review_checks.py sensitivity # L_s under other rules
  .venv/bin/python reviews/prereg_review_checks.py h3sites     # agreement sites in verbatim
  .venv/bin/python reviews/prereg_review_checks.py textverb    # text vs verbatim (slow, ~30 min)
"""

from __future__ import annotations

import collections
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from salproj import phonology as ph  # noqa: E402
from salproj.align import align  # noqa: E402
from salproj.g2p import G2PError, g2p_word  # noqa: E402
from salproj.normalize import normalize_orthographic  # noqa: E402

LAHAJA = ROOT / "data" / "lahaja" / "data"
PHOIBLE = ROOT / "data" / "phoible"
CONF = ["DENT_RETRO", "BREATHY", "SIB", "AFFRIC", "Z", "F", "FLAP", "VLEN", "NASAL", "SCHWA"]
EXCL = {"code_mixed", "latin_lexicon", "latin_rules", "numeral", "mixed_script"}


def provenance() -> None:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                         text=True).stdout.strip()
    print(f"# reviews/prereg_review_checks.py git_sha={sha} seed=none (deterministic)")


def read_refs(cols: list[str]) -> pd.DataFrame:
    files = sorted(LAHAJA.glob("test-*.parquet"))
    return pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in files])


def english_flags(normalized: str) -> tuple[list[str], list[bool]]:
    """Words of `normalized` (as in `text`) and whether each carries an English gloss."""
    words: list[str] = []
    flags: list[bool] = []
    for tok in normalized.split():
        if tok.startswith("["):
            if words and tok.strip("[]")[:1].isupper():  # [Film] = gloss; [uhh] = filler tag
                flags[-1] = True
            continue
        for w in tok.replace("-", " ").split():
            words.append(w)
            flags.append(False)
    return words, flags


def refstats() -> None:
    df = read_refs(["text", "normalized", "sp_id", "scenario"])
    spk = pd.read_csv(ROOT / "results" / "speakers.csv", dtype=str).set_index("speaker_id")
    pred = ph.read_commented_csv(ROOT / "prereg" / "predictions.csv")
    lack = {(r.l1_code, r.contrast): int(r.lacks_contrast) for r in pred.itertuples()}
    rows = []
    for r in df.itertuples():
        nt = normalize_orthographic(r.text, nukta="keep", digits="words").text.split()
        nwords, eflags = english_flags(r.normalized)
        eng_ok = len(nwords) == len(r.text.split()) == len(nt)
        l1 = spk.loc[r.sp_id, "l1_iso"]
        for k, w in enumerate(nt):
            if not re.fullmatch(r"[ऀ-ॿ]+", w):
                continue
            try:
                g = g2p_word(w)
            except G2PError:
                continue
            if g.flags & EXCL:
                continue
            d = {"w": w, "nph": len(g.phones), "l1": l1,
                 "eng": float(eflags[k]) if eng_ok else np.nan,
                 "has_sh": int(any(p in ("ʃ", "ʂ") for p in g.phones))}
            for c in CONF:
                d[c] = ph.c_w(g.phones, g.flags, c)
            rows.append(d)
    t = pd.DataFrame(rows)
    t["logf"] = np.log1p(t.w.map(t.w.value_counts()))
    print(f"eligible tokens {len(t)}, types {t.w.nunique()}")
    print("contrast share_C1 nph_C1 nph_C0 r(C,nph) r(C,logf_corpus) top10_share eng_C1 eng_C0")
    for c in CONF:
        c1, c0 = t[t[c] == 1], t[t[c] == 0]
        top = c1.w.value_counts().head(10).sum() / len(c1)
        print(f"{c} {t[c].mean():.3f} {c1.nph.mean():.2f} {c0.nph.mean():.2f} "
              f"{np.corrcoef(t[c], t.nph)[0, 1]:+.2f} {np.corrcoef(t[c], t.logf)[0, 1]:+.2f} "
              f"{top:.2f} {c1.eng.mean():.3f} {c0.eng.mean():.3f}")
    print("SIB C_w=1 tokens with ʃ/ʂ:", round(t[t.SIB == 1].has_sh.mean(), 3))
    for c in ["NASAL", "Z", "F", "FLAP", "SCHWA"]:
        top = t[t[c] == 1].w.value_counts().head(12)
        print(c, "top types:", " ".join(f"{w}:{n}" for w, n in top.items()))
    print("target tokens per L_s group (reference composition only):")
    for c in CONF:
        ls = t.l1.map(lambda x, c=c: lack.get((x, c), 0))
        a, b = t[(t[c] == 1) & (ls == 1)], t[(t[c] == 1) & (ls == 0)]
        print(f"{c} L_s=1 tokens {len(a)} types {a.w.nunique()} | L_s=0 tokens {len(b)} "
              f"types {b.w.nunique()} | types in both {len(set(a.w) & set(b.w))}")


def sensitivity() -> None:
    invs = ph.load_inventories(PHOIBLE / "phoible.csv", PHOIBLE / "InventoryID-Bibtex.csv",
                               ROOT / "prereg" / "inventories_nonphoible.csv")
    conf = CONF[:-1]

    def graded(v, c):
        return float(np.mean([ph.inventory_lack(ph.CONTRAST_BY_ID[c], i) for i in v]))

    base = {(lang, c): graded(v, c) for lang, v in invs.items() for c in conf}

    def flips(alt, thr=lambda g: g > 0.5):
        return [(lang, c, round(base[(lang, c)], 2), round(alt[(lang, c)], 2))
                for (lang, c) in base
                if lang != "hin" and int(base[(lang, c)] > 0.5) != int(thr(alt[(lang, c)]))]

    print("ties (graded == 0.5):", [k for k, g in base.items() if g == 0.5 and k[0] != "hin"])
    print("threshold >= 0.5 instead of > 0.5:", flips(base, lambda g: g >= 0.5))
    nonin = {"2162", "2624", "1148", "2437", "2508"}  # Dhaka Bengali, Pakistani Sindhi
    alt = {}
    for lang, v in invs.items():
        keep = [i for i in v if i.inventory_id not in nonin]
        for c in conf:
            alt[(lang, c)] = graded(keep if len(keep) >= 2 else v, c)
    print("drop non-Indian varieties (if >= 2 remain):", flips(alt))
    orig = ph._sibilants

    def sib_with_c_cedilla(segs):
        fr = [s for s in segs if s.kind == "fricative" and not s.voiced]
        return (any(s.base == "s" for s in fr),
                any(s.base in ("ʃ", "ɕ", "ʂ", "ç") for s in fr))

    ph._sibilants = sib_with_c_cedilla
    alt = {(lang, c): graded(v, c) for lang, v in invs.items() for c in conf}
    ph._sibilants = orig
    print("ç counted as ʃ: flips", flips(alt), "changed SIB graded:",
          {k[0]: (round(base[k], 2), round(alt[k], 2)) for k in base
           if k[1] == "SIB" and abs(alt[k] - base[k]) > 1e-9})
    with_c = [(lang, i.inventory_id) for lang, v in invs.items() for i in v
              if any(s.base == "ç" for s in i.segs)]
    print("inventories with 'ç':", with_c)
    df = ph.load_phoible(PHOIBLE / "phoible.csv")
    allo: dict[str, set[str]] = {}
    for r in df[df.Allophones.ne("") & df.Allophones.ne("NA")].itertuples():
        allo.setdefault(r.InventoryID, set()).update(r.Allophones.split())
    for c, phones in (("FLAP", {"ɽ"}), ("F", {"f", "ɸ"}), ("SIB", {"ʃ", "ɕ"})):
        hits = [(lang, i.inventory_id) for lang, v in invs.items() for i in v
                if allo.get(i.inventory_id, set()) & phones
                and ph.inventory_lack(ph.CONTRAST_BY_ID[c], i) > 0]
        print(f"{c}: inventories scored as lacking that list {sorted(phones)} as allophones:", hits)


def h3sites() -> None:
    forms = ("मेरा मेरे मेरी तेरा तेरे तेरी हमारा हमारे हमारी तुम्हारा तुम्हारे तुम्हारी अपना अपने "
             "अपनी उसका उसके उसकी इसका इसके इसकी उनका उनके उनकी इनका इनके इनकी किसका किसके "
             "किसकी का के की था थे थी रहा रहे रही गया गए गई गये गयी हुआ हुए हुई सकता सकते सकती "
             "वाला वाले वाली लगा लगे लगी").split()
    fs = set(forms)
    df = read_refs(["verbatim", "sp_id"])
    c: collections.Counter = collections.Counter()
    per: collections.Counter = collections.Counter()
    for r in df.itertuples():
        v = unicodedata.normalize("NFC", re.sub(r"\[[^\]]*\]", " ", r.verbatim))
        for w in re.findall(r"[ऀ-ॿ]+", v):
            if w in fs:
                c[w] += 1
                per[r.sp_id] += 1
    print("sites", sum(c.values()), "speakers", len(per), "min per speaker", min(per.values()),
          "capped at 25:", sum(min(25, x) for x in per.values()))
    print(c.most_common(12))


def textverb() -> None:
    """`text` vs `verbatim` (tags removed), nukta ignored, lenient G2P (align default)."""
    df = read_refs(["text", "verbatim"])
    ops: collections.Counter = collections.Counter()
    pairs: collections.Counter = collections.Counter()
    for r in df.itertuples():
        v = re.sub(r"\[[^\]]*\]", " ", r.verbatim)
        t = normalize_orthographic(r.text, nukta="strip_all", digits="words").text
        v = normalize_orthographic(v, nukta="strip_all", digits="words").text
        for tok in align(t, v).tokens:
            ops[tok.op] += 1
            if tok.op == "S":
                pairs[(tok.ref_word, " ".join(tok.hyp_words))] += 1
    n = sum(ops.values())
    print("text tokens", n, {k: round(x / n, 4) for k, x in ops.items()})
    print("top text -> verbatim substitutions:", pairs.most_common(25))


if __name__ == "__main__":
    provenance()
    {"refstats": refstats, "sensitivity": sensitivity, "h3sites": h3sites,
     "textverb": textverb}[sys.argv[1]]()
