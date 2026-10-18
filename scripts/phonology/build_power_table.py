"""Reference-only tables for the P1 power simulation (prereg §6.3). No ASR output is read.

Inputs: data/derived/lahaja_refs.parquet (extract_refs.py), results/speakers.csv,
prereg/predictions.csv, prereg/standardisation_pairs.csv.
Outputs (in the output directory, default data/derived/power/):
  tokens.csv.gz   one row per eligible reference token of a non-native speaker
  phones.csv.gz   one row per (token, candidate contrast, phone) with role T or C
  status.csv      L1 x candidate contrast status (lack / have / tie)

Eligibility follows prereg §9 on the reference side. The standardisation-pair exclusion is
approximated here (a token is dropped if its `text` word is a listed pair's text word and the
listed verbatim form occurs in the same utterance's `verbatim`), because the exact rule needs a
word alignment of every utterance; the analysis uses the exact rule.

Usage: python scripts/phonology/build_power_table.py [out_dir]
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj import phonology as ph
from salproj.g2p import G2PError, g2p_word
from salproj.normalize import normalize_orthographic

EXCL_FLAGS = {"code_mixed", "latin_lexicon", "latin_rules", "numeral", "mixed_script",
              "malformed"}
DEVANAGARI = re.compile(r"[ऀ-ॿ]+")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "derived" / "power"
    out.mkdir(parents=True, exist_ok=True)
    refs = pd.read_parquet(ROOT / "data" / "derived" / "lahaja_refs.parquet")
    spk = pd.read_csv(ROOT / "results" / "speakers.csv", dtype=str).set_index("speaker_id")
    pred = ph.read_commented_csv(ROOT / "prereg" / "predictions.csv")
    std = ph.read_commented_csv(ROOT / "prereg" / "standardisation_pairs.csv")
    std_pairs = {(nfc(a), nfc(b)) for a, b in zip(std.text_word, std.verbatim_word)}
    std_text = {a for a, _ in std_pairs}
    cands = list(ph.CANDIDATES)

    tok_rows, ph_rows = [], []
    n_std = n_inel = 0
    g2p_cache: dict[str, object] = {}
    role_cache: dict[str, tuple] = {}
    tid = 0
    for r in refs.itertuples():
        l1 = spk.loc[r.sp_id, "l1_iso"]
        if l1 == "hin":
            continue
        verb = set(normalize_orthographic(re.sub(r"\[[^\]]*\]", " ", r.verbatim),
                                          nukta="strip_all", digits="words").text.split())
        words = normalize_orthographic(r.text, nukta="keep", digits="words").text.split()
        for w in words:
            if not DEVANAGARI.fullmatch(w):
                n_inel += 1
                continue
            wn = nfc(w)
            stripped = nfc(normalize_orthographic(w, nukta="strip_all").text)
            if stripped in std_text and any((stripped, v) in std_pairs for v in verb) \
                    and stripped not in verb:
                n_std += 1
                continue
            if w not in g2p_cache:
                try:
                    g2p_cache[w] = g2p_word(w)
                except G2PError:
                    g2p_cache[w] = None
            g = g2p_cache[w]
            if g is None or set(g.flags) & EXCL_FLAGS or not g.phones:
                n_inel += 1
                continue
            if w not in role_cache:
                phones = list(g.phones)
                pos = ph.positions(len(phones))
                mcl = ph.manner_classes(phones)
                rows_w = [(c, role, pos[j], mcl[j] or "vowel", phones[j])
                          for c in cands if ph.CONTRAST_BY_ID[c].domain != "word"
                          for j, role in enumerate(ph.phone_roles(phones, c, w)) if role]
                role_cache[w] = (len(phones), ph.token_role(w, phones) or "", rows_w)
            nph, srole, rows_w = role_cache[w]
            tok_rows.append({"tok": tid, "row": r.row, "speaker": r.sp_id, "l1": l1,
                             "scen": r.scenario, "word": wn, "nph": nph, "schwa_role": srole})
            ph_rows += [(tid, *x) for x in rows_w]
            tid += 1
    toks = pd.DataFrame(tok_rows)
    toks["logf"] = np.log1p(toks.word.map(toks.word.value_counts()))
    toks.to_csv(out / "tokens.csv.gz", index=False)
    pd.DataFrame(ph_rows, columns=["tok", "contrast", "role", "pos", "mclass", "phone"]) \
        .to_csv(out / "phones.csv.gz", index=False)
    st = pred[pred.contrast.isin(cands)][["l1_code", "contrast", "status"]]
    st.to_csv(out / "status.csv", index=False)
    print(f"tokens {len(toks)} (non-native, eligible); excluded: standardisation {n_std}, "
          f"other {n_inel}; phone rows {len(ph_rows)}")


if __name__ == "__main__":
    main()
