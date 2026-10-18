"""Self-checks for salproj.phonology (run: uv run python scripts/phonology/check_phonology.py).

Kept here because tests/ is outside workstream W2's paths; these can move to
tests/test_phonology.py unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj import phonology as ph


def check_parser() -> None:
    p = ph.parse_segment
    assert p("b̤").breathy and p("bʱ").breathy and p("bʰ").breathy and p("bɦ").breathy
    assert p("t̪ʰ").asp and not p("t̪ʰ").breathy and p("t̪ʰ").place == "den"
    assert p("t").place == "alv" and p("ʈ").place == "ret" and p("t̻").place == "den"
    assert p("t̠ʃ").kind == "affricate" and p("t̠ʃ").place == "pal"
    assert p("cç").place == "pal" and p("ts").place == "alv"
    assert p("ãː").nasalized and p("ãː").long and p("ãː").kind == "vowel"
    assert p("ai").kind == "diph" and p("˥˦").kind == "tone"
    assert p("β̞").kind == "approx" and p("ɽ̤").kind == "rhotic"


def check_contrast_helper() -> None:
    from salproj.g2p import g2p_word

    assert ph.contains_contrast(["ɡʱ", "ə", "r"], "BREATHY")
    assert ph.contains_contrast(["tʃ", "aː"], "CORONAL_NE")
    assert not ph.contains_contrast(["k", "aː", "m"], "CORONAL_NE")
    assert ph.contains_contrast(["ʃ"], "SIB_SH") and not ph.contains_contrast(["s"], "SIB_SH")
    # roles: target, comparison, excluded partner
    assert ph.phone_roles(["s", "ʃ", "k", "aː"], "SIB_SH") == [None, "T", "C", None]
    # VLEN: word-final high vowel is not a row
    assert ph.phone_roles(["d̪", "ɪ", "n", "iː"], "VLEN") == [None, "T", None, None]
    # NASAL_LEX: है/हैं and inflectional endings are not targets
    assert ph.phone_roles(["ɦ", "ɛ̃ː"], "NASAL_LEX", "हैं") == [None, None]
    r = g2p_word("घर")  # ends in r (sonorant): not a SCHWA_FINAL target
    assert ph.c_w(r.phones, r.flags, "BREATHY") == 1
    assert ph.token_role("घर", r.phones) is None
    r = g2p_word("बात")
    assert ph.c_w(r.phones, r.flags, "SCHWA_FINAL", "बात") == 1
    r = g2p_word("राजा")
    assert ph.token_role("राजा", r.phones) == "C"
    r = g2p_word("ज़रा")
    assert ph.c_w(r.phones, r.flags, "Z") == 1 and ph.c_w(r.phones, r.flags, "CORONAL_NE") == 0


def check_predicates() -> None:
    segs = [ph.parse_segment(x) for x in ["p", "b", "t", "d", "k", "ɡ", "s"]]
    assert ph.lack_dental_retroflex(segs) == 1.0
    assert ph.lack_voicing(segs) == 0.0
    assert ph.lack_sib_sh(segs) == 1.0
    assert ph.lack_affricate(segs + [ph.parse_segment("ts")]) == 0.5
    # review F-M2: RA/SPA write श as ç; it counts as the non-anterior sibilant
    assert ph.lack_sib_sh(segs + [ph.parse_segment("ç")]) == 0.0
    assert ph.coarse(ph.parse_segment("ç")) == "ʃ"
    assert ph.status(0.5) == "tie" and ph.status(0.51) == "lack" and ph.status(0.49) == "have"
    # round-2 review R2-6: a nasalised flap is not [ɽ]
    assert ph.lack_flap([ph.parse_segment("ɽ̃")]) == 1.0 and ph.lack_flap([ph.parse_segment("ɽ")]) == 0.0


def check_hindi() -> None:
    data = ROOT / "data" / "phoible"
    invs = ph.load_inventories(data / "phoible.csv", data / "InventoryID-Bibtex.csv",
                               ROOT / "prereg" / "inventories_nonphoible.csv")
    pred = ph.derive_predictions(invs, ph.load_overrides(ROOT / "prereg" / "overrides.csv"),
                                 ph.load_schwa_coding(ROOT / "prereg" / "schwa_coding.csv"))
    hin = pred[pred.l1_code == "hin"]
    assert (hin.status == "have").all()
    assert len(pred) == len(ph.LANGUAGES) * len(ph.CONTRASTS)
    # FLAP uses allophones: PHOIBLE 2204 (Nepali) lists [ɽ] as an allophone of /ɖ/
    npi = next(i for i in invs["npi"] if i.inventory_id == "2204")
    assert ph.inventory_lack(ph.CONTRAST_BY_ID["FLAP"], npi) == 0.0


if __name__ == "__main__":
    check_parser()
    check_contrast_helper()
    check_predicates()
    check_hindi()
    print("all phonology checks passed")
