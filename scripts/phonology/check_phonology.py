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
    assert ph.contains_contrast(["tʃ", "aː"], "AFFRIC")
    assert not ph.contains_contrast(["k", "aː", "m"], "DENT_RETRO")
    assert ph.contains_contrast(["ʂ"], "SIB")
    r = g2p_word("घर")  # final schwa deleted
    assert ph.c_w(r.phones, r.flags, "BREATHY") == 1
    assert ph.c_w(r.phones, r.flags, "SCHWA") == 1
    r = g2p_word("ज़रा")
    assert ph.c_w(r.phones, r.flags, "Z") == 1 and ph.c_w(r.phones, r.flags, "AFFRIC") == 0


def check_predicates() -> None:
    segs = [ph.parse_segment(x) for x in ["p", "b", "t", "d", "k", "ɡ", "s"]]
    assert ph.lack_dental_retroflex(segs) == 1.0
    assert ph.lack_voicing(segs) == 0.0
    assert ph.lack_sibilant(segs) == 1.0
    assert ph.lack_affricate(segs + [ph.parse_segment("ts")]) == 0.5


def check_hindi() -> None:
    data = ROOT / "data" / "phoible"
    invs = ph.load_inventories(data / "phoible.csv", data / "InventoryID-Bibtex.csv",
                               ROOT / "prereg" / "inventories_nonphoible.csv")
    pred = ph.derive_predictions(invs, ph.load_overrides(ROOT / "prereg" / "overrides.csv"),
                                 ph.load_schwa_coding(ROOT / "prereg" / "schwa_coding.csv"))
    hin = pred[pred.l1_code == "hin"]
    assert (hin.lacks_contrast == 0).all()
    assert len(pred) == len(ph.LANGUAGES) * len(ph.CONTRASTS)


if __name__ == "__main__":
    check_parser()
    check_contrast_helper()
    check_predicates()
    check_hindi()
    print("all phonology checks passed")
