"""Listening-study tooling (O4). Synthetic inputs only."""

import numpy as np
import pandas as pd
import pytest

from salproj.analysis import listening as Ls


def test_option_sets_are_l1_blind():
    o = Ls.option_sets()
    assert o[("CORONAL_NE", "t̪")][0] == "t̪" and "ʈ" in o[("CORONAL_NE", "t̪")]
    assert o[("BREATHY", "bʱ")][0] == "bʱ" and "b" in o[("BREATHY", "bʱ")]
    # one option list per (contrast, target phone): nothing depends on the speaker
    assert all(len(v) == len(set(v)) for v in o.values())


def _key():
    return pd.DataFrame({"item": ["L0", "L1", "L2"], "contrast": ["CORONAL_NE"] * 3,
                         "phone": ["t̪", "t̪", "t̪"], "l1": ["asm", "tel", "asm"],
                         "filler": [0, 0, 1]})


def test_categorise_and_kappa():
    key = _key()
    a = pd.Series({"L0": "ʈ (ट)", "L1": "ʈ (ट)", "L2": "t̪ (त)"})
    c = Ls.categorise(a, key)
    assert c["L0"] == "predicted substitute"  # asm lacks CORONAL_NE, predicted t̪ -> ʈ
    assert c["L1"] == "predicted substitute"  # tel: union over lacking L1s (D1 rule)
    assert c["L2"] == "standard"
    assert Ls.kappa(a, a) == pytest.approx(1.0)
    b = pd.Series({"L0": "other", "L1": "ʈ (ट)", "L2": "cannot tell"})
    rep = Ls.kappa_report(a, b, key)
    assert rep["n_items"] == 3 and rep["agreement_option"] == pytest.approx(1 / 3)


def test_read_answers_closed_set(tmp_path):
    items = pd.DataFrame({"item": ["L0"], "options": ["t̪ (त) | ʈ (ट) | other | cannot tell"]})
    p = tmp_path / "a.csv"
    pd.DataFrame({"item": ["L0"], "answer": ["maybe"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="closed set"):
        Ls.read_answers(p, items)
    pd.DataFrame({"item": ["L0"], "answer": ["ʈ (ट)"]}).to_csv(p, index=False)
    assert Ls.read_answers(p, items)["L0"] == "ʈ (ट)"


def test_context_window_and_clips(tmp_path):
    tim = pd.DataFrame({"utt_id": ["u"] * 3, "word_index": [0, 1, 2],
                        "start": [0.1, 0.5, 1.0], "end": [0.4, 0.9, 1.5]})
    assert Ls.context_window(tim, 1, 2.0) == pytest.approx((0.05, 1.55))
    assert Ls.context_window(tim, 0, 2.0) == pytest.approx((0.05, 0.95))
    assert Ls.context_window(tim, -1, 2.0) is None
    key = pd.DataFrame({"item": ["L7"], "utt_id": ["u"], "v_index": [1]})
    x = np.zeros(32000, dtype=np.float32)
    log = Ls.export_clips(key, tim, {"u": (x, 16000)}, tmp_path)
    assert bool(log.context_clip[0])
    y, sr = Ls.read_wav_bytes((tmp_path / "L7_context.wav").read_bytes())
    assert sr == 16000 and len(y) == int(1.55 * 16000) - int(0.05 * 16000)
    assert (tmp_path / "L7_utt.wav").exists()
