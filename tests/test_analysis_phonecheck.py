"""Automatic phone check tooling (W5). Synthetic inputs only."""

import numpy as np
import pandas as pd
import pytest

from salproj.analysis import phonecheck as Pc


def _key():
    return pd.DataFrame({"item": ["L0", "L1", "L2"], "contrast": ["CORONAL_NE"] * 3,
                         "phone": ["t̪", "t̪", "t̪"], "l1": ["asm", "tel", "asm"],
                         "filler": [0, 0, 1]})


def test_categorise():
    key = _key()
    c = Pc.categorise(pd.Series({"L0": "ʈ", "L1": "ʈ", "L2": "t̪", "L3": ""}),
                      pd.concat([key, key.iloc[[0]].assign(item="L3")]))
    assert c["L0"] == "predicted substitute"  # asm lacks CORONAL_NE, predicted t̪ -> ʈ
    assert c["L1"] == "predicted substitute"  # tel: union over lacking L1s (D1 rule)
    assert c["L2"] == "standard"
    assert c["L3"] == "deleted"


def test_context_window_and_segments(tmp_path):
    tim = pd.DataFrame({"utt_id": ["u"] * 3, "word_index": [0, 1, 2],
                        "start": [0.1, 0.5, 1.0], "end": [0.4, 0.9, 1.5]})
    assert Pc.context_window(tim, 1, 2.0) == pytest.approx((0.05, 1.55))
    assert Pc.context_window(tim, 0, 2.0) == pytest.approx((0.05, 0.95))
    assert Pc.context_window(tim, -1, 2.0) is None
    key = pd.DataFrame({"item": ["L7"], "utt_id": ["u"], "v_index": [1]})
    x = np.zeros(32000, dtype=np.float32)
    log = Pc.export_segments(key, tim, {"u": (x, 16000)}, tmp_path)
    assert bool(log.context_segment[0])
    y, sr = Pc.read_wav_bytes((tmp_path / "L7_context.wav").read_bytes())
    assert sr == 16000 and len(y) == int(1.55 * 16000) - int(0.05 * 16000)
    assert (tmp_path / "L7_utt.wav").exists()
