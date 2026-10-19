"""H3 annotation tooling and the decode simulator. Synthetic inputs only."""

import numpy as np
import pandas as pd
import pytest

from salproj.analysis import h3
from salproj.analysis import meta as M
from salproj.analysis.simulate import PRED, Simulator, unit_targets, units


# --- H3 ------------------------------------------------------------------------------------------
def test_counterparts():
    cp = h3.counterparts()
    assert cp[M.nfc("मेरा")] == {M.nfc("मेरी")}
    assert cp[M.nfc("की")] == {M.nfc("का"), M.nfc("के")}
    assert M.nfc("गई") in cp[M.nfc("गया")]  # गयी normalises to गई


def test_kappa_values():
    a = pd.Series(["standard", "non-standard", "standard", "cannot judge"], index=list("wxyz"))
    assert h3.cohen_kappa(a, a) == pytest.approx(1.0)
    b = pd.Series(["non-standard", "standard", "non-standard", "standard"], index=list("wxyz"))
    assert h3.cohen_kappa(a, b) < 0
    rep = h3.kappa_report(a, a)
    assert rep["agreement"] == 1.0 and rep["n_items_2"] == 3


def test_export_import_resolve(tmp_path):
    items = pd.DataFrame({"item": ["m0", "m1", "m2"], "sentence": ["मेरा घर", "मेरी घर", "का"],
                          "word_index": ["0", "0", "0"], "form": ["मेरा", "मेरी", "का"]})
    ip = tmp_path / "items.csv"
    items.to_csv(ip, index=False)
    pa, pb = h3.export(ip, tmp_path / "ann")
    da = pd.read_csv(pa, dtype=str, keep_default_na=False)
    assert set(da.columns) == {"item", "sentence_marked", "form", "label", "note"}
    assert "⟦मेरा⟧" in " ".join(da.sentence_marked)
    da["label"] = da.item.map({"m0": "s", "m1": "n", "m2": "c"})
    da.to_csv(pa, index=False)
    db = da.copy()
    db.loc[db.item == "m1", "label"] = "standard"
    db.to_csv(pb, index=False)
    la, lb = h3.read_labels(pa, items.item), h3.read_labels(pb, items.item)
    dis = h3.disagreements(la, lb, ip)
    assert list(dis.item) == ["m1"]
    with pytest.raises(ValueError, match="resolution"):
        h3.resolve(la, lb, None)
    dis["resolved"] = "non-standard"
    rp = tmp_path / "res.csv"
    dis.to_csv(rp, index=False)
    final = h3.resolve(la, lb, rp)
    assert final["m1"] == "non-standard" and final["m2"] == "cannot judge"
    drop = h3.pilot_drop_forms(final, ip).set_index("form")
    assert bool(drop.at["का", "drop"]) and not bool(drop.at["मेरा", "drop"])


def test_invalid_label_rejected(tmp_path):
    p = tmp_path / "a.csv"
    pd.DataFrame({"item": ["m0"], "label": ["maybe"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="invalid"):
        h3.read_labels(p)


def test_gender_typology():
    assert h3.gender_typology("asm") == "none"
    assert h3.gender_typology("tam") == "semantic"
    assert h3.gender_typology("npi") == "grammatical"  # stays in the comparison group (§8)


# --- simulator ----------------------------------------------------------------------------------
def test_units_and_targets():
    us = units("चिड़िया")
    assert [u[0] for u in us] == ["च", "ि", "ड़", "ि", "य", "ा"]
    assert unit_targets(us, 0) == ["CORONAL_NE"]
    assert unit_targets(us, 1) == ["VLEN"]
    assert unit_targets(us, 2) == []  # flap, not a CORONAL_NE target
    assert PRED["BREATHY"]["भ"] == "ब"


def test_simulator_planted_vs_null_rates():
    spk = M.speakers()
    refs = pd.DataFrame({"row": [0], "text": ["त"], "duration": [1.0]})
    asm = spk[spk.l1_iso == "asm"].speaker_id.iloc[0]
    tel = spk[spk.l1_iso == "tel"].speaker_id.iloc[0]

    def share(scen, sp, l1):
        sim = Simulator(refs, spk, scen, 1, "indicconformer-600m-ctc")
        out = [sim._sub_word("तालाब", sp, l1) for _ in range(400)]
        return np.mean([w.startswith("ट") for w in out])

    assert share("planted", asm, "asm") > share("null", asm, "asm") + 0.15
    assert abs(share("planted", tel, "tel") - share("null", tel, "tel")) < 0.15


def test_h3b_rows_counterpart(tmp_path):
    import gzip
    import json

    from salproj.analysis import SYSTEMS

    refs = pd.DataFrame({"row": [0, 1], "sp_id": ["1", "2"], "fname": ["a", "b"],
                         "duration": [1.0, 1.0], "verbatim": ["मेरा घर [uhh] बड़ा है", "वह गया"]})
    hyps = {0: "मेरी घर बड़ा है", 1: "वह"}
    for s in SYSTEMS:
        with gzip.GzipFile(tmp_path / f"{s}.jsonl.gz", "wb", mtime=0) as gz:
            for r in refs.itertuples():
                rec = {"utt_id": f"sim{r.row:05d}", "speaker_id": r.sp_id, "duration": 1.0,
                       "scenario": "Read", "ref_verbatim": r.verbatim, "ref_normalized": "",
                       "ref_text": "", "hyp": hyps[r.row]}
                gz.write((json.dumps(rec, ensure_ascii=False) + "\n").encode())
    a3 = pd.DataFrame({"item": ["m0", "m1"], "speaker": ["1", "2"], "row": [0, 1],
                       "word_index": [0, 1], "form": ["मेरा", "गया"], "nonstd": [1, 1],
                       "L1": ["asm", "tel"], "G": [1, 1]})
    b3 = h3.h3b_rows(a3, refs, tmp_path).set_index(["item", "system"])
    assert b3.loc[("m0", "whisper-large-v3"), "r"] == 1
    assert b3.loc[("m1", "whisper-large-v3"), "op"] == "D"
    assert pd.isna(b3.loc[("m1", "whisper-large-v3"), "r"])
