"""H3 site tables and the decode simulator. Synthetic inputs only."""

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
        sim = Simulator(refs, spk, scen, 1, "lahaja-m3-ctc")
        out = [sim._sub_word("तालाब", sp, l1) for _ in range(400)]
        return np.mean([w.startswith("ट") for w in out])

    assert share("planted", asm, "asm") > share("null", asm, "asm") + 0.15
    assert abs(share("planted", tel, "tel") - share("null", tel, "tel")) < 0.15


def test_sites_and_aligned_rows(tmp_path):
    import gzip
    import json

    from salproj.analysis import SYSTEMS

    refs = pd.DataFrame({"row": [0, 1], "sp_id": ["1", "2"], "fname": ["a", "b"],
                         "duration": [1.0, 1.0], "verbatim": ["मेरा घर [uhh] बड़ा है", "वह गया"]})
    spk = pd.DataFrame({"speaker_id": ["1", "2"], "l1_iso": ["asm", "hin"]})
    st = h3.sites(refs, spk)
    assert list(st.form) == [M.nfc("मेरा"), M.nfc("गया")]
    assert list(st.typology) == ["none", "native"] and list(st.G) == [1, 0]
    texts = {0: "मेरा घर बड़ा है", 1: "वह गई"}
    hyps = {0: "मेरी घर बड़ा है", 1: "वह"}
    for s in SYSTEMS:
        with gzip.GzipFile(tmp_path / f"{s}.jsonl.gz", "wb", mtime=0) as gz:
            for r in refs.itertuples():
                rec = {"utt_id": f"sim{r.row:05d}", "speaker_id": r.sp_id, "duration": 1.0,
                       "scenario": "Read", "ref_verbatim": r.verbatim, "ref_normalized": "",
                       "ref_text": texts[r.row], "hyp": hyps[r.row]}
                gz.write((json.dumps(rec, ensure_ascii=False) + "\n").encode())
    rows = h3.aligned_rows(st, refs, tmp_path).set_index(["site", "source"])
    assert len(rows) == 2 * (len(SYSTEMS) + 1)
    assert rows.loc[("s00000", "whisper-large-v3"), "cls"] == "counterpart"
    assert rows.loc[("s00001", "whisper-large-v3"), "cls"] == "deleted"
    assert rows.loc[("s00000", h3.TEXT_SOURCE), "cls"] == "same"
    assert rows.loc[("s00001", h3.TEXT_SOURCE), "cls"] == "counterpart"
    summ = h3.summary(rows.reset_index()).set_index(["source", "typology"])
    assert summ.loc[("whisper-large-v3", "none"), "share_counterpart"] == 1.0


def test_h3_baseline_and_wilson():
    refs = pd.DataFrame({"row": [0], "sp_id": [M.speakers().speaker_id.iloc[0]],
                         "verbatim": ["लड़का मेरा घर अच्छी [uhh] है"]})
    b = h3.baseline_sites(refs)
    assert list(b.form) == [M.nfc("लड़का"), M.nfc("अच्छी")]  # मेरा is a closed-list site
    cp = h3.swap_counterparts(b.form)
    assert cp[M.nfc("लड़का")] == {M.nfc("लड़की")}
    lo, hi = h3.wilson([5], [10])
    assert lo[0] == pytest.approx(0.2366, abs=1e-4) and hi[0] == pytest.approx(0.7634, abs=1e-4)
