"""W4 analysis package: lock, codings, extraction, row tables, decisions. Synthetic inputs only."""

import gzip
import json
import math

import pandas as pd
import pytest

from salproj.analysis import CONFIRMATORY, SYSTEMS
from salproj.analysis import meta as M
from salproj.analysis import provenance as P
from salproj.analysis.build import PassData, o1_rows, p1_rows, s1_rows
from salproj.analysis.collect import holm, is_specific
from salproj.analysis.extract import PASSES, process_utt, run_pass, std_excluded


# --- decode lock -----------------------------------------------------------------------------
def _write_decodes(d, recs_by_system):
    d.mkdir(parents=True, exist_ok=True)
    for s, recs in recs_by_system.items():
        with gzip.GzipFile(d / f"{s}.jsonl.gz", "wb", mtime=0) as gz:
            for r in recs:
                gz.write((json.dumps(r, ensure_ascii=False) + "\n").encode())


def _lock(d, extra=""):
    rows = [f"{s}.jsonl.gz,{P.sha256_file(d / f'{s}.jsonl.gz')}" for s in SYSTEMS]
    (d / "lock.csv").write_text("# SIMULATED test lock\n" + extra + "file,sha256\n"
                                + "\n".join(rows) + "\n")
    return d / "lock.csv"


def _rec(uid, sp, ref, hyp, verb=None, norm=None, scen="Read"):
    return {"utt_id": uid, "speaker_id": sp, "duration": 2.0, "scenario": scen,
            "ref_verbatim": verb or ref, "ref_normalized": norm or ref, "ref_text": ref, "hyp": hyp}


def test_lock_ok_and_mismatch(tmp_path):
    _write_decodes(tmp_path, {s: [_rec("u1", "1", "राम", "राम")] for s in SYSTEMS})
    lock = _lock(tmp_path)
    assert len(P.verify_decode_lock(tmp_path, lock)) == 4
    _write_decodes(tmp_path, {SYSTEMS[0]: [_rec("u1", "1", "राम", "श्याम")]})
    with pytest.raises(P.LockError, match="mismatch"):
        P.verify_decode_lock(tmp_path, lock)


def test_lock_missing_system_and_missing_file(tmp_path):
    _write_decodes(tmp_path, {s: [_rec("u1", "1", "राम", "राम")] for s in SYSTEMS})
    (tmp_path / "lock.csv").write_text(f"file,sha256\n{SYSTEMS[0]}.jsonl.gz,abc\n")
    with pytest.raises(P.LockError, match="does not list"):
        P.verify_decode_lock(tmp_path, tmp_path / "lock.csv")
    with pytest.raises(P.LockError, match="does not exist"):
        P.verify_decode_lock(tmp_path, tmp_path / "nolock.csv")


def test_registered_lock_absent_stops():
    # the real lock does not exist before W1 writes it
    if not P.DEFAULT_LOCK.exists():
        with pytest.raises(SystemExit):
            P.verify_decode_lock()


# --- codings -----------------------------------------------------------------------------------
def test_status_matches_prereg_matrix():
    # prereg §4 matrix: lack / have / tie counts per confirmatory contrast
    want = {"CORONAL_NE": (2, 16), "BREATHY": (5, 11), "VLEN": (8, 9)}
    for c, (nl, nh) in want.items():
        lm = M.l_map(c)
        assert sum(v == 1 for v in lm.values()) == nl
        assert sum(v == 0 for v in lm.values()) == nh
    assert "gom" not in M.l_map("VLEN")  # tie excluded
    assert M.l_map("VLEN", "status", "lack")["gom"] == 1.0
    assert M.l_map("VLEN", "graded")["gom"] == 0.5
    assert "hin" not in M.l_map("VLEN")


def test_mechanical_codings_drop_overrides():
    assert M.l_map("VLEN")["guj"] == 1.0  # override
    assert "guj" not in M.l_map("VLEN", "mech_primary")  # mechanical 0.5 = tie
    assert M.l_map("VLEN", "threshold_ge")["guj"] == 1.0
    st = M.status_table().set_index(["l1", "contrast"])
    assert st.at[("ben", "FLAP"), "dup_dropped"] == "tie"  # docs/phonology.md duplicate check


def test_regions_and_belt():
    spk = M.speakers()
    reg = M.l1_regions(spk)
    assert reg["asm"] == "Northeast" and reg["snd"] == "North" and reg["npi"] == "East"
    assert reg["urd"] == "South" and reg["hin"] == "Central"
    assert set(spk.loc[spk.belt == 1, "state"]) <= M.BELT_STATES


def test_english_flags_rule():
    words, flags = M.english_flags("मेरी फ़िल्म [Film] अच्छी [uhh] है")
    assert words == ["मेरी", "फ़िल्म", "अच्छी", "है"] and flags == [False, True, False, False]
    assert M.eng_for_text("मेरी फ़िल्म अच्छी है", "मेरी फ़िल्म [Film] अच्छी है", 4) == [0, 1, 0, 0]
    assert M.eng_for_text("a b", "a [B] c d", 2) == [0, 0]  # word counts differ


def test_logf_from_prereg_table():
    assert M.logf("अंकल") == pytest.approx(5.361292)
    assert math.isnan(M.logf("zzzz"))


# --- extraction --------------------------------------------------------------------------------
def test_std_pair_exclusion():
    assert std_excluded("वह घर गया", "वो घर गया") == {0}
    assert std_excluded("वह घर गया", "वह घर गया") == set()


def test_process_utt_exclusions_and_rows():
    spec = PASSES["primary"]
    u, toks, phones = process_utt(_rec("u", "1", "चाय पी ली", ""), spec)
    assert u["excl"] == "empty_hyp" and {t["excl"] for t in toks} == {"utt_empty_hyp"}
    u, toks, phones = process_utt(_rec("u", "1", "चाय", "a b c d"), spec)
    assert u["excl"] == "long_hyp"
    u, toks, phones = process_utt(_rec("u", "1", "चाय वह पी", "साय वो पी", verb="चाय वो पी"), spec)
    t = {x["word"]: x for x in toks}
    assert t["वह"]["excl"] == "std_pair"
    assert t["चाय"]["p1"] and t["चाय"]["err_phone"] == 1
    rows = [p for p in phones if p["tok"] == t["चाय"]["tok"]]
    assert [r["phone"] for r in rows] == ["tʃ", "aː", "j"]
    assert [r["y_no_single_vowel"] for r in rows] == [1, 0, 0]
    assert rows[0]["hyp"] == "s" and rows[0]["role_CORONAL_NE"] == "T"
    assert rows[0]["y_pairs"] == 1


def test_phone_table_ambiguous_rows_dropped_and_counted(tmp_path):
    # मम -> म : one of the two m is deleted, which one is ambiguous (y = None)
    recs = [_rec("u1", "6099600302192", "मामा घर", "मा घर"),
            _rec("u2", "6099600302192", "तारा घर", "टारा घर")]
    _write_decodes(tmp_path / "dec", {s: recs for s in SYSTEMS})
    run_pass(PASSES["primary"], tmp_path / "dec", tmp_path / "run" / "passes")
    pdx = PassData(tmp_path / "run", "primary", M.speakers())
    rows, extra = p1_rows(pdx, "PLACEBO_KM", M.l_map("CORONAL_NE"))
    assert extra["n_dropped_ambiguous"] >= 1
    assert rows.y.isin([0, 1]).all()
    rows, extra = p1_rows(pdx, "CORONAL_NE", M.l_map("CORONAL_NE"))
    assert ((rows["T"] == 1) & (rows.y == 1) & (rows.L == 1)).sum() == 1  # asm lacks CORONAL_NE
    o1, _ex, member = o1_rows(pdx, M.l1_profiles())
    assert "t̪" in member and "CORONAL_NE" in member["t̪"]
    assert o1.loc[o1.phone == "t̪", "X"].eq(1).all()  # asm lacks CORONAL_NE
    s1, _ = s1_rows(pdx, M.l_map("SCHWA_FINAL"))
    assert (s1["T"] == 0).all() and (s1.L == 0).all()  # vowel-final S tokens = C rows; asm has


# --- decisions ---------------------------------------------------------------------------------
def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)


def test_specific_rule():
    spec = pd.DataFrame({"target_set": ["X"] * 6,
                         "lack_assignment": ["X", "B", "C", "D", "E", "F"],
                         "S": [0.5, 0.1, 0.2, 0.3, 0.9, None]})
    assert is_specific(spec, "X") is True
    spec.loc[0, "S"] = 0.25
    assert is_specific(spec, "X") is False


def test_confirmatory_constant():
    assert CONFIRMATORY == ("CORONAL_NE", "BREATHY", "VLEN")
