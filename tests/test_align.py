import itertools

import pytest

from salproj import hindi_phones as hp
from salproj.align import align, align_phones, concat_match, phone_distance, sub_cost


def test_sub_cost_properties():
    syms = sorted(hp.PHONES)
    for a, b in itertools.combinations(syms[:40], 2):
        c = sub_cost(a, b)
        assert 0 < c <= 1
        assert c == sub_cost(b, a)
    for s in syms:
        assert sub_cost(s, s) == 0


def test_sub_cost_is_feature_informed():
    assert sub_cost("ʈ", "t̪") < sub_cost("ʈ", "m")
    assert sub_cost("ʈ", "m") == 1.0
    assert sub_cost("pʰ", "p") < sub_cost("pʰ", "k")
    assert sub_cost("bʱ", "b") < sub_cost("bʱ", "s")
    assert sub_cost("iː", "ɪ") < sub_cost("iː", "uː")
    assert sub_cost("aː", "ãː") < 0.5
    assert sub_cost("j", "iː") < sub_cost("k", "iː")


def test_align_phones_ops():
    pairs = align_phones(["k", "aː", "m"], ["k", "aː", "m"])
    assert [p.op for p in pairs] == ["C", "C", "C"]
    pairs = align_phones(["ʈ", "aː", "l"], ["t̪", "aː", "l"])
    assert [p.op for p in pairs] == ["S", "C", "C"]
    assert pairs[0].cost == sub_cost("ʈ", "t̪")
    pairs = align_phones(["s", "k", "uː", "l"], ["ɪ", "s", "k", "uː", "l"])
    assert [p.op for p in pairs] == ["I", "C", "C", "C", "C"]
    pairs = align_phones(["p", "j", "aː", "r"], ["p", "aː", "r"])
    assert [p.op for p in pairs] == ["C", "D", "C", "C"]
    assert phone_distance(["aː"], ["aː"]) == 0


def test_word_alignment_basic_ops():
    al = align("राम घर गया", "राम घर गया")
    assert al.counts()["C"] == 3 and all(t.correct for t in al.tokens)
    al = align("राम घर गया", "राम गया")
    assert [t.op for t in al.tokens] == ["C", "D", "C"]
    al = align("राम गया", "राम जी गया")
    assert [t.op for t in al.ops] == ["C", "I", "C"]
    assert al.insertions[0].hyp_words == ("जी",)
    al = align("राम घर गया", "राम कल गया")
    assert [t.op for t in al.tokens] == ["C", "S", "C"]
    assert len(al.tokens) == 3


def test_split_by_string_concatenation():
    al = align("मेघालय में", "मेघा लय में")
    t = al.tokens[0]
    assert t.op == "SPLIT" and t.hyp_words == ("मेघा", "लय") and t.concat_match == "string"
    assert t.ref_phones == list(t.hyp_phones)
    assert al.tokens[1].op == "C"


def test_split_by_phone_concatenation():
    # हिन + दी has the phones of हिन्दी although the strings differ
    al = align("हिन्दी", "हिन दी")
    assert al.tokens[0].op == "SPLIT"
    assert al.tokens[0].concat_match == "phones"


def test_merge_and_phone_distribution():
    al = align("आज कल ठीक", "आजकल ठीक")
    ops = [t.op for t in al.tokens]
    assert ops == ["MERGE", "MERGE", "C"]
    a, b = al.tokens[0], al.tokens[1]
    assert a.group_ref_indices == (0, 1) and a.hyp_indices == b.hyp_indices == (0,)
    assert a.ref_phones == ["aː", "dʒ"] and b.ref_phones == ["k", "ə", "l"]


def test_fuzzy_split_and_disable():
    # one vowel differs inside a 1 -> 2 split
    assert concat_match(["मेघालय"], ["मेघा", "लाय"]) == "fuzzy"
    al = align("मेघालय", "मेघा लाय", split_tau=0)
    assert [t.op for t in al.ops] == ["S", "I"]
    al = align("मेघालय", "मेघा लाय")
    assert al.tokens[0].op == "SPLIT"


def test_unrelated_words_are_not_split():
    al = align("किताब", "घर पर")
    assert all(t.op != "SPLIT" for t in al.ops)
    assert al.counts() == {"C": 0, "S": 1, "D": 0, "I": 1, "SPLIT": 0, "MERGE": 0}


@pytest.mark.parametrize("ref,hyp", [("", "राम"), ("राम", ""), ("", "")])
def test_empty_sides(ref, hyp):
    al = align(ref, hyp)
    assert len(al.tokens) == len(ref.split())
    assert len(al.insertions) == len(hyp.split())
