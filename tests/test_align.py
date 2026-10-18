import itertools

import pytest

from salproj import hindi_phones as hp
from salproj.align import align, align_phones, concat_match, phone_distance, sub_cost
from salproj.g2p import phones_of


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


def test_fuzzy_match_is_a_diagnostic_not_an_op():
    # one vowel differs inside a 1 -> 2 split
    assert concat_match(["मेघालय"], ["मेघा", "लाय"]) == "fuzzy"
    al = align("मेघालय", "मेघा लाय")
    assert [t.op for t in al.ops] == ["S", "I"]
    assert al.tokens[0].fuzzy == ("split", (0, 1))
    assert align("मेघालय", "मेघा लाय", split_tau=0).tokens[0].fuzzy is None
    al = align("आज कल", "आजकाल")
    assert sorted(t.op for t in al.tokens) == ["D", "S"]
    assert al.tokens[0].fuzzy == ("merge", (0, 1)) == al.tokens[1].fuzzy


def test_fuzzy_never_beats_correct_plus_insertion():
    for ref, hyp in [("घर गया", "घर अ गया"), ("प्रधानमंत्री ने कहा", "प्रधानमंत्री कहा")]:
        al = align(ref, hyp)
        assert all(t.op in ("C", "D") for t in al.tokens)
        assert sum(t.err_string for t in al.tokens) == len(ref.split()) - len(al.hyp_words) + len(
            al.insertions
        )


def test_err_string_and_err_phone():
    al = align("गुरु घर दुःख", "गुरू घर दुख")
    assert [t.err_string for t in al.tokens] == [1, 0, 1]
    assert [t.err_phone for t in al.tokens] == [0, 0, 0]
    al = align("राम घर", "राम")
    assert al.tokens[1].err_phone == 1
    al = align("हिंदुस्तान", "हिंदु स्तान")
    assert al.tokens[0].op == "SPLIT" and al.tokens[0].err_string == 1
    assert al.tokens[0].err_phone == 0
    # nukta: phonological under keep, equal under strip_loan
    assert align("ज़रूर", "जरूर").tokens[0].err_phone == 1
    assert align("ज़रूर", "जरूर", nukta="strip_loan").tokens[0].err_phone == 0


def test_unit_cost_option():
    ref, hyp = list(phones_of("ट्रक")), list(phones_of("तक"))
    assert {(p.ref, p.hyp) for p in align_phones(ref, hyp) if p.op == "S"} == {("ʈ", "t̪")}
    unit = {(p.ref, p.hyp) for p in align_phones(ref, hyp, cost="unit") if p.op == "S"}
    assert unit == {("r", "t̪")}
    with pytest.raises(ValueError):
        align_phones(ref, hyp, cost="other")


def test_malformed_tokens_are_flagged_not_raised():
    al = align("राम घर गया", "कोी घर আমি")
    assert [t.op for t in al.tokens] == ["S", "C", "S"]
    assert al.tokens[0].hyp_malformed and al.tokens[2].hyp_malformed
    assert not al.tokens[1].hyp_malformed


def test_random_unicode_never_raises():
    import random

    rng = random.Random(20261018)
    pools = [
        (0x0900, 0x097F),  # Devanagari incl. stray signs
        (0x0980, 0x09FF),  # Bengali
        (0x0020, 0x007E),  # ASCII
        (0x00A0, 0x024F),  # Latin-1 / Latin Extended
        (0x2000, 0x206F),  # punctuation, zero-width
        (0x1F300, 0x1F5FF),  # symbols
    ]
    from salproj.tagger import tag_pair

    for _ in range(300):

        def rand_text():
            n = rng.randint(0, 12)
            out = []
            for _ in range(n):
                lo, hi = rng.choice(pools)
                out.append(chr(rng.randint(lo, hi)))
                if rng.random() < 0.2:
                    out.append(" ")
            return "".join(out)

        ref, hyp = rand_text(), rand_text()
        al, _ = tag_pair(ref, hyp)
        assert len(al.tokens) == len(al.ref_words)
        align(ref, hyp)  # raw (unnormalised) text must not raise either


def test_unrelated_words_are_not_split():
    al = align("किताब", "घर पर")
    assert all(t.op != "SPLIT" for t in al.ops)
    assert al.counts() == {"C": 0, "S": 1, "D": 0, "I": 1, "SPLIT": 0, "MERGE": 0}


@pytest.mark.parametrize("ref,hyp", [("", "राम"), ("राम", ""), ("", "")])
def test_empty_sides(ref, hyp):
    al = align(ref, hyp)
    assert len(al.tokens) == len(ref.split())
    assert len(al.insertions) == len(hyp.split())


def test_insertions_count_as_errors_in_ops():
    al = align("राम गया", "राम जी गया")
    (ins,) = al.insertions
    assert ins.err_string == 1 and ins.err_phone == 1
    assert sum(t.err_phone for t in al.ops) == 1
    assert sum(t.err_phone for t in al.tokens) == 0


def test_split_and_merge_err_phone_is_always_zero():
    for ref, hyp in [("हिंदुस्तान", "हिंदु स्तान"), ("आज कल", "आजकल"), ("हिन्दी", "हिन दी")]:
        al = align(ref, hyp)
        assert {t.op for t in al.tokens} <= {"SPLIT", "MERGE"}
        assert all(t.err_phone == 0 for t in al.tokens)


def test_fuzzy_cost_changes_only_the_window():
    a = align("मेघालय में", "मेघा लाय में")
    b = align("मेघालय में", "मेघा लाय में", fuzzy_cost="unit")
    assert [t.op for t in a.ops] == [t.op for t in b.ops]
    assert [t.err_phone for t in a.tokens] == [t.err_phone for t in b.tokens]
    assert a.cost == b.cost == "feature"
    with pytest.raises(ValueError):
        align("क", "ख", fuzzy_cost="other")
