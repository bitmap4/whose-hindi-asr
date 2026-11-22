"""Phone-level outcome API (prereg §5.1, §5.2, §5.2.1). Synthetic inputs only."""

import itertools
import random

import pytest

from salproj import hindi_phones as hp
from salproj.align import (
    align,
    coopt_final_epenthesis,
    coopt_final_vowel_insertion,
    coopt_phone_status,
)
from salproj.g2p import phones_of
from salproj.outcomes import (
    hyp_words_for_outcome,
    p1_eligible,
    phone_rows,
    schwa_final_outcome,
    token_phone_status,
)


def ph(s):
    return [hp.canon(x) for x in s.split()]


# --- coopt_phone_status ------------------------------------------------------
def test_unambiguous_substitution_and_match():
    st = coopt_phone_status(ph("tʃ aː j"), ph("s aː j"))
    assert [s.y for s in st] == [1, 0, 0]
    assert st[0].outcomes == frozenset({"s"}) and st[0].hyp == "s"
    assert st[1].hyp is None


def test_deletion():
    st = coopt_phone_status(ph("ɡʱ ə r"), ph("ɡʱ ə"))
    assert [s.y for s in st] == [0, 0, 1]
    assert st[2].deleted is True and st[2].hyp is None


def test_changed_in_every_alignment_but_fate_differs():
    # ट्रक -> तक: ʈ and r are both changed in every co-optimal alignment,
    # but which one becomes t̪ and which one is deleted is not determined.
    st = coopt_phone_status(phones_of("ट्रक"), phones_of("तक"))
    assert [s.y for s in st[:2]] == [1, 1]
    assert st[0].outcomes == frozenset({"t̪", None}) and st[0].hyp is None
    assert st[0].deleted is None


def test_ambiguous_rows():
    # one of two identical phones is deleted: which one is undetermined
    st = coopt_phone_status(ph("m ə m"), ph("m"))
    assert [s.y for s in st] == [None, 1, None]
    assert all(s.ambiguous for s in (st[0], st[2]))


def test_empty_sides():
    assert [s.y for s in coopt_phone_status(ph("k aː"), [])] == [1, 1]
    assert coopt_phone_status([], ph("k")) == []


def _all_optimal_alignments(ref, hyp):
    """Brute force: every unit-cost optimal alignment as a tuple of (i, j|None) for ref phones."""
    n, m = len(ref), len(hyp)
    best, paths = None, []

    def rec(i, j, cost, acc):
        nonlocal best
        if best is not None and cost > best:
            return
        if i == n and j == m:
            if best is None or cost < best:
                best, paths[:] = cost, []
            paths.append(tuple(acc))
            return
        if i < n and j < m:
            rec(i + 1, j + 1, cost + (ref[i] != hyp[j]), [*acc, (i, j)])
        if i < n:
            rec(i + 1, j, cost + 1, [*acc, (i, None)])
        if j < m:
            rec(i, j + 1, cost + 1, acc)

    rec(0, 0, 0, [])
    return [p for p in set(paths)]


def test_matches_brute_force_enumeration():
    rng = random.Random(2026)
    alphabet = ph("k ə t̪ aː")
    for _ in range(300):
        ref = [rng.choice(alphabet) for _ in range(rng.randint(0, 5))]
        hyp = [rng.choice(alphabet) for _ in range(rng.randint(0, 5))]
        paths = _all_optimal_alignments(ref, hyp)
        st = coopt_phone_status(ref, hyp)
        for i in range(len(ref)):
            fates = {hyp[j] if j is not None else None for p in paths for (k, j) in p if k == i}
            assert st[i].outcomes == frozenset(fates), (ref, hyp, i)
            changed = [
                all(
                    f != ref[i]
                    for f in [hyp[j] if j is not None else None for (k, j) in p if k == i]
                )
                for p in paths
            ]
            expect = 1 if all(changed) else 0 if not any(changed) else None
            assert st[i].y == expect, (ref, hyp, i)


# --- final vowel insertion (SCHWA_FINAL) --------------------------------------
def test_final_vowel_insertion():
    assert coopt_final_vowel_insertion(phones_of("बस"), phones_of("बसु")) == 1
    assert coopt_final_vowel_insertion(phones_of("बस"), phones_of("बाद")) == 0
    # the last reference ə can match either hypothesis ə: ambiguous
    assert coopt_final_vowel_insertion(ph("k ə"), ph("k ə ə")) is None
    # inserted consonant after the last phone is not a vowel insertion
    assert coopt_final_vowel_insertion(ph("k ə"), ph("k ə t̪")) == 0


def test_schwa_final_outcome():
    al = align("बस किताब घर", "बसु किताबो घर")
    s, k, _ = al.tokens
    assert schwa_final_outcome(al, s) == 1
    assert schwa_final_outcome(al, k) == 1
    al = align("बस", "बात")
    assert schwa_final_outcome(al, al.tokens[0]) == 0
    # two phones inserted after the last reference phone: not epenthesis, not 0
    al = align("बस", "बसुन")
    assert schwa_final_outcome(al, al.tokens[0]) is None
    for ref, hyp in [("आज कल", "आजकल"), ("हिंदुस्तान", "हिंदु स्तान")]:
        al = align(ref, hyp)
        with pytest.raises(ValueError):  # exact SPLIT/MERGE are never SCHWA_FINAL rows
            schwa_final_outcome(al, al.tokens[0])


def test_final_epenthesis():
    assert coopt_final_epenthesis(phones_of("बस"), phones_of("बसु")) == 1
    assert coopt_final_epenthesis(phones_of("बस"), phones_of("बाद")) == 0
    assert coopt_final_epenthesis(ph("k"), ph("k ə ʊ")) is None  # two vowels inserted
    assert coopt_final_epenthesis(ph("k"), ph("k t̪ ə")) is None  # two phones, one vowel
    assert coopt_final_epenthesis(ph("k"), ph("k t̪")) == 0  # consonant only
    assert coopt_final_epenthesis(ph("k ə"), ph("k ə ə")) is None  # ambiguous
    assert coopt_final_epenthesis([], ph("ə")) == 1


def test_final_insertion_functions_match_brute_force():
    rng = random.Random(2027)
    alphabet = ph("k ə t̪ aː")
    for _ in range(300):
        ref = [rng.choice(alphabet) for _ in range(rng.randint(1, 4))]
        hyp = [rng.choice(alphabet) for _ in range(rng.randint(0, 5))]
        trails = _trailing_by_path(ref, hyp)
        one_vowel = [len(t) == 1 and hp.is_vowel(t[0]) for t in trails]
        any_vowel = [any(hp.is_vowel(x) for x in t) for t in trails]
        exp_e = 1 if all(one_vowel) else 0 if not any(any_vowel) else None
        exp_v = 1 if all(any_vowel) else 0 if not any(any_vowel) else None
        assert coopt_final_epenthesis(ref, hyp) == exp_e, (ref, hyp)
        assert coopt_final_vowel_insertion(ref, hyp) == exp_v, (ref, hyp)


def _trailing_by_path(ref, hyp):
    """Brute force: trailing inserted phones of every optimal alignment path."""
    n, m = len(ref), len(hyp)
    best, out = None, []

    def rec(i, j, cost, last_ref_col):
        nonlocal best
        if best is not None and cost > best:
            return
        if i == n and j == m:
            trail = tuple(hyp[last_ref_col:])
            if best is None or cost < best:
                best, out[:] = cost, []
            out.append(trail)
            return
        if i < n and j < m:
            rec(i + 1, j + 1, cost + (ref[i] != hyp[j]), j + 1 if i + 1 == n else last_ref_col)
        if i < n:
            rec(i + 1, j, cost + 1, j if i + 1 == n else last_ref_col)
        if j < m:
            rec(i, j + 1, cost + 1, last_ref_col)

    rec(0, 0, 0, 0)
    return out


def test_outcome_views():
    al = align("किताब", "किता बु")
    tok = al.tokens[0]
    assert tok.op == "S" and tok.fuzzy == ("split", (0, 1))
    assert hyp_words_for_outcome(al, tok) == ["किता", "बु"]  # default reattaches
    assert hyp_words_for_outcome(al, tok, "exact") == ["किता"]
    assert hyp_words_for_outcome(al, tok, "fuzzy") == ["किता", "बु"]
    # a single-vowel word (filler अ/ए/उ) is never reattached by the default view
    al = align("किताब", "किता उ")
    tok = al.tokens[0]
    assert hyp_words_for_outcome(al, tok) == ["किता"]
    assert hyp_words_for_outcome(al, tok, "fuzzy") == ["किता", "उ"]
    with pytest.raises(ValueError):
        hyp_words_for_outcome(al, tok, "other")


def test_default_view_is_used_by_phone_outcomes():
    al = align("किताब", "किता बु")
    tok = al.tokens[0]
    assert schwa_final_outcome(al, tok) == 1  # k ɪ t̪ aː b + ʊ: one final vowel
    assert schwa_final_outcome(al, tok, view="exact") == 0  # किता alone: b deleted
    exact = token_phone_status(al, tok, view="exact")
    default = token_phone_status(al, tok)
    assert exact[-1].y == 1 and default[-1].y == 0  # b kept once बु is reattached


def test_single_vowel_filler_does_not_create_epenthesis():
    al = align("किताब", "किताब उ")
    assert [t.op for t in al.ops] == ["C", "I"]  # exact: correct word plus filler
    al = align("किताब", "किता उ")
    tok = al.tokens[0]
    assert schwa_final_outcome(al, tok) == 0
    assert schwa_final_outcome(al, tok, view="fuzzy") is not None


# --- token level --------------------------------------------------------------
def test_split_and_merge_have_err_phone_zero_and_are_not_p1_eligible():
    al = align("हिंदुस्तान आज कल", "हिंदु स्तान आजकल")
    assert [t.op for t in al.tokens] == ["SPLIT", "MERGE", "MERGE"]
    assert [t.err_phone for t in al.tokens] == [0, 0, 0]
    assert not any(p1_eligible(t) for t in al.tokens)


def test_merge_statuses_are_sliced_per_token():
    al = align("आज कल", "आजकल")
    a, b = al.tokens
    sa, sb = token_phone_status(al, a), token_phone_status(al, b)
    assert [s.ref for s in sa] == list(phones_of("आज"))
    assert [s.ref for s in sb] == list(phones_of("कल"))
    assert all(s.y == 0 for s in sa + sb)


def test_correct_and_deleted_tokens():
    al = align("राम घर गया", "राम गया")
    r, g, _ = al.tokens
    assert all(s.y == 0 for s in token_phone_status(al, r))
    assert all(s.y == 1 and s.deleted for s in token_phone_status(al, g))
    with pytest.raises(ValueError):
        token_phone_status(al, align("राम", "राम जी").insertions[0])


def test_p1_eligibility_excludes_malformed_and_latin_hyp():
    al = align("चाय घर पानी", "साय कोी pani")
    s, m, latin = al.tokens
    assert p1_eligible(s)
    assert m.hyp_malformed and not p1_eligible(m)
    assert latin.hyp_latin and not p1_eligible(latin)


def test_phone_rows_coronal_and_vlen():
    al = align("चाय पी ठंडी", "साय पी थंडी")
    rows = phone_rows(al, "CORONAL_NE")
    got = {(r.ref_word, r.phone, r.role, r.y, r.hyp) for r in rows}
    assert ("चाय", "tʃ", "T", 1, "s") in got
    assert ("चाय", "j", "C", 0, None) in got
    assert ("ठंडी", hp.canon("ʈʰ"), "T", 1, hp.canon("t̪ʰ")) in got
    assert all(r.ref_word != "पी" for r in rows)  # correct token: not a P1 row
    first = next(r for r in rows if r.ref_word == "चाय")
    assert first.pos == "initial" and first.mclass is not None
    # VLEN: word-final vowel is never a row
    al = align("मिलना", "मीलना")
    rows = phone_rows(al, "VLEN")
    assert [(r.phone, r.y, r.hyp) for r in rows if r.role == "T"] == [("ɪ", 1, "iː")]
    assert all(r.phone_index != len(phones_of("मिलना")) - 1 for r in rows)


def test_phone_rows_include_ambiguous_rows_for_counting():
    # अम्मा -> अमा: one of the two m is deleted; which one is undetermined
    al = align("अम्मा", "अमा")
    rows = phone_rows(al, "CORONAL_NE")
    ms = [r for r in rows if r.phone == "m"]
    assert len(ms) == 2 and all(r.role == "C" and r.ambiguous for r in ms)


def test_phone_rows_only_p1_false_returns_all_tokens():
    al = align("चाय पी", "चाय पी")
    assert phone_rows(al, "CORONAL_NE") == []
    rows = phone_rows(al, "CORONAL_NE", only_p1=False)
    assert rows and all(r.y == 0 for r in rows)


def test_targets_are_inventory_symbols():
    for a, b in itertools.product(["चाय", "भारत"], ["साय", "पारत"]):
        for r in phone_rows(align(a, b), "BREATHY", only_p1=False):
            assert hp.is_phone(r.phone)
