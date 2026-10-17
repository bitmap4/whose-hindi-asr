"""Red-team tests for the W3 measurement pipeline (see reviews/pipeline_review.md).

Each test states the behaviour the H1/H3 analysis needs. Tests that fail on the
current code are marked ``xfail(strict=True)`` with the finding id, so the
suite stays green now and turns red (XPASS) when the owner fixes the bug; then
remove the marker. Inputs are synthetic or dictionary words only; no LAHAJA
ASR output is used.
"""

import pytest

import salproj.align as A
from salproj.align import align, align_phones, sub_cost
from salproj.data import normalize_min
from salproj.g2p import G2PError, g2p_word, phones_of
from salproj.normalize import normalize_minimal, normalize_orthographic
from salproj.phonology import c_w
from salproj.tagger import TaggerConfig, is_morphosyntactic, ne_source, tag_pair

ZWJ = chr(0x200D)


def xfail(fid, why):
    return pytest.mark.xfail(strict=True, reason=f"{fid}: {why}")


def primary(ref, hyp, cfg=None):
    _, tags = tag_pair(ref, hyp, cfg)
    errs = [t for t in tags if t.primary is not None]
    assert len(errs) == 1, [(t.ref_word, t.hyp_words, t.op, t.primary) for t in errs]
    return errs[0].primary


# --- B1: fuzzy SPLIT/MERGE swallows correctly recognised words ---------------
@xfail("B1", "fuzzy SPLIT wins the cost tie against C+I, so a correct word becomes an error")
@pytest.mark.parametrize(
    "ref,hyp",
    [
        ("घर गया", "घर अ गया"),  # filler 'अ' after a 3-phone word
        ("मैं दिल्ली गया", "मैं दिल्ली ए गया"),
        ("सरकार की योजना", "सरकार उ की योजना"),
    ],
)
def test_filler_insertion_keeps_neighbour_correct(ref, hyp):
    al = align(ref, hyp)
    assert all(t.op == "C" for t in al.tokens)
    assert len(al.insertions) == 1


@xfail("B1", "fuzzy MERGE wins the cost tie against C+D; ने deletion is lost from H3")
def test_ergative_deletion_after_long_word_is_deletion():
    al = align("प्रधानमंत्री ने कहा", "प्रधानमंत्री कहा")
    assert [t.op for t in al.tokens] == ["C", "D", "C"]
    _, tags = tag_pair("प्रधानमंत्री ने कहा", "प्रधानमंत्री कहा")
    assert tags[1].primary == "morphosyntactic"


# --- B2: one bad hypothesis token crashes the whole utterance ------------------
@pytest.mark.parametrize(
    "hyp_word",
    [
        pytest.param("कोी", marks=xfail("B2", "double vowel sign raises G2PError")),
        pytest.param("ा", marks=xfail("B2", "bare vowel sign raises G2PError")),
        pytest.param("ं", marks=xfail("B2", "bare anusvara raises G2PError")),
        pytest.param("राम़", marks=xfail("B2", "nukta on म raises G2PError")),
        pytest.param("café", marks=xfail("B2", "non-ASCII Latin raises G2PError")),
        pytest.param("আমি", marks=xfail("B2", "Bengali script raises G2PError")),
        pytest.param("x²", marks=xfail("B2", "superscript digit raises ValueError")),
        pytest.param("2.5", marks=xfail("B2", "decimal kept by digits='ascii' raises G2PError")),
    ],
)
def test_bad_hyp_token_does_not_crash_utterance(hyp_word):
    tag_pair("राम घर गया", f"{hyp_word} घर गया")


def prereg_norm(text):
    """Text processing of prereg/preregistration.md §5."""
    return normalize_orthographic(text, nukta="keep", digits="words").text


@xfail("B2", "prereg §5 path: align() runs G2P on every hyp word and raises")
@pytest.mark.parametrize("hyp_word", ["कोी", "ा", "x²"])
def test_prereg_alignment_survives_bad_hyp_token(hyp_word):
    align(prereg_norm("राम घर गया"), prereg_norm(f"{hyp_word} घर गया"))


# --- B16: e_t uses string equality, so G2P-identical spellings are errors ------
@xfail("B16", "prereg e_t: same phones, different string -> S -> e_t = 1")
@pytest.mark.parametrize(
    "ref,hyp", [("गुरु", "गुरू"), ("दुःख", "दुख"), ("ज्ञान", "ग्यान"), ("कृपा", "क्रिपा")]
)
def test_g2p_identical_variants_are_correct_under_prereg(ref, hyp):
    assert phones_of(ref) == phones_of(hyp)
    al = align(prereg_norm(ref), prereg_norm(hyp))
    assert [t.op for t in al.tokens] == ["C"]


# --- B3: morphosyntactic test absorbs phonological / transfer errors ------------
@xfail("B3", "word-final denasalisation of a non-agreement word is tagged morphosyntactic")
@pytest.mark.parametrize("ref,hyp", [("नहीं", "नही"), ("में", "मे"), ("कहाँ", "कहा"), ("मैं", "मै")])
def test_final_denasalisation_is_not_morph(ref, hyp):
    assert not is_morphosyntactic(ref, hyp)


@xfail("B3", "one-consonant stems match any vowel suffix; docs/pipeline.md says को/की is lexical")
@pytest.mark.parametrize("ref,hyp", [("को", "की"), ("से", "सा"), ("तो", "ता")])
def test_short_postpositions_are_not_morph(ref, hyp):
    assert not is_morphosyntactic(ref, hyp)


# --- B4: alignment cost decides which contrast gets the substitution -------------
@xfail("B4", "feature-weighted DP picks the predicted pair ʈ→t̪; unit cost picks r→t̪")
def test_contrast_pairs_do_not_depend_on_cost_function(monkeypatch):
    ref, hyp = list(phones_of("ट्रक")), list(phones_of("तक"))
    weighted = {(p.ref, p.hyp) for p in align_phones(ref, hyp) if p.op == "S"}
    monkeypatch.setattr(A, "sub_cost", lambda a, b: 0.0 if a == b else 1.0)
    unit = {(p.ref, p.hyp) for p in align_phones(ref, hyp) if p.op == "S"}
    assert weighted == unit


# --- B5: G2P disagrees with the orthographic normaliser on anusvara --------------
@xfail("B5", "anusvara after a long vowel or chandrabindu before a stop gives Ṽ, cluster gives VN")
@pytest.mark.parametrize("variant", ["शान्ति", "गान्धी", "आन्दोलन", "पाण्डे", "अँधेरा"])
def test_orth_equivalent_spellings_have_same_c_w_nasal(variant):
    canonical = normalize_orthographic(variant).text
    assert canonical != variant
    a, b = g2p_word(variant), g2p_word(canonical)
    assert a.phones == b.phones
    assert c_w(a.phones, a.flags, "NASAL") == c_w(b.phones, b.flags, "NASAL")


# --- B6/B7: phonological tag threshold and cap -----------------------------------
@xfail("B6", "predicted substitutions tʃʰ→s, dʒʱ→z, ɽʱ→r cost 0.70 > delta 0.6")
@pytest.mark.parametrize("a,b", [("tʃʰ", "s"), ("dʒʱ", "z"), ("ɽʱ", "r")])
def test_predicted_substitutions_are_feature_small(a, b):
    assert sub_cost(a, b) <= TaggerConfig().delta


@xfail("B6", "Assamese-type छत→सत (tʃʰ→s, one edit) is tagged lexical")
def test_aspirated_affricate_to_fricative_is_phonological():
    assert primary("छत", "सत") == "phonological"


@xfail("B7", "same two predicted edits: lexical in a 3-phone word, phonological in a 5-phone word")
def test_phonological_tag_does_not_depend_on_word_length():
    assert primary("चाट", "सात") == primary("चटनी", "सतनी")


# --- B8: the SCHWA prediction can never be tagged phonological --------------------
@xfail("B8", "final ʊ is lengthened to uː, which is not in indel_ok, so C#→Cu is lexical")
@pytest.mark.parametrize("ref,hyp", [("बस", "बसु"), ("किताब", "किताबु")])
def test_final_u_epenthesis_is_phonological(ref, hyp):
    assert primary(ref, hyp) == "phonological"


@xfail("B8", "final vowel added by the speaker is tagged morphosyntactic (Odia C#→Cɔ)")
def test_final_o_epenthesis_is_not_morph():
    assert not is_morphosyntactic("बस", "बसो")


@xfail("B8", "G2P re-applies schwa deletion to the hypothesis: one added vowel gives two edits")
def test_epenthesis_is_one_phone_edit():
    _, tags = tag_pair("सड़क", "सड़कु")
    assert tags[0].details["phone_edits"] == 1


# --- B9: SCHWA C_w misses exception, numeral and Latin tokens ---------------------
@xfail("B9", "exception/numeral results carry no schwa_deleted flag, so C_w[SCHWA] = 0")
@pytest.mark.parametrize("word", ["सिंह", "दोपहर", "25"])
def test_schwa_c_w_for_exception_and_numeral(word):
    r = g2p_word(word)
    assert c_w(r.phones, r.flags, "SCHWA") == 1


# --- B10: Latin-script loan words disagree with their Devanagari spelling ---------
@xfail("B10", "ENGLISH_LEXICON phones do not follow the Devanagari G2P conventions")
@pytest.mark.parametrize(
    "latin,deva", [("bank", "बैंक"), ("internet", "इंटरनेट"), ("india", "इंडिया"), ("friend", "फ्रेंड")]
)
def test_english_lexicon_matches_devanagari(latin, deva):
    assert phones_of(latin) == phones_of(deva)


@xfail("B10", "double letters are collapsed before the ee/oo rules, so those rules never fire")
@pytest.mark.parametrize("word,vowel", [("zoom", "uː"), ("fees", "iː"), ("need", "iː")])
def test_latin_long_vowel_digraphs(word, vowel):
    assert vowel in phones_of(word)


# --- B11: ष/श spelling counted as a sibilant error ---------------------------------
@xfail("B11", "ष is ʂ and श is ʃ, so a ष/श spelling choice is tagged phonological (SIB)")
def test_ssa_sha_spelling_is_orthographic():
    assert primary("भाषा", "भाशा") == "orthographic"


# --- B12: two minimal normalisers disagree ------------------------------------------
@xfail("B12", "normalize_minimal keeps [uhh] as a token 'uhh', counted as a deletion")
def test_minimal_drops_bracket_tags():
    assert normalize_minimal("[uhh] ठीक है").text == "ठीक है"


@xfail(
    "B12", "data.normalize_min (WER) and normalize.normalize_minimal (tagger) tokenise differently"
)
@pytest.mark.parametrize("text", ["क्" + ZWJ + "ष", "2.5 किलो", "३.५", "[noise] ठीक"])
def test_wer_and_tagger_normalisers_agree(text):
    assert normalize_min(text).split() == normalize_minimal(text).text.split()


# --- B13: numerals ------------------------------------------------------------------
@xfail("B13", "Indian grouping commas split one number into three tokens")
def test_grouped_number_is_one_token():
    assert len(normalize_minimal("1,00,000").text.split()) == 1


# --- B14: NE heuristic ----------------------------------------------------------------
@xfail("B14", "'-आबाद' uses the independent vowel; city names end in the matra form 'ाबाद'")
@pytest.mark.parametrize("word", ["अहमदाबाद", "इलाहाबाद", "मुरादाबाद"])
def test_abad_cities_are_named_entities(word):
    assert ne_source(word) == "heuristic"


def test_redteam_inputs_raise_only_documented_errors():
    """Sanity: the crash cases above fail with G2PError or ValueError, not something else."""
    for w in ["कोी", "café", "2.5"]:
        with pytest.raises((G2PError, ValueError)):
            g2p_word(w)
