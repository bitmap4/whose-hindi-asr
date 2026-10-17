from salproj.align import align
from salproj.tagger import (
    PRECEDENCE,
    TaggerConfig,
    is_morphosyntactic,
    is_orthographic,
    ne_source,
    tag_pair,
)


def errors(ref, hyp, cfg=None):
    _, tags = tag_pair(ref, hyp, cfg)
    return [t for t in tags if t.primary is not None]


def one(ref, hyp, cfg=None):
    errs = errors(ref, hyp, cfg)
    assert len(errs) == 1, errs
    return errs[0]


def test_correct_tokens_have_no_tag():
    assert errors("राम घर गया", "राम घर गया") == []


def test_precedence_order_is_documented():
    assert PRECEDENCE[:6] == (
        "segmentation",
        "orthographic",
        "morphosyntactic",
        "phonological",
        "named_entity",
        "lexical",
    )


# --- orthographic ---------------------------------------------------------
def test_orthographic_spelling_variant():
    t = one("हिन्दी बोलो", "हिंदी बोलो")
    assert t.primary == "orthographic"
    assert t.op == "S"


def test_orthographic_ya_glide_and_chandrabindu():
    assert one("वह गयी", "वह गई").primary == "orthographic"
    assert one("मेरी माँ", "मेरी मां").primary == "orthographic"


def test_orthographic_by_identical_phones():
    # different strings, same G2P phones (halant vs deleted schwa)
    assert is_orthographic("सिगनल", "सिग्नल")
    assert is_orthographic("प्रोगराम", "प्रोग्राम")


def test_nukta_mode_controls_orthographic_vs_phonological():
    assert one("ज़रूर आना", "जरूर आना").primary == "phonological"
    cfg = TaggerConfig(nukta="strip_loan")
    assert one("ज़रूर आना", "जरूर आना", cfg).primary == "orthographic"


# --- morphosyntactic --------------------------------------------------------
def test_morph_gender_agreement():
    t = one("मेरा नाम", "मेरी नाम")
    assert t.primary == "morphosyntactic"
    assert {"phonological", "lexical"} <= t.tags  # also applicable, lower precedence


def test_morph_participle_and_number():
    assert one("वह जाता है", "वह जाती है").primary == "morphosyntactic"
    assert one("वे आते हैं", "वे आते है").primary == "morphosyntactic"
    assert one("बात करो", "बातें करो").primary == "morphosyntactic"


def test_morph_ergative_ne_deleted_or_inserted():
    t = one("राम ने कहा", "राम कहा")
    assert t.op == "D" and t.primary == "morphosyntactic"
    t = one("राम कहा", "राम ने कहा")
    assert t.op == "I" and t.primary == "morphosyntactic"


def test_morph_lemmatizer_hook():
    lem = {"गया": "जा", "जाता": "जा"}
    cfg = TaggerConfig(lemmatizer=lambda w: lem.get(w, w))
    assert is_morphosyntactic("गया", "जाता", cfg)
    assert not is_morphosyntactic("गया", "जाता")


def test_morph_requires_shared_stem():
    assert not is_morphosyntactic("घर", "बात")


# --- phonological -----------------------------------------------------------
def test_phonological_feature_small_substitution():
    t = one("चाय पियो", "साय पियो")  # tʃ -> s
    assert t.primary == "phonological"
    assert t.details["phone_edits"] == 1
    assert one("भारत", "पारत").primary == "phonological"  # bʱ -> p
    assert one("टाल", "ताल").primary == "phonological"  # ʈ -> t̪


def test_phonological_rejects_large_substitution():
    assert one("टाल", "माल").primary == "lexical"  # ʈ -> m costs 1.0


def test_phonological_rejects_more_than_k_edits():
    t = one("दादाजी", "ताटेजी")  # three small edits in six phones, k = 2
    assert t.primary == "lexical"
    cfg = TaggerConfig(k=3)
    assert one("दादाजी", "ताटेजी", cfg).primary == "phonological"


def test_phonological_rejects_change_of_more_than_half_the_word():
    # अंश -> आज: two small edits, but the word has only two phones
    t = one("अंश भेजो", "आज भेजो")
    assert t.primary == "lexical" and t.details["phone_edits"] == 2


def test_phonological_schwa_epenthesis_allowed():
    # स्कूल -> सकूल: one inserted ə
    assert one("स्कूल गया", "सकूल गया").primary == "phonological"


# --- named entity -----------------------------------------------------------
def test_named_entity_list_hook():
    cfg = TaggerConfig(ne_list=frozenset({"सोनू"}), ne_heuristic=False)
    t = one("सोनू आया", "मोनू आया", cfg)
    assert "named_entity" in t.tags and t.details["ne_source"] == "list"
    t = one("सोनू आया", "पानी आया", cfg)
    assert t.primary == "named_entity"


def test_named_entity_heuristic_marked():
    assert ne_source("कानपुर") == "heuristic"
    assert ne_source("असम") == "heuristic"
    assert ne_source("पानी") is None
    assert ne_source("कानपुर", TaggerConfig(ne_heuristic=False)) is None


def test_named_entity_below_phonological():
    t = one("शोणितपुर गया", "सोनितपुर गया")
    assert t.primary == "phonological" and "named_entity" in t.tags


# --- lexical ----------------------------------------------------------------
def test_lexical_and_frequency_shift():
    cfg = TaggerConfig(freq={"आज": 1000.0, "अंश": 10.0})
    t = one("अंश भेजो", "आज भेजो", cfg)
    assert t.primary == "lexical"
    assert t.details["delta_logfreq"] > 0


# --- segmentation, deletion, insertion ---------------------------------------
def test_segmentation_split_and_merge():
    _, tags = tag_pair("मेघालय में", "मेघा लय में")
    assert tags[0].primary == "segmentation" and tags[0].op == "SPLIT"
    _, tags = tag_pair("आज कल", "आजकल")
    assert [t.primary for t in tags] == ["segmentation", "segmentation"]


def test_fuzzy_split_adds_phonological():
    _, tags = tag_pair("मेघालय", "मेघा लाय")
    assert tags[0].primary == "segmentation"
    assert "phonological" in tags[0].tags
    assert tags[0].details["concat_match"] == "fuzzy"


def test_plain_deletion_and_insertion():
    t = one("राम घर गया", "राम गया")
    assert t.primary == "deletion"
    t = one("राम गया", "राम जी गया")
    assert t.primary == "insertion" and t.ref_index is None


def test_every_ref_token_gets_one_record():
    al, tags = tag_pair("राम ने घर देखा", "राम घर देखी")
    assert len([t for t in tags if t.ref_index is not None]) == 4
    assert len(al.tokens) == 4


def test_tag_alignment_accepts_prebuilt_alignment():
    from salproj.tagger import tag_alignment

    tags = tag_alignment(align("मेरा घर", "मेरी घर"))
    assert tags[0].primary == "morphosyntactic"
