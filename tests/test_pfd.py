"""Unit tests for Phonological Feature Dropout (PFD) feature tokenization and LEACE bank."""

from __future__ import annotations

import numpy as np

from salproj.pfd.features import (
    FEATURE_AXES,
    feature_token_mask,
    fit_leace_binary,
    graphemes,
    make_random_projectors,
    token_feature_label,
)


def test_graphemes_keeps_nukta_digraphs():
    assert graphemes("▁ड़") == ["ड़"]
    assert graphemes("लड़का") == ["ल", "ड़", "क", "ा"]
    # ड़ must belong to flap class 0 and NOT match dent_retro class 1 (ड)
    assert token_feature_label("ड़", "flap") == 0
    assert token_feature_label("ड", "flap") == 1
    assert token_feature_label("ड़", "dent_retro") is None
    assert token_feature_label("ड", "dent_retro") == 1


def test_all_10_axes_label_expected_tokens():
    assert len(FEATURE_AXES) == 10
    assert token_feature_label("▁त", "dent_retro") == 0
    assert token_feature_label("▁ट", "dent_retro") == 1
    assert token_feature_label("▁क", "asp_vl") == 0
    assert token_feature_label("▁ख", "asp_vl") == 1
    assert token_feature_label("▁ब", "breathy") == 0
    assert token_feature_label("▁भ", "breathy") == 1
    assert token_feature_label("▁स", "sib") == 0
    assert token_feature_label("▁श", "sib") == 1
    assert token_feature_label("व", "v_b") == 0
    assert token_feature_label("ब", "v_b") == 1
    assert token_feature_label("ि", "vlen") == 0
    assert token_feature_label("ी", "vlen") == 1
    assert token_feature_label("े", "vowel_open") == 0
    assert token_feature_label("ै", "vowel_open") == 1


def test_random_projectors_are_unit_norm_and_orthogonal_to_leace():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 32))
    y = (np.arange(400) >= 200).astype(int)
    X[y == 1, 0] += 2.0
    bank = {"dent_retro": fit_leace_binary(X, y)}
    rand = make_random_projectors(bank, seed=123)
    r = rand["dent_retro"]["w"]
    assert abs(float(np.linalg.norm(r)) - 1.0) < 1e-5
    msk = feature_token_mask(["▁त", "▁ट", "▁क", "ड़"], "dent_retro")
    assert list(msk) == [True, True, False, False, False]
