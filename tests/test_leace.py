"""Unit tests for closed-form binary LEACE concept erasure."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
from leace_experiment import apply_leace, fit_leace_binary  # noqa: E402


def test_leace_erases_linear_concept_completely_on_correlated_features():
    rng = np.random.default_rng(42)
    N, D = 1000, 16
    y = np.array([0] * (N // 2) + [1] * (N // 2))
    # Correlated Gaussian features + class shift along direction [1, 0.5, 0, ...]
    A = rng.normal(size=(D, D))
    X = rng.normal(size=(N, D)) @ A
    shift = np.zeros(D)
    shift[0], shift[1] = 3.0, 1.5
    X[y == 1] += shift

    proj = fit_leace_binary(X, y, reg=1e-6)
    Xe = apply_leace(X, proj, alpha=1.0)

    # Class means must coincide after LEACE (zero linear separability)
    mean_diff_before = np.linalg.norm(X[y == 1].mean(0) - X[y == 0].mean(0))
    mean_diff_after = np.linalg.norm(Xe[y == 1].mean(0) - Xe[y == 0].mean(0))
    assert mean_diff_before > 2.0
    assert mean_diff_after < 1e-4

    # Projection score along w is identically 0 at alpha=1
    scores_after = (Xe - proj["mu"]) @ proj["w"]
    assert np.max(np.abs(scores_after)) < 1e-6


def test_leace_alpha_zero_is_identity():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(100, 8))
    y = (np.arange(100) >= 50).astype(int)
    proj = fit_leace_binary(X, y)
    Xe = apply_leace(X, proj, alpha=0.0)
    assert np.allclose(X, Xe)
