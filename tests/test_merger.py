"""Unit tests for soft merger decoding, best_partial tracking, and calibrated detection."""

from __future__ import annotations

import math

import numpy as np

from salproj.merger import Config, Decoder, _diff_count, merge_key, merge_map
from salproj.merger_detect import _ref_stats


class DummyLM:
    """Minimal word LM returning fixed natural-log scores for testing."""

    def __init__(self, scores: dict[str, float]):
        self.scores = scores
        self.order = 2

    def score(self, history: tuple[str, ...], word: str, eos: bool = False) -> float:
        return self.scores.get(word, -15.0)

    def oov(self, word: str) -> bool:
        return word not in self.scores

    def eos(self, words: tuple[str, ...]) -> float:
        return 0.0


def _frame_lp(vocab: list[str], blank: int, probs: list[dict[str, float]]) -> np.ndarray:
    idx = {t: i for i, t in enumerate(vocab)}
    arr = np.full((len(probs), len(vocab) + 1), -30.0, dtype=np.float64)
    for t, row in enumerate(probs):
        rem = max(1e-12, 1.0 - sum(row.values()))
        arr[t, blank] = math.log(rem)
        for tok, p in row.items():
            arr[t, idx[tok]] = math.log(p)
    return arr


def test_diff_count():
    assert _diff_count("तट", "तट") == 0
    assert _diff_count("तट", "टट") == 1
    assert _diff_count("तट", "टत") == 2


def test_switch_penalty_preserves_acoustic_when_lm_margin_small():
    vocab = ["▁त", "▁ट", "ा"]
    blank = len(vocab)
    counts = {"ता": 100, "टा": 200}
    # LM prefers टा slightly over ता (margin = 1.0 * alpha = 0.5)
    lm = DummyLM({"ता": -2.0, "टा": -1.0})
    # Acoustic model strongly prefers ▁त over ▁ट
    lp = _frame_lp(vocab, blank, [{"▁त": 0.9, "▁ट": 0.05}, {"ा": 0.95}])

    # Hard merger (switch_penalty=0) discards acoustic preference and picks LM winner टा
    hard = Decoder(vocab, blank, ["dent_retro"], counts, lm, Config(alpha=0.5, switch_penalty=0.0))
    assert hard.decode(lp) == "टा"

    # Soft merger with switch_penalty=2.0 blocks the flip because alpha*dLM (0.5) < 2.0
    soft = Decoder(vocab, blank, ["dent_retro"], counts, lm, Config(alpha=0.5, switch_penalty=2.0))
    assert soft.decode(lp) == "ता"

    # When fallback is OOV (huge LM margin: alpha * (-1 - (-15)) = 7.0 > 2.0), soft still fixes it!
    lm_oov = DummyLM({"टा": -1.0})
    soft_oov = Decoder(vocab, blank, ["dent_retro"], counts, lm_oov, Config(alpha=0.5, switch_penalty=2.0))
    assert soft_oov.decode(lp) == "टा"


def test_lm_baseline_unaffected_by_switch_penalty():
    vocab = ["▁त", "▁ट", "ा"]
    blank = len(vocab)
    counts = {"ता": 100, "टा": 200}
    lm = DummyLM({"ता": -2.0, "टा": -1.0})
    lp = _frame_lp(vocab, blank, [{"▁त": 0.9, "▁ट": 0.05}, {"ा": 0.95}])
    d0 = Decoder(vocab, blank, [], counts, lm, Config(alpha=0.5, switch_penalty=0.0))
    d2 = Decoder(vocab, blank, [], counts, lm, Config(alpha=0.5, switch_penalty=2.0))
    assert d0.decode(lp) == d2.decode(lp) == "ता"


def test_ref_stats_computes_heldout_median_and_mad():
    # 20 utterances of 30 frames each, two-token group [0, 1] with p0=0.95, p1=0.05 -> conf=0.05
    ref = {}
    for i in range(20):
        lp = np.full((30, 3), -30.0)
        lp[:, 0] = math.log(0.95)
        lp[:, 1] = math.log(0.05)
        ref[f"u{i:02d}"] = lp
    med, mad, n_chunks = _ref_stats(ref, [[0, 1]], chunk=10)
    assert n_chunks == 2
    assert abs(med - 0.05) < 1e-6
    assert abs(mad) < 1e-6
    assert merge_key("ट", merge_map(["dent_retro"])) == merge_key("त", merge_map(["dent_retro"]))
