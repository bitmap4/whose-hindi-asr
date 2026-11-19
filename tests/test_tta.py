import math

import numpy as np
import pandas as pd

from salproj.tta.run import BETA, BLANK, _memory_mix, donors


def test_memory_mix_keeps_blank_and_normalises():
    p = np.full((2, 257), 1e-6)
    p[0, BLANK], p[0, 5], p[0, 7] = 0.5, 0.3, 0.2
    p[1, BLANK], p[1, 5] = 0.9, 0.1
    p = p / p.sum(1, keepdims=True)
    q = np.zeros((2, 256))
    q[0, 7] = 1.0  # memory says token 7 on frame 0; nothing on frame 1
    out = np.exp(_memory_mix(np.log(p), q))
    assert np.allclose(out.sum(1), 1.0, atol=1e-6)
    assert np.allclose(out[:, BLANK], p[:, BLANK])
    nb0 = p[0, 7] / (1 - p[0, BLANK])
    assert math.isclose(out[0, 7], (1 - p[0, BLANK]) * ((1 - BETA) * nb0 + BETA), rel_tol=1e-6)
    assert np.allclose(out[1], p[1], atol=1e-9)


def test_donors_differ_from_target_and_match_l1():
    utts = pd.DataFrame({"speaker_id": ["a1", "a2", "a3", "h1", "h2", "t1"],
                         "l1_iso": ["asm", "asm", "asm", "hin", "hin", "tel"]})
    d = donors(utts, "a1")
    assert d["bnl1o"] in ("a2", "a3") and d["bnnat"] in ("h1", "h2")
    d = donors(utts, "h1")
    assert d["bnl1o"] == "h2" and d["bnnat"] == "t1"


def test_nbest_matches_decoder_best_without_lm():
    from salproj.merger import Config, Decoder
    from salproj.tta.nbest import NBestDecoder

    rng = np.random.default_rng(0)
    vocab = ["▁क", "ा", "▁म", "र", "<blank>"]
    lp = np.log(rng.dirichlet(np.ones(5), size=12))
    cfg = Config(beam=8)
    best = Decoder(vocab, 4, [], {}, None, cfg).decode(lp)
    nb = NBestDecoder(vocab, 4, [], {}, None, cfg).nbest(lp, 4)
    assert nb[0][0] == best
    assert len({t for t, _ in nb}) == len(nb)
    assert all(nb[i][1] >= nb[i + 1][1] for i in range(len(nb) - 1))


def _table():
    from salproj.tta.rerank import Table

    df = pd.DataFrame({
        "utt_id": ["u1", "u1", "u2", "u2", "u2"], "k": [0, 1, 0, 1, 2],
        "text": ["क ख", "क ग", "म", "म न", "न"],
        "a": [1.0, 0.0, 0.0, 2.0, 1.0], "b": [0.0, 3.0, 1.0, 0.0, 0.0]})
    refs = {"u1": "क ग", "u2": "म न"}
    return Table(df, refs, ["a", "b"])


def test_table_pick_errors_and_tune():
    from salproj.tta import rerank as R

    t = _table()
    assert list(t.err) == [1, 0, 1, 0, 1]
    assert list(t.pick({"a": 1.0, "b": 0.0})) == [0, 3]
    assert list(t.pick({"a": 0.0, "b": 1.0})) == [1, 2]
    old = dict(R.GRIDS)
    R.GRIDS.update({"a": [0, 1.0], "b": [0, 0.25, 1.0]})
    try:
        w, c = R.tune(t, ["a", "b"], np.array([True, True]))
    finally:
        R.GRIDS.clear()
        R.GRIDS.update(old)
    assert c == 0 and list(t.pick(w)) == [1, 3]


def test_mbr_prefers_consensus():
    from salproj.tta.rerank import Table

    df = pd.DataFrame({"utt_id": ["u"] * 4, "k": [0, 1, 2, 3], "text": ["म न प", "म न", "म न प", "क"],
                       "a": [0.0, 0.0, 0.0, 0.5]})
    t = Table(df, {"u": "म न प"}, ["a"])
    assert list(t.pick({"a": 1.0})) == [3]            # MAP picks the top-scored outlier
    # expected errors: "म न प" 5.95, "म न" 5.30, "क" 7.0 (in units of the unnormalised weights)
    assert list(t.pick_mbr({"a": 1.0}, 1.0)) == [1]


def test_bootstrap_sign_flip_exact():
    from salproj.tta.rerank import bootstrap

    e = np.array([0, 0, 0, 0]); b = np.array([2, 2, 2, 2]); n = np.array([10, 10, 10, 10])
    lo, hi, p = bootstrap(e, b, n)
    assert lo == hi == -20.0 and abs(p - 2 / 16) < 1e-9


def test_entity_errors_counts_unmatched_entities():
    from salproj.tta.rerank import entity_errors

    v = ({"पच्चीस"}, {"जनवरी"}, {"असम"})
    out = entity_errors("पच्चीस जनवरी असम गया", "पचीस जनवरी आसाम गया", v)
    assert out == {"n_number": 1, "wrong_number": 1, "n_date": 1, "wrong_date": 0, "n_name": 1, "wrong_name": 1}
