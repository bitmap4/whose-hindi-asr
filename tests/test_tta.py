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


def test_fuse_is_log_mean_of_posteriors():
    from salproj.tta.o5 import fuse

    a = np.log(np.array([[0.5, 0.5], [0.9, 0.1]]))
    b = np.log(np.array([[0.1, 0.9], [0.9, 0.1]]))
    out = np.exp(fuse([a, b]))
    assert np.allclose(out, [[0.3, 0.7], [0.9, 0.1]])
