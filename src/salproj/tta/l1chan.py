"""L1-aware phonological channel for O5 reranking (protocol docs/tta_o5.md, deviation 8).

The per-L1 phone confusion matrix of the analysis (plan step 2) is turned into a channel model
P(hyp phone q | reference phone p, L1): how M3 (CTC head, greedy) turns a reference phone into an output
phone for speakers of that L1. q may be the phone itself (kept), another phone, or a deletion.

For every n-best candidate c of an utterance, with M3's greedy CTC output g as the observation:

  chan_pool  = log P(g | c) under the pooled channel (all training speakers, L1 ignored)
  chan_l1    = log P(g | c) under the speaker's L1 channel minus chan_pool
  chan_wrong = as chan_l1, with the channel of another L1 (control; seed 0, fixed per speaker)

A candidate gains under chan_l1 when it differs from what M3 wrote in the way M3 errs for speakers of
that L1 (for example n and ɳ for Assamese speakers). log P(g | c): word-level alignment of c and g, then
a Viterbi phone alignment inside each replaced span (substitution log P(q|p), deletion log P(del|p),
insertion a constant); unchanged words add log P(p|p) for each phone.

Counts come from the registered primary pass (M3 CTC errors), from training speakers only: half A in
test mode, A1 in dev mode. A training speaker's own features use counts without that speaker (leave one
speaker out), so tuning never sees a channel fitted on its own errors. Smoothing: the L1 channel is
shrunk toward the pooled one with weight K phones; unseen substitutions get FLOOR.

  python -m salproj.tta.l1chan --tag o5v1 --mode dev|test
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from salproj import data

K = 100.0          # shrinkage of an L1 channel toward the pooled one (in reference phones)
FLOOR = 1e-4       # probability of a substitution never seen in training
LOG_INS = math.log(0.01)   # per inserted output phone
DEL = "<del>"


def speaker_counts(run_dir: Path) -> tuple[dict[str, Counter], dict[str, Counter]]:
    """Per speaker: substitution and deletion counts (p, q) and reference phone counts p."""
    from salproj.analysis.extract import load_pass
    from salproj.g2p import safe_phones_of

    p = load_pass(run_dir, "primary")
    tok, ph = p["tokens"], p["phones"]
    dec = pd.read_json("results/decodes/lahaja-m3-ctc.jsonl.gz", lines=True, dtype={"speaker_id": str})
    s_of = dec.set_index("utt_id").speaker_id
    tok = tok.assign(spk=tok.utt_id.map(s_of))
    den: dict[str, Counter] = {}
    for w, s in zip(tok.word, tok.spk, strict=True):
        c = den.setdefault(s, Counter())
        for q in safe_phones_of(w):
            c[q] += 1
    ph = ph.merge(tok[["tok", "spk"]], on="tok")
    sub = ph[ph.y_pairs == 1]
    num: dict[str, Counter] = {}
    for s, a, b in zip(sub.spk, sub.phone, sub.hyp_pairs.replace("", DEL), strict=True):
        num.setdefault(s, Counter())[(a, b)] += 1
    return num, den


class Channel:
    """log P(q | p) with q in phones or DEL; P(p | p) = 1 - the rest."""

    def __init__(self, num: Counter, den: Counter, prior: Channel | None = None, k: float = K):
        self.prior, self.num, self.den, self.k = prior, num, den, k
        self.out: dict[str, dict[str, float]] = {}
        for (a, b), n in num.items():
            self.out.setdefault(a, {})[b] = n

    @cache  # noqa: B019 (few channels, kept for the whole run)
    def p_err(self, a: str, b: str) -> float:
        n_a = self.den.get(a, 0)
        n_ab = self.out.get(a, {}).get(b, 0)
        if self.prior is None:
            return (n_ab + FLOOR) / (n_a + 1.0)
        return (n_ab + self.k * self.prior.p_err(a, b)) / (n_a + self.k)

    @cache  # noqa: B019
    def p_keep(self, a: str) -> float:
        if self.prior is None:
            n_a = self.den.get(a, 0)
            err = sum(self.out.get(a, {}).values())
            return max(n_a - err, 1.0) / (n_a + 1.0)
        n_a = self.den.get(a, 0)
        err = sum(self.out.get(a, {}).values())
        return (max(n_a - err, 0) + self.k * self.prior.p_keep(a)) / (n_a + self.k)

    def lsub(self, a: str, b: str) -> float:
        return math.log(self.p_keep(a)) if a == b else math.log(self.p_err(a, b))

    def ldel(self, a: str) -> float:
        return math.log(self.p_err(a, DEL))


def _phones(words: tuple[str, ...]) -> tuple[str, ...]:
    from salproj.g2p import safe_phones_of

    return tuple(p for w in words for p in safe_phones_of(w))


def viterbi(ch: Channel, ref: tuple[str, ...], hyp: tuple[str, ...]) -> float:
    """Best-path log P(hyp phones | ref phones)."""
    n, m = len(ref), len(hyp)
    prev = [j * LOG_INS for j in range(m + 1)]
    for i in range(1, n + 1):
        a = ref[i - 1]
        cur = [prev[0] + ch.ldel(a)] + [0.0] * m
        for j in range(1, m + 1):
            cur[j] = max(prev[j] + ch.ldel(a), cur[j - 1] + LOG_INS, prev[j - 1] + ch.lsub(a, hyp[j - 1]))
        prev = cur
    return prev[m]


def channel_score(ch: Channel, cand: str, obs: str, cache: dict) -> float:
    c, o = tuple(cand.split()), tuple(obs.split())
    s = 0.0
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(c, o):
        if tag == "equal":
            for w in c[i1:i2]:
                key = ("keep", w)
                if key not in cache:
                    cache[key] = sum(math.log(ch.p_keep(p)) for p in _phones((w,)))
                s += cache[key]
        elif tag == "insert":
            s += LOG_INS * len(_phones(o[j1:j2]))
        else:   # replace or delete: Viterbi over the span's phones
            key = (c[i1:i2], o[j1:j2])
            if key not in cache:
                cache[key] = viterbi(ch, _phones(c[i1:i2]), _phones(o[j1:j2]))
            s += cache[key]
    return s


def build(num: dict[str, Counter], den: dict[str, Counter], l1_of: dict[str, str], train: list[str],
          test: list[str], seed: int = 0) -> dict[str, tuple[Channel, Channel, Channel]]:
    """Per speaker: (pooled, own L1, another L1) channels from training speakers, leaving the speaker
    out when it is a training speaker."""
    rng = np.random.default_rng(seed)
    l1s = sorted(set(l1_of.values()))
    tot_n, tot_d = Counter(), Counter()
    by_n: dict[str, Counter] = {x: Counter() for x in l1s}
    by_d: dict[str, Counter] = {x: Counter() for x in l1s}
    for s in train:
        tot_n.update(num.get(s, Counter()))
        tot_d.update(den.get(s, Counter()))
        by_n[l1_of[s]].update(num.get(s, Counter()))
        by_d[l1_of[s]].update(den.get(s, Counter()))
    test_pool = Channel(tot_n, tot_d)
    test_l1 = {x: Channel(by_n[x], by_d[x], test_pool) for x in l1s}
    out = {}
    tr = set(train)
    for s in sorted(set(train) | set(test)):
        x = l1_of[s]
        other = rng.choice([y for y in l1s if y != x])
        if s in tr:   # leave this speaker out of every channel it is scored with
            pn, pd_ = tot_n.copy(), tot_d.copy()
            pn.subtract(num.get(s, Counter()))
            pd_.subtract(den.get(s, Counter()))
            pool = Channel(+pn, +pd_)
            ln, ld = by_n[x].copy(), by_d[x].copy()
            ln.subtract(num.get(s, Counter()))
            ld.subtract(den.get(s, Counter()))
            own = Channel(+ln, +ld, pool)
            wrong = Channel(by_n[other], by_d[other], pool)
            out[s] = (pool, own, wrong)
        else:
            out[s] = (test_pool, test_l1[x], test_l1[other])
    return out


def main() -> None:
    from salproj.tta.o5_split import split as do_split
    from salproj.tta.rerank import read_jsonl

    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mode", choices=["dev", "test"], required=True)
    ap.add_argument("--run-dir", default="outputs/tta/analysis_real")
    a = ap.parse_args()
    spk = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str})[["speaker_id", "l1_iso"]]
    split = pd.read_csv("results/tta/o5_split.csv", dtype={"speaker_id": str})[["speaker_id", "half"]]
    spk = spk.merge(split, on="speaker_id")
    if a.mode == "dev":
        sub = do_split(spk[spk.half == "A"].drop(columns="half"), seed=2027)
        train = list(sub.speaker_id[sub.half == "A"])
        test = list(sub.speaker_id[sub.half == "B"])
    else:
        train = list(spk.speaker_id[spk.half == "A"])
        test = list(spk.speaker_id[spk.half == "B"])
    l1_of = dict(zip(spk.speaker_id, spk.l1_iso, strict=True))
    num, den = speaker_counts(Path(a.run_dir))
    chans = build(num, den, l1_of, train, test)
    dec = {r["utt_id"]: r["speaker_id"] for r in read_jsonl(Path("results/decodes/lahaja-m3-rnnt.jsonl.gz"))}
    d = Path("outputs/tta/o5") / a.tag / "lahaja"
    caches: dict[int, dict] = {}
    for p in sorted(d.glob("nbest-*.jsonl.gz")):
        s = p.name.split("-")[1].split(".")[0]
        greedy = {r["utt_id"]: r for r in read_jsonl(d / f"greedy-{s}.jsonl.gz")}
        outp = d / f"chan-{a.mode}-{s}.jsonl.gz"
        with gzip.open(outp, "wt", encoding="utf-8") as f:
            for r in read_jsonl(p):
                u = r["utt_id"]
                if dec[u] not in chans:
                    continue
                obs = greedy[u]["ctc_m3"]
                pool, own, wrong = chans[dec[u]]
                rec = {"utt_id": u, "chan_pool": [], "chan_l1": [], "chan_wrong": []}
                for h in r["hyps"]:
                    sc = {}
                    for name, ch in (("pool", pool), ("own", own), ("wrong", wrong)):
                        sc[name] = channel_score(ch, h["text"], obs, caches.setdefault(id(ch), {}))
                    rec["chan_pool"].append(round(sc["pool"], 4))
                    rec["chan_l1"].append(round(sc["own"] - sc["pool"], 4))
                    rec["chan_wrong"].append(round(sc["wrong"] - sc["pool"], 4))
                f.write(json.dumps(rec) + "\n")
        data.write_meta(outp, step="o5_l1chan", tag=a.tag, mode=a.mode, k=K, floor=FLOOR, log_ins=LOG_INS,
                        observation="greedy CTC output of M3", counts="primary pass, training speakers",
                        n_train=len(train), n_test=len(test))
        print(f"chan {a.mode} shard {s}", flush=True)


if __name__ == "__main__":
    main()
