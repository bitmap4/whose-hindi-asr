"""Merger-aware CTC decoding.

A speaker whose L1 lacks a Hindi contrast merges its two sounds, so the acoustic evidence cannot
separate the two spellings. The decoder therefore pools, frame by frame, the probability of tokens
whose spellings differ only by merged letters, searches in the merged space, and lets a word language
model choose the spelling of each completed word among lexicon words with the same merged key.

With the identity merger (no pairs) the same code is a standard CTC prefix beam search with word-level
LM fusion; that is the baseline, so the merger is the only difference between the two systems.
"""

from __future__ import annotations

import math
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

NUKTA = "़"
SPACE = "▁"

# Letter classes, each mapped to its first member. From prereg/contrasts.csv (Hindi targets) and the
# substitutions predicted there.
MERGERS: dict[str, list[str]] = {
    "none": [],
    # dental vs retroflex stops (CORONAL_NE without the affricates)
    "dent_retro": ["तट", "थठ", "दड", "धढ"],
    # ʃ vs s (SIB_SH; ष is ʃ in the G2P)
    "sib": ["सशष"],
    # breathy vs plain voiced stops (BREATHY; null in the diagnosis)
    "breathy": ["बभ", "दध", "डढ", "जझ", "गघ"],
    # short vs long high vowels (VLEN; null in the diagnosis)
    "vlen": ["िी", "इई", "ुू", "उऊ"],
    # placebo: a pair no L1 is predicted to merge
    "placebo_km": ["कम"],
}


def merge_map(names: list[str]) -> dict[str, str]:
    """Letter -> class representative. Classes from different mergers that share a letter are joined
    (a speaker lacking both dental/retroflex and breathy voice merges द ड ध ढ into one class)."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n in names:
        for cls in MERGERS[n]:
            for ch in cls:
                parent.setdefault(ch, ch)
            for ch in cls[1:]:
                a, b = find(cls[0]), find(ch)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return {ch: find(ch) for ch in parent}


def merge_key(s: str, m: dict[str, str]) -> str:
    """Map each letter to its class representative. A following nukta is kept, so ड़ gives द़, which
    stays distinct from द; mapping letter by letter keeps token keys and word keys consistent."""
    if not m:
        return s
    return "".join(m.get(ch, ch) for ch in s)


# ---------------------------------------------------------------------------
# lexicon and LM
# ---------------------------------------------------------------------------
class Lexicon:
    """Words grouped by merged key, most frequent first."""

    def __init__(self, counts: dict[str, int], m: dict[str, str], top: int = 8):
        groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for w, c in counts.items():
            groups[merge_key(w, m)].append((c, w))
        self.by_key = {k: [w for _, w in sorted(v, reverse=True)[:top]] for k, v in groups.items()}
        self.prefixes = {k[:i] for k in self.by_key for i in range(1, len(k) + 1)}

    def candidates(self, key: str) -> list[str]:
        return self.by_key.get(key, [])


class WordLM:
    """KenLM wrapper scoring one word given the previous words (natural log)."""

    LN10 = math.log(10.0)

    def __init__(self, path: str):
        import kenlm

        self.model = kenlm.Model(path)
        self.order = self.model.order

    def score(self, history: tuple[str, ...], word: str, eos: bool = False) -> float:
        import kenlm

        st, out = kenlm.State(), kenlm.State()
        hist = history[-(self.order - 1):]
        if len(history) < self.order - 1:
            self.model.BeginSentenceWrite(st)
        else:
            self.model.NullContextWrite(st)
        for h in hist:
            self.model.BaseScore(st, h, out)
            st, out = out, st
        s = self.model.BaseScore(st, word, out)
        if eos:
            s += self.model.BaseScore(out, "</s>", kenlm.State())
        return s * self.LN10

    def oov(self, word: str) -> bool:
        return word not in self.model

    def eos(self, words: tuple[str, ...]) -> float:
        import kenlm

        st, out = kenlm.State(), kenlm.State()
        self.model.BeginSentenceWrite(st)
        for w in words[-(self.order - 1):]:
            self.model.BaseScore(st, w, out)
            st, out = out, st
        return self.model.BaseScore(st, "</s>", out) * self.LN10


# ---------------------------------------------------------------------------
# decoding
# ---------------------------------------------------------------------------
@dataclass
class Config:
    beam: int = 32
    token_prune: float = -12.0  # drop symbols with frame log-prob below this
    alpha: float = 0.5          # LM weight
    beta: float = 1.0           # word insertion bonus
    oov_penalty: float = -15.0  # natural-log LM score for words the lexicon does not know
    spellings: int = 4          # candidate spellings kept per completed word
    switch_penalty: float = 0.0 # acoustic penalty per char differing from best_partial


@dataclass
class Beam:
    words: tuple[str, ...]      # completed words, real spellings
    partial: str                # current word, merged key
    best_partial: str           # current word, best unmerged spelling seen
    last: int                   # last merged symbol id (-1 = blank / start)
    pb: float = -math.inf       # log prob ending in blank
    pnb: float = -math.inf      # log prob ending in non-blank
    lm: float = 0.0             # accumulated alpha * LM + beta * words
    best_ac: float = -math.inf  # acoustic log prob of the best unmerged path for best_partial
    extra: dict = field(default_factory=dict)

    @property
    def ac(self) -> float:
        return np.logaddexp(self.pb, self.pnb)

    @property
    def total(self) -> float:
        return self.ac + self.lm


def _diff_count(a: str, b: str) -> int:
    """Character-position differences between two spellings of the same merged key."""
    return sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))


def pool_symbols(vocab: list[str], blank: int, m: dict[str, str]):
    """Map tokens to merged symbols. Returns (sym_of_token, sym_text, n_syms)."""
    key_to_sym: dict[str, int] = {}
    sym_of_token = np.full(max(len(vocab), blank + 1), -1, dtype=np.int64)
    sym_text: list[str] = []
    for t, s in enumerate(vocab):
        if t == blank or (s.startswith("<") and s.endswith(">")):  # blank and special tokens
            continue
        k = merge_key(unicodedata.normalize("NFC", s), m)
        if k not in key_to_sym:
            key_to_sym[k] = len(sym_text)
            sym_text.append(k)
        sym_of_token[t] = key_to_sym[k]
    sym_of_token[blank] = -1
    return sym_of_token, sym_text, len(sym_text)


class Decoder:
    def __init__(self, vocab: list[str], blank: int, mergers: list[str], lexicon_counts: dict[str, int],
                 lm: WordLM | None, cfg: Config):
        self.vocab = [unicodedata.normalize("NFC", v) for v in vocab]
        self.blank = blank
        self.m = merge_map(mergers)
        self.cfg = cfg
        self.lm = lm
        self.lex = Lexicon(lexicon_counts, self.m, top=cfg.spellings)
        self.sym_of_token, self.sym_text, self.n_syms = pool_symbols(self.vocab, blank, self.m)
        self.tokens_of_sym: list[list[int]] = [[] for _ in range(self.n_syms)]
        for t in range(len(self.vocab)):
            if self.sym_of_token[t] >= 0:
                self.tokens_of_sym[self.sym_of_token[t]].append(t)

    # -- word completion -----------------------------------------------------
    def _complete(self, b: Beam, eos: bool = False) -> list[Beam]:
        """Close the partial word of b; return one beam per candidate spelling."""
        key, fallback = b.partial, b.best_partial
        if not key:
            if eos and self.lm is not None:
                b = Beam(b.words, "", "", b.last, b.pb, b.pnb, b.lm + self.cfg.alpha * self._eos(b.words))
            return [b]
        cands = list(dict.fromkeys(self.lex.candidates(key) + [fallback]))
        out = []
        for w in cands:
            lm = self._lm(b.words, w, eos)
            pen = self.cfg.switch_penalty * _diff_count(w, fallback) if self.cfg.switch_penalty else 0.0
            out.append(Beam(b.words + (w,), "", "", b.last, b.pb, b.pnb,
                            b.lm + self.cfg.alpha * lm + self.cfg.beta - pen))
        return out

    def _lm(self, words: tuple[str, ...], w: str, eos: bool) -> float:
        if self.lm is None:
            return 0.0
        if self.lm.oov(w):
            return self.cfg.oov_penalty
        return self.lm.score(words, w, eos=eos)

    def _eos(self, words: tuple[str, ...]) -> float:
        return self.lm.eos(words)

    def _rank(self, b: Beam) -> float:
        r = b.total
        if self.lm is not None and b.partial and b.partial not in self.lex.prefixes:
            r += self.cfg.alpha * self.cfg.oov_penalty
        return r

    # -- search ----------------------------------------------------------------
    def decode(self, logprobs: np.ndarray) -> str:
        lp = logprobs.astype(np.float64)
        T = lp.shape[0]
        # pooled symbol log-probs per frame, and the best member token per symbol
        sym_lp = np.full((T, self.n_syms), -np.inf)
        best_tok = np.zeros((T, self.n_syms), dtype=np.int64)
        for s, toks in enumerate(self.tokens_of_sym):
            sub = lp[:, toks]
            sym_lp[:, s] = np.logaddexp.reduce(sub, axis=1) if len(toks) > 1 else sub[:, 0]
            best_tok[:, s] = np.asarray(toks)[sub.argmax(1)]
        blank_lp = lp[:, self.blank]

        beams: dict[tuple, Beam] = {((), "", -1): Beam((), "", "", -1, pb=0.0)}
        for t in range(T):
            cand_syms = np.nonzero(sym_lp[t] > self.cfg.token_prune)[0]
            nxt: dict[tuple, Beam] = {}

            def add(b: Beam, pb: float, pnb: float, nxt: dict = nxt):
                k = (b.words, b.partial, b.last)
                new_ac = float(np.logaddexp(pb, pnb))
                cur = nxt.get(k)
                if cur is None:
                    nxt[k] = Beam(b.words, b.partial, b.best_partial, b.last, pb, pnb, b.lm,
                                  best_ac=new_ac)
                else:
                    cur.pb = np.logaddexp(cur.pb, pb)
                    cur.pnb = np.logaddexp(cur.pnb, pnb)
                    if new_ac > cur.best_ac:
                        cur.best_ac = new_ac
                        cur.best_partial = b.best_partial

            for b in beams.values():
                # blank
                add(b, b.ac + blank_lp[t], -math.inf)
                # repeat of the last symbol without a blank: stays the same prefix
                if b.last >= 0:
                    add(b, -math.inf, b.pnb + sym_lp[t, b.last])
                for s in cand_syms:
                    p = sym_lp[t, s]
                    # same symbol after a non-blank collapses; only the blank path extends
                    ext = (b.pb + p) if s == b.last else (b.ac + p)
                    text = self.sym_text[s]
                    tok_text = self.vocab[best_tok[t, s]]
                    if text.startswith(SPACE):
                        for nb in self._complete(b):
                            nb2 = Beam(nb.words, text[1:], tok_text[1:], s, lm=nb.lm)
                            add(nb2, -math.inf, ext)
                    else:
                        nb2 = Beam(b.words, b.partial + text, b.best_partial + tok_text, s, lm=b.lm)
                        add(nb2, -math.inf, ext)
            # prune: rank by acoustic + LM so far; a partial word that starts no lexicon word already
            # carries the OOV penalty, so the search cannot avoid LM costs by never ending a word
            beams = dict(sorted(nxt.items(), key=lambda kv: -self._rank(kv[1]))[: self.cfg.beam])

        finals: list[Beam] = []
        for b in beams.values():
            finals.extend(self._complete(b, eos=True))
        best = max(finals, key=lambda b: b.total)
        return " ".join(w for w in best.words if w)
