"""CTC prefix beam search with word LM fusion that returns an n-best list and takes word bonuses.

The search is the one of `salproj.merger.Decoder` (copied, not changed): with no mergers it is a standard
CTC prefix beam search with word-level KenLM fusion. Two additions: `nbest()` returns the best final
hypotheses instead of one, and `bonus` adds a fixed natural-log score to listed words (entity biasing).
"""

from __future__ import annotations

import math

import numpy as np

from salproj.merger import SPACE, Beam, Decoder


class NBestDecoder(Decoder):
    def __init__(self, *args, bonus: dict[str, float] | None = None, **kw):
        super().__init__(*args, **kw)
        self.bonus = bonus or {}

    def _lm(self, words: tuple[str, ...], w: str, eos: bool) -> float:
        base = super()._lm(words, w, eos)
        b = self.bonus.get(w)
        return base if b is None else base + b / self.cfg.alpha

    def nbest(self, logprobs: np.ndarray, n: int) -> list[tuple[str, float]]:
        """Top n distinct texts with their total search score (acoustic + alpha LM + beta words)."""
        lp = logprobs.astype(np.float64)
        T = lp.shape[0]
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
                cur = nxt.get(k)
                if cur is None:
                    nxt[k] = Beam(b.words, b.partial, b.best_partial, b.last, pb, pnb, b.lm)
                else:
                    cur.pb = np.logaddexp(cur.pb, pb)
                    cur.pnb = np.logaddexp(cur.pnb, pnb)

            for b in beams.values():
                add(b, b.ac + blank_lp[t], -math.inf)
                if b.last >= 0:
                    add(b, -math.inf, b.pnb + sym_lp[t, b.last])
                for s in cand_syms:
                    p = sym_lp[t, s]
                    ext = (b.pb + p) if s == b.last else (b.ac + p)
                    text = self.sym_text[s]
                    tok_text = self.vocab[best_tok[t, s]]
                    if text.startswith(SPACE):
                        for nb in self._complete(b):
                            add(Beam(nb.words, text[1:], tok_text[1:], s, lm=nb.lm), -math.inf, ext)
                    else:
                        add(Beam(b.words, b.partial + text, b.best_partial + tok_text, s, lm=b.lm), -math.inf, ext)
            beams = dict(sorted(nxt.items(), key=lambda kv: -self._rank(kv[1]))[: self.cfg.beam])

        finals = []
        for b in beams.values():
            finals.extend(self._complete(b, eos=True))
        finals.sort(key=lambda b: -b.total)
        out: dict[str, float] = {}
        for b in finals:
            text = " ".join(w for w in b.words if w)
            if text not in out:
                out[text] = float(b.total)
            if len(out) >= n:
                break
        return list(out.items())
