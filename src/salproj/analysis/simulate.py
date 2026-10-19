"""Simulated decodes for validating the analysis (never used for a result).

Input: the LAHAJA reference columns (``data/derived/lahaja_refs.parquet`` from
``scripts/phonology/extract_refs.py``), ``results/speakers.csv`` and the
primary L_s status. No ASR output is read.

Each reference ``text`` word is copied to the hypothesis or perturbed at the
grapheme level, so the real G2P, alignment and outcome code see realistic
text. Generative model per system:

* token error: logit p = logit(base) + u_s + a_l + x_w + g_s * (n_units - 6) / 3
  (speaker SD 0.5, L1 SD 0.3, word SD 0.5, speaker length slope SD 0.15; W1 terms);
* an erroneous token is a deletion (6 %), a fuzzy split (3 %), a Latin word
  (1 %), a malformed word (1 %) or a substitution (89 %);
* substitution: each consonant / vowel unit changes with logit
  q = logit(0.25) + w_t + v_w + d_s + e_l + (0.3 + b_l + c_s) * target
      + beta_c * target_c * lack_c(L1),
  + p_gl, with token SD 1.5, word SD 0.3, speaker SD 0.3, L1 SD 0.2 (the phone-level
  intercepts of the prereg §6.3 power model), grapheme x L1 SD 0.2 (O1 phone:L1), L1
  target-slope SD 0.3, speaker target-slope SD 0.2; ``target`` = the unit is a target of
  CORONAL_NE, BREATHY or VLEN. The unit draws are repeated (new w_t) until at least one unit
  changes (an erroneous token has a changed phone; after 50 tries one random unit changes).
  With a small token SD this conditioning makes phone errors within a token underdispersed
  and the fitted ``(1 | token)`` variance is 0 (first validation run; see the W4 report);
* a changed target unit takes the predicted substitution (``त↔ट``, ``भ→ब``,
  ``ि↔ी``, ...) with logit probability logit(0.9) (planted contrast, lacking L1) or
  logit(0.3) (otherwise) + speaker SD 0.5 + L1 SD 0.5 (D1 terms); otherwise a random
  grapheme of its class;
* SCHWA_FINAL: an erroneous T token (``token_role`` = T) gets a final ``ु`` with logit
  probability logit(0.5) (planted, lacking L1) or logit(0.05) + word SD 0.5 + speaker SD 0.3
  + L1 SD 0.3 (s1 terms);
* insertions: filler ``अ``/``ए`` after 2 % of words, ``तो`` after 1 %; exact
  splits of 0.5 % of correct words; 0.4 % empty and 0.3 % over-long
  hypotheses (utterance exclusions).

Scenario ``null``: every beta_c = 0. Scenario ``planted``: beta = log 3 for
CORONAL_NE, VLEN and SCHWA_FINAL; BREATHY stays 0 (unplanted control).
"""

from __future__ import annotations

import gzip
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import hindi_phones as hp
from salproj import phonology as ph
from salproj.analysis import SEED, SYSTEMS
from salproj.analysis import meta as M
from salproj.analysis.provenance import sha256_file
from salproj.g2p import CONS, INDEP_VOWELS, NUKTA, NUKTA_CONS, VOWEL_SIGNS, G2PError, g2p_word

BASE_ERR = {"indicconformer-600m-ctc": 0.15, "indicconformer-600m-rnnt": 0.14,
            "whisper-large-v3": 0.28, "mms-1b-all": 0.30}
PLANTED = {"null": {}, "planted": {"CORONAL_NE": math.log(3), "VLEN": math.log(3),
                                   "SCHWA_FINAL": math.log(3)}}
SIM_CONTRASTS = ("CORONAL_NE", "BREATHY", "VLEN")

_N = unicodedata.normalize
PRED = {  # predicted substitution, grapheme level
    "CORONAL_NE": {"त": "ट", "ट": "त", "थ": "ठ", "ठ": "थ", "द": "ड", "ड": "द", "ध": "ढ", "ढ": "ध",
                   "च": "स", "छ": "स", "ज": "ज" + NUKTA, "झ": "ज" + NUKTA},
    "BREATHY": {"भ": "ब", "ध": "द", "ढ": "ड", "झ": "ज", "घ": "ग"},
    "VLEN": {"ि": "ी", "ी": "ि", "ु": "ू", "ू": "ु", "इ": "ई", "ई": "इ", "उ": "ऊ", "ऊ": "उ"},
}
TARGETS = {
    "CORONAL_NE": {hp.canon(x) for x in ph.CONTRAST_BY_ID["CORONAL_NE"].targets},
    "BREATHY": {hp.canon(x) for x in ph.CONTRAST_BY_ID["BREATHY"].targets},
    "VLEN": {hp.canon(x) for x in ("ɪ", "iː", "ʊ", "uː")},
}
CONS_POOL = list("कगपबमनरलसहवयतदटडचज")
MATRA_POOL = list("ािीुूेैोौ")
VOWEL_POOL = list("अआइईउऊएओ")


def units(word: str) -> list[tuple[str, str, str | None]]:
    """Split a word into (grapheme, kind, phone) units; kind: cons / matra / vowel / other."""
    out: list[tuple[str, str, str | None]] = []
    w = _N("NFC", word)
    k = 0
    while k < len(w):
        ch = w[k]
        if ch in CONS:
            if k + 1 < len(w) and w[k + 1] == NUKTA:
                nc = NUKTA_CONS.get(ch)
                out.append((ch + NUKTA, "cons", hp.canon(nc) if nc else None))
                k += 2
                continue
            out.append((ch, "cons", hp.canon(CONS[ch])))
        elif ch in VOWEL_SIGNS:
            out.append((ch, "matra", hp.canon(VOWEL_SIGNS[ch][0])))
        elif ch in INDEP_VOWELS:
            out.append((ch, "vowel", hp.canon(INDEP_VOWELS[ch][0])))
        else:
            out.append((ch, "other", None))
        k += 1
    return out


def unit_targets(us, idx: int) -> list[str]:
    g, kind, p = us[idx]
    if p is None or kind == "other":
        return []
    out = []
    for c in SIM_CONTRASTS:
        if p in TARGETS[c] and g in PRED[c]:
            if c == "VLEN" and idx == len(us) - 1:
                continue  # VLEN targets are non-final
            out.append(c)
    return out


def background(g: str, kind: str, rng) -> str:
    if kind == "cons":
        pool = [x for x in CONS_POOL if x != g]
        return pool[rng.integers(len(pool))]
    if kind == "matra":
        if rng.random() < 0.1:
            return ""
        pool = [x for x in MATRA_POOL if x != g]
        return pool[rng.integers(len(pool))]
    pool = [x for x in VOWEL_POOL if x != g]
    return pool[rng.integers(len(pool))]


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _expit(x: float) -> float:
    return 1 / (1 + math.exp(-x))


_NONSTART = set(VOWEL_SIGNS) | {NUKTA, "्", "ं", "ँ", "ः"}


def _split(w: str) -> tuple[str, str]:
    """Cut a word near its middle at a position where the right part can start a word."""
    cut = len(w) // 2
    while cut < len(w) and w[cut] in _NONSTART:
        cut += 1
    return w[:cut], w[cut:]


def _schwa_role(word: str) -> str:
    try:
        g = g2p_word(word)
    except G2PError:
        return ""
    return ph.token_role(word, list(g.phones)) or ""


class Simulator:
    def __init__(self, refs: pd.DataFrame, spk: pd.DataFrame, scenario: str, seed: int,
                 system: str):
        if scenario not in PLANTED:
            raise ValueError(scenario)
        self.refs, self.spk, self.scenario, self.system = refs, spk, scenario, system
        self.beta = PLANTED[scenario]
        self.rng = np.random.default_rng(seed)
        st = M.status_table()
        self.lack = {(r.l1, r.contrast): r.status == "lack" for r in st.itertuples()}
        sp = sorted(spk.speaker_id)
        l1s = sorted(spk.l1_iso.unique())
        r = self.rng
        self.u_s = dict(zip(sp, r.normal(0, 0.5, len(sp)), strict=True))
        self.c_s = dict(zip(sp, r.normal(0, 0.2, len(sp)), strict=True))
        self.d_s = dict(zip(sp, r.normal(0, 0.3, len(sp)), strict=True))
        self.v_w: dict[str, float] = {}
        self.a_l = dict(zip(l1s, r.normal(0, 0.3, len(l1s)), strict=True))
        self.b_l = dict(zip(l1s, r.normal(0, 0.3, len(l1s)), strict=True))
        self.e_l = dict(zip(l1s, r.normal(0, 0.2, len(l1s)), strict=True))
        self.g_s = dict(zip(sp, r.normal(0, 0.15, len(sp)), strict=True))
        self.ps_s = dict(zip(sp, r.normal(0, 0.5, len(sp)), strict=True))
        self.ps_l = dict(zip(l1s, r.normal(0, 0.5, len(l1s)), strict=True))
        self.es_s = dict(zip(sp, r.normal(0, 0.3, len(sp)), strict=True))
        self.es_l = dict(zip(l1s, r.normal(0, 0.3, len(l1s)), strict=True))
        self.x_w: dict[str, float] = {}
        self.ew: dict[str, float] = {}
        self.p_gl: dict[tuple[str, str], float] = {}
        self.base = BASE_ERR[system]

    def _sub_word(self, word: str, sp: str, l1: str) -> str:
        r = self.rng
        us = units(word)
        changeable = [k for k, u in enumerate(us) if u[1] != "other" and u[2] is not None]
        if not changeable:
            return word + "ा"
        # SCHWA_FINAL epenthesis
        if _schwa_role(word) == "T":
            planted = "SCHWA_FINAL" in self.beta and self.lack.get((l1, "SCHWA_FINAL"), False)
            if word not in self.ew:
                self.ew[word] = r.normal(0, 0.5)
            eta = _logit(0.5 if planted else 0.05) + self.ew[word] + self.es_s[sp] + self.es_l[l1]
            if r.random() < _expit(eta):
                return word + "ु"
        if word not in self.v_w:
            self.v_w[word] = r.normal(0, 0.3)
        tgs = [unit_targets(us, k) for k in range(len(us))]
        for k in changeable:
            if (us[k][0], l1) not in self.p_gl:
                self.p_gl[(us[k][0], l1)] = r.normal(0, 0.2)
        changed = False
        for _ in range(50):
            w_t = r.normal(0, 1.5)
            base = _logit(0.25) + w_t + self.v_w[word] + self.d_s[sp] + self.e_l[l1]
            out = [u[0] for u in us]
            for k in changeable:
                tg = tgs[k]
                eta = base + self.p_gl[(us[k][0], l1)]
                if tg:
                    eta += 0.3 + self.b_l[l1] + self.c_s[sp]
                    eta += sum(self.beta.get(c, 0.0) for c in tg if self.lack.get((l1, c), False))
                if r.random() >= _expit(eta):
                    continue
                changed = True
                g, kind, _ = us[k]
                if tg:
                    c = tg[0]
                    planted = c in self.beta and self.lack.get((l1, c), False)
                    pe = _logit(0.9 if planted else 0.3) + self.ps_s[sp] + self.ps_l[l1]
                    if r.random() < _expit(pe):
                        out[k] = PRED[c][g]
                        continue
                out[k] = background(g, kind, r)
            if changed:
                break
        if not changed:
            k = changeable[r.integers(len(changeable))]
            out[k] = background(us[k][0], us[k][1], r)
        new = "".join(out)
        if not new or new[0] in VOWEL_SIGNS:  # keep it well-formed
            new = "अ" + new
        return new if new != word else word + "ा"

    def hyp(self, text: str, sp: str, l1: str) -> str:
        r = self.rng
        words = text.split()
        u = r.random()
        if u < 0.004:
            return ""
        if u < 0.007:
            return " ".join(words * 4)
        out: list[str] = []
        for w in words:
            if w not in self.x_w:
                self.x_w[w] = r.normal(0, 0.5)
            p = _expit(_logit(self.base) + self.u_s[sp] + self.a_l[l1] + self.x_w[w]
                       + self.g_s[sp] * (len(units(w)) - 6) / 3)
            if r.random() < p:
                k = r.random()
                if k < 0.06:
                    pass  # deletion
                elif k < 0.09 and len(w) >= 4:  # fuzzy split with one change
                    a, b = _split(w)
                    out += [a, self._sub_word(b, sp, l1)] if b else [self._sub_word(w, sp, l1)]
                elif k < 0.10:
                    out.append("ok")
                elif k < 0.11:
                    out.append("ा" + w)
                else:
                    out.append(self._sub_word(w, sp, l1))
            else:
                if r.random() < 0.005 and len(w) >= 4:  # exact split
                    a, b = _split(w)
                    out += [a, b] if b else [w]
                else:
                    out.append(w)
            v = r.random()
            if v < 0.02:
                out.append("अ" if r.random() < 0.5 else "ए")
            elif v < 0.03:
                out.append("तो")
        return " ".join(out)


def simulate(refs_path: Path, out_dir: Path, scenario: str, seed: int = SEED,
             systems=SYSTEMS, limit: int | None = None) -> Path:
    """Write ``<out_dir>/<system>.jsonl.gz`` (+ ``.meta.json``) and ``decode_lock.csv``."""
    refs = pd.read_parquet(refs_path)
    if limit:
        refs = refs.head(limit)
    spk = M.speakers()
    l1_of = dict(zip(spk.speaker_id, spk.l1_iso, strict=True))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = []
    for k, system in enumerate(systems):
        sim = Simulator(refs, spk, scenario, seed * 1000 + k, system)
        path = out_dir / f"{system}.jsonl.gz"
        with gzip.GzipFile(path, "wb", mtime=0) as gz:
            for r in refs.itertuples():
                sp = str(r.sp_id)
                rec = {"utt_id": f"sim{r.row:05d}", "speaker_id": sp,
                       "duration": float(r.duration), "scenario": r.scenario,
                       "ref_verbatim": r.verbatim, "ref_normalized": r.normalized,
                       "ref_text": r.text, "hyp": sim.hyp(r.text, sp, l1_of[sp])}
                gz.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
        Path(str(path) + ".meta.json").write_text(json.dumps(
            {"simulated": True, "scenario": scenario, "seed": seed * 1000 + k, "system": system,
             "base_error": BASE_ERR[system], "planted_log_or": PLANTED[scenario],
             "n_utts": len(refs)}, indent=2) + "\n")
        lock.append({"file": path.name, "sha256": sha256_file(path)})
    lp = out_dir / "decode_lock.csv"
    with open(lp, "w", encoding="utf-8") as f:
        f.write(f"# SIMULATED decodes (scenario={scenario}, seed={seed}); not real ASR output\n")
        pd.DataFrame(lock).to_csv(f, index=False)
    return lp
