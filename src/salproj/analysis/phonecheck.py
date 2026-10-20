"""Automatic phone check (W5): token sample, word timings, segments, categories.

Protocol: ``docs/acoustic_check.md``. No human listens or labels. Nothing here is
run on real decodes before the lead approves that protocol. Steps:

1. ``sample``: 300 error tokens from the P1 target rows (T = 1, y = 1) of the
   primary pass, stratified by contrast (equal shares of the confirmatory
   contrasts), by L group (half lack, half have) and by L1 (round robin over
   the L1s of a group in a seeded order), at most ``max_per_speaker`` items per
   speaker, one item per token; plus ``n_fillers`` filler items (T = 1, y = 0:
   the target phone was recognised correctly) spread over the contrasts.
   Seed 2026.
2. ``segments``: from word timings (``scripts/analysis/word_align.py``, CTC
   forced alignment): the target word with one word of context on each side,
   and the full utterance, as input to the phone recogniser and the acoustic
   measures.
3. ``categorise``: the phone that the recogniser aligns to the target ->
   standard / predicted substitute for this speaker / other / deleted.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import hindi_phones as hp
from salproj.align import align
from salproj.analysis import CONFIRMATORY, NATIVE_L1, SEED
from salproj.analysis import meta as M
from salproj.analysis.build import PassData
from salproj.analysis.extract import norm_words, read_decodes

OTHER, DELETED = "other", "deleted"
CATEGORIES = ("standard", "predicted substitute", OTHER, DELETED)
CONTEXT_PAD_S = 0.05


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
def _candidates(pdx: PassData, contrasts, y: int) -> pd.DataFrame:
    ph = pdx.phones
    frames = []
    for c in contrasts:
        lm = M.l_map(c)
        d = ph[ph.p1.astype(bool) & (ph["role_" + c] == "T") & ph.l1.isin(lm)
               & (ph.y_no_single_vowel == y)]
        frames.append(d.assign(contrast=c, L=d.l1.map(lm)))
    return pd.concat(frames, ignore_index=True)


def _round_robin(cands: pd.DataFrame, quota: int, rng, per_speaker: dict, max_per_speaker: int,
                 used_tokens: set) -> list[int]:
    """Indices of ``cands`` picked one at a time over its L1s in a seeded order."""
    l1s = sorted(cands.l1.unique())
    rng.shuffle(l1s)
    pools = {l: list(rng.permutation(cands.index[cands.l1 == l].to_numpy())) for l in l1s}
    picked: list[int] = []
    while len(picked) < quota and any(pools.values()):
        for l in l1s:
            pool = pools[l]
            while pool:
                k = pool.pop()
                r = cands.loc[k]
                if r.tok in used_tokens or per_speaker.get(r.speaker, 0) >= max_per_speaker:
                    continue
                picked.append(k)
                used_tokens.add(r.tok)
                per_speaker[r.speaker] = per_speaker.get(r.speaker, 0) + 1
                break
            if len(picked) >= quota:
                break
    return picked


def sample(run_dir: Path, n: int = 300, n_fillers: int = 30, seed: int = SEED,
           contrasts=CONFIRMATORY, max_per_speaker: int = 3) -> pd.DataFrame:
    """The item table (one row per item)."""
    pdx = PassData(Path(run_dir), "primary", M.speakers())
    rng = np.random.default_rng(seed)
    per_speaker: dict[str, int] = {}
    used: set[str] = set()
    err = _candidates(pdx, contrasts, 1)
    fil = _candidates(pdx, contrasts, 0)
    picks = []
    q_c = [n // len(contrasts) + (k < n % len(contrasts)) for k in range(len(contrasts))]
    for c, qc in zip(contrasts, q_c, strict=True):
        for g, qg in ((1.0, qc - qc // 2), (0.0, qc // 2)):
            d = err[(err.contrast == c) & (err.L == g)]
            idx = _round_robin(d, qg, rng, per_speaker, max_per_speaker, used)
            picks.append(err.loc[idx].assign(filler=0, stratum=f"{c}|L={int(g)}",
                                             quota=qg, shortfall=qg - len(idx)))
    f_c = [n_fillers // len(contrasts) + (k < n_fillers % len(contrasts))
           for k in range(len(contrasts))]
    for c, qc in zip(contrasts, f_c, strict=True):
        d = fil[fil.contrast == c]
        idx = _round_robin(d, qc, rng, per_speaker, max_per_speaker, used)
        picks.append(fil.loc[idx].assign(filler=1, stratum=f"{c}|filler", quota=qc,
                                         shortfall=qc - len(idx)))
    key = pd.concat(picks, ignore_index=True)
    key = key.iloc[rng.permutation(len(key))].reset_index(drop=True)
    key.insert(0, "item", [f"L{k:04d}" for k in range(len(key))])
    tok = pdx.tokens.set_index("tok")
    key["i"] = key.tok.map(tok.i).astype(int)
    key["asr_hyp_word"] = key.tok.map(tok.hyp)
    return key[["item", "utt_id", "tok", "i", "word", "j", "phone", "hyp", "asr_hyp_word",
                "contrast", "l1", "L", "speaker", "filler", "stratum", "quota", "shortfall"]]


def add_verbatim_index(key: pd.DataFrame, decodes_dir: Path, system: str) -> pd.DataFrame:
    """Index of the item's word in the normalised ``verbatim`` (tags removed) word list,
    via ``align`` of the normalised ``text`` to it (C/S ops; SPLIT/MERGE give the first word;
    D gives -1: no word timing, the full utterance only)."""
    recs = {r["utt_id"]: r for r in read_decodes(Path(decodes_dir) / f"{system}.jsonl.gz")}
    out, sent = [], []
    for r in key.itertuples():
        rec = recs[r.utt_id]
        t = norm_words(rec["ref_text"])
        v = norm_words(M.strip_tags(rec["ref_verbatim"]))
        if M.nfc(t[r.i]) != M.nfc(r.word):
            raise ValueError(f"{r.item}: text word {t[r.i]!r} != {r.word!r}")
        tok = align(t, v).tokens[r.i]
        out.append(tok.hyp_indices[0] if tok.op != "D" and tok.hyp_indices else -1)
        sent.append(" ".join(v))
    return key.assign(v_index=out, verbatim_norm=sent)


# ---------------------------------------------------------------------------
# segments
# ---------------------------------------------------------------------------
def _write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def context_window(timings: pd.DataFrame, v_index: int, dur: float) -> tuple[float, float] | None:
    """Start of the previous word to the end of the next word (± 50 ms), clipped to the audio."""
    t = timings.set_index("word_index")
    if v_index < 0 or v_index not in t.index:
        return None
    lo = t.at[v_index - 1, "start"] if v_index - 1 in t.index else t.at[v_index, "start"]
    hi = t.at[v_index + 1, "end"] if v_index + 1 in t.index else t.at[v_index, "end"]
    return max(0.0, lo - CONTEXT_PAD_S), min(dur, hi + CONTEXT_PAD_S)


def export_segments(key: pd.DataFrame, timings: pd.DataFrame,
                    audio: dict[str, tuple[np.ndarray, int]], out_dir: Path) -> pd.DataFrame:
    """``audio``: utt_id -> (waveform, sample rate). Returns the segment log."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for r in key.itertuples():
        x, sr = audio[r.utt_id]
        _write_wav(out_dir / f"{r.item}_utt.wav", x, sr)
        win = context_window(timings[timings.utt_id == r.utt_id], int(r.v_index), len(x) / sr)
        if win is not None:
            a, b = int(win[0] * sr), int(win[1] * sr)
            _write_wav(out_dir / f"{r.item}_context.wav", x[a:b], sr)
        log.append({"item": r.item, "context_start": None if win is None else win[0],
                    "context_end": None if win is None else win[1],
                    "context_segment": win is not None})
    return pd.DataFrame(log)


def read_wav_bytes(b: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(b)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    return x, sr


# ---------------------------------------------------------------------------
# categories
# ---------------------------------------------------------------------------
def categorise(phones: pd.Series, key: pd.DataFrame) -> pd.Series:
    """Recognised phone per item (empty: none aligned) -> category for the item's speaker
    (D1 rule: L = 0 speakers use the union of the lacking L1s' predicted sets)."""
    subs = M.substitutions()
    k = key.set_index("item")
    out = {}
    for item, p in phones.items():
        r = k.loc[item]
        p = "" if pd.isna(p) else str(p).strip()
        if p and hp.is_phone(p):
            p = hp.canon(p)
        if not p:
            out[item] = DELETED
            continue
        if p == r.phone:
            out[item] = "standard"
            continue
        lm = M.l_map(r.contrast)
        if r.l1 != NATIVE_L1 and lm.get(r.l1) == 1.0:
            pred = subs.get((r.l1, r.contrast, r.phone), frozenset())
        else:
            pred = frozenset().union(*[subs.get((x, r.contrast, r.phone), frozenset())
                                       for x, v in lm.items() if v == 1.0])
        out[item] = "predicted substitute" if p in pred else OTHER
    return pd.Series(out)
