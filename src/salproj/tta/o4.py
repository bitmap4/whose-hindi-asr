"""O4 automatic phone check (docs/acoustic_check.md, run-time changes in its section 10).

Steps (all automatic; nobody listens to or labels any item):

  symbols    (local)        write results/tta/o4_symbol_map.csv (before the recogniser runs)
  native     (local)        native-speaker tokens of the sampled words (baseline items)
  recognise  (sal env, GPU) wav2vec2 XLSR espeak phone recogniser on segment 1 (target word with one
                            word of context); forced alignment of the G2P phones gives the target
                            interval; the recognised phone is the greedy phone whose frames overlap
                            that interval most (+-1 frame)
  allosaurus (CPU)          the same with Allosaurus (sensitivity), on the same target interval
  measures   (CPU)          Praat measures through Parselmouth on the target interval
  tables     (local)        category shares with Wilson CIs, agreement, measure medians

The sample itself comes from `python -m salproj.analysis check-sample` (salproj.analysis.phonecheck).
"""

from __future__ import annotations

import argparse
import csv
import math
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data

RECOG = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
FRAME_S = 0.02
OUT = Path("outputs/tta/o4")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


# Recogniser symbol -> project phone (salproj.hindi_phones). Values in parentheses are not project
# phones: they are kept as raw labels (category "other") and reported on their own, because the prereg
# names them as the merged realisation (alveolar stops for CORONAL_NE, plain i/u for VLEN).
RECOG_TO_PROJECT = {
    "p": "p", "pʰ": "pʰ", "ph": "pʰ", "b": "b", "bʰ": "bʱ",
    "t̪": "t̪", "tʰ": "t̪ʰ", "t": "t(alv)", "d": "d(alv)", "ð": "d̪", "dʰ": "d̪ʱ",
    "ʈ": "ʈ", "ʈʰ": "ʈʰ", "ɖ": "ɖ", "ɖʰ": "ɖʱ",
    "k": "k", "kʰ": "kʰ", "kh": "kʰ", "ɡ": "ɡ", "ɡʰ": "ɡʱ", "q": "q",
    "tʃ": "tʃ", "tS": "tʃ", "tʃʰ": "tʃʰ", "tɕ": "tʃ", "dʒ": "dʒ", "dZ": "dʒ", "dʑ": "dʒ", "ts": "ts",
    "s": "s", "ʃ": "ʃ", "ʂ": "ʂ", "ɕ": "ʃ", "z": "z", "ʒ": "ʒ", "ʑ": "ʒ", "f": "f", "x": "x",
    "ɣ": "ɣ", "h": "ɦ", "v": "ʋ", "ʋ": "ʋ", "w": "ʋ", "β": "ʋ",
    "m": "m", "n": "n", "ɳ": "ɳ", "ɲ": "ɲ", "ŋ": "ŋ", "l": "l", "ɭ": "l",
    "r": "r", "ɾ": "r", "ɹ": "r", "ɽ": "ɽ", "j": "j",
    "ə": "ə", "ɐ": "ə", "ʌ": "ə", "aː": "aː", "a": "aː", "ɑː": "aː", "ɑ": "aː", "ä": "aː",
    "iː": "iː", "i": "i(plain)", "ɪ": "ɪ", "uː": "uː", "u": "u(plain)", "ʊ": "ʊ",
    "eː": "eː", "e": "eː", "ɛ": "ɛ", "ɛː": "ɛː", "oː": "oː", "o": "oː", "ɔ": "ɔ", "ɔː": "ɔː",
    "ã": "ãː", "ɑ̃": "ãː", "ẽ": "ẽː", "õ": "õː", "ɔ̃": "ɔ̃", "ɛ̃": "ɛ̃", "ɐ̃": "ə̃",
    "ĩ": "ĩ(plain)", "ũ": "ũ(plain)",
}
# Project phone -> recogniser symbol used as the forced-alignment target.
PROJECT_TO_RECOG = {
    "p": "p", "pʰ": "pʰ", "b": "b", "bʱ": "bʰ", "t̪": "t̪", "t̪ʰ": "tʰ", "d̪": "d", "d̪ʱ": "dʰ",
    "ʈ": "ʈ", "ʈʰ": "ʈʰ", "ɖ": "ɖ", "ɖʱ": "ɖʰ", "k": "k", "kʰ": "kʰ", "ɡ": "ɡ", "ɡʱ": "ɡʰ", "q": "q",
    "tʃ": "tʃ", "tʃʰ": "tʃʰ", "dʒ": "dʒ", "dʒʱ": "dʒ", "s": "s", "ʃ": "ʃ", "ʂ": "ʂ", "z": "z",
    "ʒ": "ʒ", "f": "f", "x": "x", "ɣ": "ɣ", "ɦ": "h", "ʋ": "ʋ", "m": "m", "n": "n", "ɳ": "ɳ",
    "ɲ": "ɲ", "ŋ": "ŋ", "l": "l", "r": "ɾ", "ɽ": "ɽ", "ɽʱ": "ɽ", "j": "j",
    "ə": "ə", "aː": "aː", "ɪ": "ɪ", "iː": "iː", "ʊ": "ʊ", "uː": "uː", "eː": "eː", "ɛ": "ɛ",
    "ɛː": "ɛː", "oː": "oː", "ɔ": "ɔ", "ɔː": "ɔː",
    "ãː": "ã", "ə̃": "ɐ̃", "ɪ̃": "ĩ", "ĩː": "ĩ", "ʊ̃": "ũ", "ũː": "ũ", "ẽː": "ẽ", "õː": "õ",
    "ɛ̃": "ɛ̃", "ɛ̃ː": "ɛ̃", "ɔ̃": "ɔ̃", "ɔ̃ː": "ɔ̃",
}
SPECIAL = {"t(alv)", "d(alv)", "i(plain)", "u(plain)", "ĩ(plain)", "ũ(plain)", "ts"}
R2P = {nfc(k): v for k, v in RECOG_TO_PROJECT.items()}
P2R = {nfc(k): nfc(v) for k, v in PROJECT_TO_RECOG.items()}


def to_project(sym: str) -> str:
    """Recogniser (or Allosaurus) symbol -> project phone, raw label, or the symbol itself."""
    if not sym:
        return ""
    return R2P.get(nfc(sym), nfc(sym))


def cmd_symbols(a) -> None:
    out = Path("results/tta/o4_symbol_map.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["direction", "from", "to", "special"])
        for k, v in RECOG_TO_PROJECT.items():
            w.writerow(["recogniser_to_project", nfc(k), nfc(v), int(v in SPECIAL)])
        for k, v in PROJECT_TO_RECOG.items():
            w.writerow(["project_to_recogniser", nfc(k), nfc(v), 0])
    data.write_meta(out, step="o4_symbols", recogniser=RECOG)
    print(f"wrote {out}")


# ---------------------------------------------------------------------------
# native baseline items
# ---------------------------------------------------------------------------
def cmd_native(a) -> None:
    """All tokens of the sampled (non-filler) words said by Hindi-L1 speakers, at most 10 per word,
    with the same phone index; the target phone must be the same phone."""
    from salproj.analysis import NATIVE_L1
    from salproj.analysis import meta as M
    from salproj.analysis.build import PassData
    from salproj.analysis.phonecheck import add_verbatim_index

    key = pd.read_csv(OUT / "check_key.csv", dtype={"speaker": str})
    pdx = PassData(Path(a.run_dir), "primary", M.speakers())
    tok = pdx.tokens[pdx.tokens.l1 == NATIVE_L1]
    ph = pdx.phones
    rows = []
    rng = np.random.default_rng(2026)
    for r in key[key.filler == 0].drop_duplicates(["word", "j", "contrast"]).itertuples():
        cand = tok[tok.word == r.word]
        cand = cand.iloc[rng.permutation(len(cand))[:10]]
        for t in cand.itertuples():
            p = ph[(ph.tok == t.tok) & (ph.j == r.j)]
            if len(p) != 1 or nfc(p.phone.iloc[0]) != nfc(r.phone):
                continue
            rows.append({"item": f"N_{r.item}_{len(rows):04d}", "utt_id": t.utt_id, "tok": t.tok, "i": t.i,
                         "word": t.word, "j": r.j, "phone": r.phone, "hyp": p.hyp.iloc[0],
                         "asr_hyp_word": t.hyp, "contrast": r.contrast, "l1": NATIVE_L1, "L": np.nan,
                         "speaker": t.speaker, "filler": 2, "stratum": f"{r.contrast}|native",
                         "quota": np.nan, "shortfall": np.nan})
    nat = pd.DataFrame(rows)
    nat = add_verbatim_index(nat, Path("results/decodes"), "lahaja-m3-ctc") if len(nat) else nat
    nat.to_csv(OUT / "native_key.csv", index=False)
    pd.concat([key[["utt_id"]], nat[["utt_id"]]]).drop_duplicates().to_csv(OUT / "align_utts.csv", index=False)
    print(f"{len(nat)} native baseline items from {nat.word.nunique() if len(nat) else 0} words")


# ---------------------------------------------------------------------------
# recogniser
# ---------------------------------------------------------------------------
def item_table() -> pd.DataFrame:
    key = pd.read_csv(OUT / "check_key.csv", dtype={"speaker": str})
    nat_p = OUT / "native_key.csv"
    if nat_p.exists():
        key = pd.concat([key, pd.read_csv(nat_p, dtype={"speaker": str})], ignore_index=True)
    return key


def segment_words(r, tim: pd.DataFrame, dur: float):
    """(start, end, words, target_word_position) of segment 1, or None (no timing for the word)."""
    from salproj.analysis.phonecheck import context_window

    t = tim[tim.utt_id == r.utt_id]
    v = int(r.v_index)
    win = context_window(t, v, dur)
    if win is None:
        return None
    vw = r.verbatim_norm.split()
    idx = [k for k in (v - 1, v, v + 1) if 0 <= k < len(vw) and k in set(t.word_index)]
    words = [r.word if k == v else vw[k] for k in idx]
    return win[0], win[1], words, idx.index(v)


def vowel_span(spans, owner, phones, ti: int, step: int):
    """(start, end) frames of the nearest vowel before (step -1) or after (+1) position ti in the
    same word, or None."""
    from salproj import hindi_phones as hp

    q = ti + step
    while 0 <= q < len(spans) and owner[q][0] == owner[ti][0]:
        kk, jj = owner[q]
        if hp.is_vowel(phones[kk][jj]):
            # CTC spikes: the vowel runs to the first frame of the next phone
            end = spans[q + 1].start if q + 1 < len(spans) else spans[q].end
            return spans[q].start, max(end, spans[q].end)
        q += step
    return None


def load_recogniser():
    """Feature extractor, model, vocabulary (NFC symbol -> id), inverse and blank id. The phoneme
    tokenizer class needs `phonemizer` (espeak), which only maps text to phones; the recogniser's
    symbols come from its vocab.json, so the tokenizer is not loaded."""
    import json

    from huggingface_hub import hf_hub_download
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    fe = Wav2Vec2FeatureExtractor.from_pretrained(RECOG)
    model = Wav2Vec2ForCTC.from_pretrained(RECOG).to("cuda").eval()
    with open(hf_hub_download(RECOG, "vocab.json"), encoding="utf-8") as f:
        vocab = {nfc(k): v for k, v in json.load(f).items()}
    inv = {v: k for k, v in vocab.items()}
    return fe, model, vocab, inv, vocab["<pad>"]


def cmd_recognise(a) -> None:
    import torch
    import torchaudio.functional as F

    from salproj.g2p import safe_phones_of

    t0 = time.time()
    proc, model, vocab, inv, blank = load_recogniser()
    key = item_table()
    tim = pd.read_csv(OUT / "timings.csv")
    audio = dict(data.iter_audio(a.parquet_dir, set(key.utt_id)))
    rows = []
    for r in key.itertuples():
        wav = audio[r.utt_id]
        dur = len(wav) / data.SAMPLE_RATE
        seg = segment_words(r, tim, dur)
        rec = {"item": r.item, "segment": "context" if seg else "none"}
        if seg is None:
            rows.append(rec)
            continue
        s0, s1, words, pos = seg
        phones = [list(safe_phones_of(w)) for w in words]
        if len(phones[pos]) <= r.j or nfc(phones[pos][r.j]) != nfc(r.phone):
            rows.append({**rec, "status": "g2p_mismatch"})
            continue
        flat, owner = [], []
        for k, ps in enumerate(phones):
            for jj, p in enumerate(ps):
                sym = P2R.get(nfc(p))
                if sym is None or sym not in vocab:
                    continue
                flat.append(vocab[sym])
                owner.append((k, jj))
        if (pos, r.j) not in owner:
            rows.append({**rec, "status": "target_unmapped"})
            continue
        x = wav[int(s0 * data.SAMPLE_RATE):int(s1 * data.SAMPLE_RATE)]
        with torch.inference_mode():
            iv = proc(x, sampling_rate=data.SAMPLE_RATE, return_tensors="pt").input_values.to("cuda")
            em = torch.log_softmax(model(iv).logits.float(), -1).cpu()
        T = em.shape[1]
        if T < len(flat):
            rows.append({**rec, "status": "too_short"})
            continue
        ali, scores = F.forced_align(em, torch.tensor([flat], dtype=torch.int32), blank=blank)
        spans = F.merge_tokens(ali[0], scores[0].exp())
        ti = owner.index((pos, r.j))
        sp = spans[ti]
        # greedy recognition: runs of the same non-blank argmax symbol
        g = em[0].argmax(-1).numpy()
        runs, k = [], 0
        while k < T:
            m = k
            while m + 1 < T and g[m + 1] == g[k]:
                m += 1
            if g[k] != blank:
                runs.append((inv[int(g[k])], k, m + 1))
            k = m + 1
        lo, hi = sp.start - 1, sp.end + 1
        best, best_ov = "", 0
        for sym, b, e in runs:
            ov = min(e, hi) - max(b, lo)
            if ov > best_ov:
                best, best_ov = sym, ov
        # neighbour vowel intervals for the acoustic measures (preceding and following vowel of target)
        def ext(span, nxt, s0=s0):
            """Phone interval (absolute seconds) from its first frame to the next phone's first frame."""
            return s0 + span[0] * FRAME_S, s0 + (nxt if nxt is not None else span[1]) * FRAME_S

        nxt_start = spans[ti + 1].start if ti + 1 < len(spans) else None
        pv, fv = vowel_span(spans, owner, phones, ti, -1), vowel_span(spans, owner, phones, ti, +1)
        rows.append({**rec, "status": "ok", "seg_start": round(s0, 3), "seg_end": round(s1, 3),
                     "t_start": round(ext((sp.start, sp.end), nxt_start)[0], 3),
                     "t_end": round(ext((sp.start, sp.end), nxt_start)[1], 3),
                     "fa_score": round(float(sp.score), 4), "recog_symbol": best,
                     "recog_phone": to_project(best),
                     "prev_v_start": None if pv is None else round(s0 + pv[0] * FRAME_S, 3),
                     "prev_v_end": None if pv is None else round(s0 + pv[1] * FRAME_S, 3),
                     "next_v_start": None if fv is None else round(s0 + fv[0] * FRAME_S, 3),
                     "next_v_end": None if fv is None else round(s0 + fv[1] * FRAME_S, 3),
                     "transcript": " ".join(inv[t] for t in flat)})
    out = OUT / "recognised.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    data.write_meta(out, step="o4_recognise", model=RECOG,
                    revision=getattr(model.config, "_commit_hash", None), n_items=len(rows),
                    seconds=round(time.time() - t0, 1))
    print(f"recognised {len(rows)} items in {time.time() - t0:.0f} s")


def cmd_allosaurus(a) -> None:
    """Allosaurus universal recogniser on segment 1, phone at the espeak target interval."""
    import tempfile
    import wave

    from allosaurus.app import read_recognizer

    t0 = time.time()
    rec = pd.read_csv(OUT / "recognised.csv")
    key = item_table().set_index("item")
    ok = rec[rec.status == "ok"]
    audio = dict(data.iter_audio(a.parquet_dir, set(key.loc[ok.item, "utt_id"])))
    model = read_recognizer()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for r in ok.itertuples():
            wav = audio[key.at[r.item, "utt_id"]]
            x = wav[int(r.seg_start * data.SAMPLE_RATE):int(r.seg_end * data.SAMPLE_RATE)]
            p = Path(tmp) / "seg.wav"
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(data.SAMPLE_RATE)
                w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            out = model.recognize(str(p), timestamp=True)
            lo, hi = r.t_start - r.seg_start - FRAME_S, r.t_end - r.seg_start + FRAME_S
            best, best_ov = "", 0.0
            for line in out.splitlines():
                parts = line.split()
                if len(parts) != 3:
                    continue
                st, du, ph = float(parts[0]), float(parts[1]), parts[2]
                ov = min(st + max(du, FRAME_S), hi) - max(st, lo)
                if ov > best_ov:
                    best, best_ov = ph, ov
            rows.append({"item": r.item, "allo_symbol": best, "allo_phone": to_project(best)})
    o = OUT / "allosaurus.csv"
    pd.DataFrame(rows).to_csv(o, index=False)
    data.write_meta(o, step="o4_allosaurus", model="allosaurus default (uni2005)", n_items=len(rows),
                    seconds=round(time.time() - t0, 1))
    print(f"allosaurus {len(rows)} items in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# acoustic measures
# ---------------------------------------------------------------------------
class Tracks:
    """Praat analyses of one whole utterance (computed once), read inside short target windows. A
    window shorter than an analysis frame would otherwise fail in Praat."""

    def __init__(self, snd):
        self.snd = snd
        self.formant = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5500)
        self.pitch = snd.to_pitch(time_step=0.005, pitch_floor=75, pitch_ceiling=500)
        self.intensity = snd.to_intensity(minimum_pitch=100, time_step=0.005)

    def formant_at(self, n: int, t: float) -> float:
        v = self.formant.get_value_at_time(n, t)
        return math.nan if v is None or math.isnan(v) else float(v)

    def f0(self, t0: float, t1: float) -> float:
        xs = self.pitch.xs()
        f = self.pitch.selected_array["frequency"]
        sel = f[(xs >= t0) & (xs <= t1) & (f > 0)]
        return float(sel.mean()) if len(sel) else math.nan

    def h1h2(self, t0: float, t1: float) -> float:
        """H1-H2 (dB, uncorrected): spectrum amplitudes at F0 and 2 F0 over [t0, t1]."""
        f0 = self.f0(t0 - 0.01, t1 + 0.01)
        if math.isnan(f0):
            return math.nan
        part = self.snd.extract_part(from_time=t0, to_time=t1, preserve_times=False)
        spec = part.to_spectrum()
        nb = spec.get_number_of_bins()
        freqs = np.array([spec.get_frequency_from_bin_number(b + 1) for b in range(nb)])
        re, im = spec.values[0], spec.values[1]
        db = 10 * np.log10(re ** 2 + im ** 2 + 1e-20)

        def peak(f):
            m = (freqs > f * 0.8) & (freqs < f * 1.2)
            return db[m].max() if m.any() else math.nan

        return float(peak(f0) - peak(2 * f0))

    def closure(self, t0: float, t1: float) -> float:
        """1 if the first half of [t0, t1] has >= 20 ms whose intensity is 15 dB below the window peak."""
        xs = np.array(self.intensity.xs())
        v = self.intensity.values[0]
        sel = (xs >= t0) & (xs <= t1)
        w = v[sel]
        if len(w) < 4:
            return math.nan
        low = w < w.max() - 15
        run = best = 0
        for x in low[: max(4, len(low) // 2)]:
            run = run + 1 if x else 0
            best = max(best, run)
        return float(best * 0.005 >= 0.02)


def cmd_measures(a) -> None:
    import parselmouth

    from salproj import hindi_phones as hp

    t0 = time.time()
    rec = pd.read_csv(OUT / "recognised.csv")
    key = item_table().set_index("item")
    ok = rec[rec.status == "ok"].copy()
    ok["utt_id"] = ok.item.map(key.utt_id)
    ok = ok.sort_values(["utt_id", "item"])
    audio = dict(data.iter_audio(a.parquet_dir, set(ok.utt_id)))
    rows, tracks = [], {}
    for r in ok.itertuples():
        k = key.loc[r.item]
        if r.utt_id not in tracks:
            snd = parselmouth.Sound(audio[r.utt_id].astype(np.float64), sampling_frequency=data.SAMPLE_RATE)
            tracks = {r.utt_id: Tracks(snd)}       # one utterance at a time (items are few per utterance)
        tr = tracks[r.utt_id]
        m = {"item": r.item}
        try:
            if k.contrast == "BREATHY" and pd.notna(r.next_v_start):
                m["h1h2_db"] = tr.h1h2(r.next_v_start, r.next_v_start + 0.03)
            elif k.contrast == "CORONAL_NE":
                if nfc(k.phone) in {nfc(x) for x in ("tʃ", "tʃʰ", "dʒ", "dʒʱ")}:
                    m["closure"] = tr.closure(r.t_start, r.t_end)
                elif pd.notna(r.prev_v_start):
                    mid = (r.prev_v_start + r.prev_v_end) / 2
                    off = max(r.prev_v_end - 0.01, mid)
                    m["f3_off_minus_mid_hz"] = tr.formant_at(3, off) - tr.formant_at(3, mid)
            elif k.contrast == "VLEN" and hp.is_vowel(k.phone):
                mid = (r.t_start + r.t_end) / 2
                m["vowel_dur_s"] = r.t_end - r.t_start
                m["f1_hz"], m["f2_hz"] = tr.formant_at(1, mid), tr.formant_at(2, mid)
        except parselmouth.PraatError as e:      # a failed measure is counted, never imputed
            m["error"] = str(e)[:80]
        rows.append(m)
    o = OUT / "measures.csv"
    pd.DataFrame(rows).to_csv(o, index=False)
    data.write_meta(o, step="o4_measures", parselmouth=parselmouth.__version__, n_items=len(rows),
                    seconds=round(time.time() - t0, 1))
    print(f"measures {len(rows)} items in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def cmd_tables(a) -> None:
    from salproj.analysis.phonecheck import CATEGORIES, categorise

    key = item_table()
    rec = pd.read_csv(OUT / "recognised.csv")
    d = key.merge(rec, on="item", how="left")
    allo_p = OUT / "allosaurus.csv"
    if allo_p.exists():
        d = d.merge(pd.read_csv(allo_p), on="item", how="left")
    meas_p = OUT / "measures.csv"
    if meas_p.exists():
        d = d.merge(pd.read_csv(meas_p), on="item", how="left")
    ok = d[d.status == "ok"].copy()
    ok["cat"] = categorise(ok.set_index("item").recog_phone.fillna(""), ok).reindex(ok.item).to_numpy()
    if "allo_phone" in ok:
        ok["cat_allo"] = categorise(ok.set_index("item").allo_phone.fillna(""), ok).reindex(ok.item).to_numpy()
    ok["group"] = np.where(ok.filler == 2, "native", np.where(ok.filler == 1, "filler",
                           np.where(ok.L == 1.0, "error_lack", "error_have")))
    ok["merged_form"] = ok.recog_phone.isin(["t(alv)", "d(alv)"]) & (ok.contrast == "CORONAL_NE") | \
        ok.recog_phone.isin(["i(plain)", "u(plain)", "ĩ(plain)", "ũ(plain)"]) & (ok.contrast == "VLEN")
    rows = []
    for (c, g), x in ok.groupby(["contrast", "group"]):
        n = len(x)
        for src, col in (("espeak", "cat"), ("allosaurus", "cat_allo")):
            if col not in x:
                continue
            for cat in CATEGORIES:
                k = int((x[col] == cat).sum())
                lo, hi = wilson(k, n)
                rows.append({"contrast": c, "group": g, "recogniser": src, "category": cat, "n": n, "k": k,
                             "share": round(k / n, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
        k = int(x.merged_form.sum())
        lo, hi = wilson(k, n)
        rows.append({"contrast": c, "group": g, "recogniser": "espeak", "category": "merged form (alveolar t d, plain i u)",
                     "n": n, "k": k, "share": round(k / n, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
    cats = pd.DataFrame(rows)
    cats.to_csv("results/tta/o4_categories.csv", index=False)
    meas_cols = [c for c in ("h1h2_db", "f3_off_minus_mid_hz", "closure", "vowel_dur_s", "f1_hz", "f2_hz") if c in ok]
    affr = {nfc(x) for x in ("tʃ", "tʃʰ", "dʒ", "dʒʱ")}
    ok["target"] = np.where(ok.contrast == "BREATHY", "all",
                            np.where(ok.contrast != "VLEN", np.where(ok.phone.map(nfc).isin(affr), "affricate", "stop"),
                                     np.where(ok.phone.map(nfc).isin({nfc(x) for x in ("iː", "uː", "ĩː", "ũː")}),
                                              "long", "short")))
    applies = {"h1h2_db": ok.contrast == "BREATHY",
               "f3_off_minus_mid_hz": (ok.contrast == "CORONAL_NE") & (ok.target == "stop"),
               "closure": (ok.contrast == "CORONAL_NE") & (ok.target == "affricate"),
               "vowel_dur_s": ok.contrast == "VLEN", "f1_hz": ok.contrast == "VLEN", "f2_hz": ok.contrast == "VLEN"}
    mrows = []
    for (c, g, tgt), x in ok.groupby(["contrast", "group", "target"]):
        for col in meas_cols:
            xa = x[applies[col].loc[x.index]]
            if len(xa) == 0:
                continue
            v = xa[col].dropna()
            mrows.append({"contrast": c, "group": g, "target": tgt,
                          "measure": col, "n": len(v), "n_failed": int(xa[col].isna().sum()),
                          "median": round(float(v.median()), 3) if len(v) else math.nan,
                          "q1": round(float(v.quantile(0.25)), 3) if len(v) else math.nan,
                          "q3": round(float(v.quantile(0.75)), 3) if len(v) else math.nan})
    pd.DataFrame(mrows).to_csv("results/tta/o4_measures.csv", index=False)
    agree = []
    if "cat_allo" in ok:
        for (c, g), x in ok.groupby(["contrast", "group"]):
            agree.append({"contrast": c, "group": g, "n": len(x), "same_category": round(float((x.cat == x.cat_allo).mean()), 3)})
    pd.DataFrame(agree).to_csv("results/tta/o4_agreement.csv", index=False)
    status = d.groupby(["status"], dropna=False).size().reset_index(name="n")
    status.to_csv("results/tta/o4_status.csv", index=False)
    for p in ("o4_categories", "o4_measures", "o4_agreement", "o4_status"):
        data.write_meta(Path("results/tta") / f"{p}.csv", step="o4_tables", recogniser=RECOG,
                        n_items=len(d), n_ok=len(ok))
    print(status.to_string(index=False))
    print(cats[cats.recogniser == "espeak"].pivot_table(index=["contrast", "group"], columns="category",
                                                         values="share").to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["symbols", "native", "recognise", "allosaurus", "measures", "tables"])
    ap.add_argument("--parquet-dir", default="")
    ap.add_argument("--run-dir", default="outputs/tta/analysis_real")
    a = ap.parse_args()
    {"symbols": cmd_symbols, "native": cmd_native, "recognise": cmd_recognise, "allosaurus": cmd_allosaurus,
     "measures": cmd_measures, "tables": cmd_tables}[a.cmd](a)


if __name__ == "__main__":
    main()
