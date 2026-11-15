"""Prosody (proposal, analysis plan step 8): rhythm metrics and speech rate per speaker, and their
relation to word-split and word-merge errors of the primary system (M3 CTC).

  align    (sal env, GPU)  phone forced alignment of every LAHAJA utterance: the G2P phones of the
                           `verbatim` words (tags removed) on the emissions of the wav2vec2 XLSR espeak
                           phone recogniser (salproj.tta.o4 symbol map); plus 10 ms frame energy
  metrics  (local)         per utterance and speaker: %V, deltaC (Ramus et al. 1999), nPVI-V (Grabe and
                           Low 2002), speech rate (vowels per second of speech); then Spearman correlations
                           with the split + merge rate, Dravidian versus other non-native L1s, and an OLS

Phone intervals: CTC alignments are spiky, so a phone runs from its first frame to the first frame of
the next phone, cut at the start of a pause. A pause is a run of >= 150 ms of 10 ms frames whose energy
is more than 30 dB below the utterance maximum. Intervals never cross a pause or an utterance edge.
The proposal names the MMS aligner; MMS-1b-all aligns characters, not phones, and Hindi spelling hides
the deleted schwas, so the phone recogniser is used for both the O4 check and this analysis.
"""

from __future__ import annotations

import argparse
import math
import time
import unicodedata
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data

OUT = Path("outputs/tta/prosody")
PAUSE_S, PAUSE_DB, HOP_S = 0.15, 30.0, 0.01
DRAVIDIAN = ("kan", "mal", "tam", "tel")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def cmd_align(a) -> None:
    import torch
    import torchaudio.functional as F
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    from salproj.analysis import meta as M
    from salproj.analysis.extract import norm_words
    from salproj.g2p import safe_phones_of
    from salproj.tta.o4 import FRAME_S, P2R, RECOG

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    proc = AutoProcessor.from_pretrained(RECOG)
    model = Wav2Vec2ForCTC.from_pretrained(RECOG).to("cuda").eval()
    vocab = {nfc(k): v for k, v in proc.tokenizer.get_vocab().items()}
    blank = proc.tokenizer.pad_token_id
    meta = data.load_meta(a.parquet_dir).set_index("utt_id")
    ids = sorted(meta.index)[a.shard::a.nshards]
    rows, energy, skipped = [], [], []
    for uid, wav in data.iter_audio(a.parquet_dir, set(ids)):
        words = norm_words(M.strip_tags(meta.at[uid, "verbatim"]))
        flat, owner = [], []
        for k, w in enumerate(words):
            for jj, p in enumerate(safe_phones_of(w)):
                sym = P2R.get(nfc(p))
                if sym is not None and sym in vocab:
                    flat.append(vocab[sym])
                    owner.append((k, jj, p))
        hop = int(HOP_S * data.SAMPLE_RATE)
        fr = wav[: len(wav) // hop * hop].reshape(-1, hop)
        db = 10 * np.log10((fr.astype(np.float64) ** 2).mean(1) + 1e-12)
        energy.append({"utt_id": uid, "db": " ".join(f"{x:.1f}" for x in db)})
        if not flat:
            skipped.append(uid)
            continue
        with torch.inference_mode():
            iv = proc(wav, sampling_rate=data.SAMPLE_RATE, return_tensors="pt").input_values.to("cuda")
            em = torch.log_softmax(model(iv).logits.float(), -1).cpu()
        if em.shape[1] < len(flat):
            skipped.append(uid)
            continue
        ali, sc = F.forced_align(em, torch.tensor([flat], dtype=torch.int32), blank=blank)
        spans = F.merge_tokens(ali[0], sc[0].exp())
        for (k, jj, p), s in zip(owner, spans, strict=True):
            rows.append({"utt_id": uid, "word_index": k, "j": jj, "phone": p, "start": round(s.start * FRAME_S, 3),
                         "end": round(s.end * FRAME_S, 3), "score": round(float(s.score), 3)})
    p = OUT / f"phones-{a.shard}.csv.gz"
    pd.DataFrame(rows).to_csv(p, index=False)
    pd.DataFrame(energy).to_csv(OUT / f"energy-{a.shard}.csv.gz", index=False)
    data.write_meta(p, step="prosody_align", model=RECOG, n_utts=len(ids), skipped=skipped,
                    seconds=round(time.time() - t0, 1))
    print(f"aligned {len(ids) - len(skipped)} of {len(ids)} utts in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def pauses(db: np.ndarray) -> list[tuple[float, float]]:
    low = db < db.max() - PAUSE_DB
    out, k = [], 0
    while k < len(low):
        if low[k]:
            m = k
            while m + 1 < len(low) and low[m + 1]:
                m += 1
            if (m + 1 - k) * HOP_S >= PAUSE_S:
                out.append((k * HOP_S, (m + 1) * HOP_S))
            k = m + 1
        else:
            k += 1
    return out


def utterance_intervals(ph: pd.DataFrame, db: np.ndarray):
    """Vocalic and consonantal intervals (lists of durations per inter-pause unit) and speech time."""
    from salproj import hindi_phones as hp

    ps = pauses(db)
    end_utt = len(db) * HOP_S
    st = ph.start.to_numpy()
    nxt = np.r_[st[1:], end_utt]
    units: list[list[tuple[str, float]]] = [[]]
    for k in range(len(ph)):
        s, e = st[k], nxt[k]
        cut = None
        for p0, p1 in ps:
            if s <= p0 < e:
                cut = p0
                break
            if p0 <= s < p1:
                s = p1        # phone spike inside a pause edge: start after it
        e2 = cut if cut is not None else e
        if e2 > s:
            units[-1].append(("V" if hp.is_vowel(ph.phone.iloc[k]) else "C", e2 - s))
        if cut is not None:
            units.append([])
    vint, cint, speech = [], [], 0.0
    for u in units:
        if not u:
            continue
        v_u, c_u = [], []
        cur, dur = u[0][0], 0.0
        for kind, d in u:
            speech += d
            if kind == cur:
                dur += d
            else:
                (v_u if cur == "V" else c_u).append(dur)
                cur, dur = kind, d
        (v_u if cur == "V" else c_u).append(dur)
        vint.append(v_u)
        cint.append(c_u)
    return vint, cint, speech


def npvi(v: list[float]) -> list[float]:
    return [abs(a - b) / ((a + b) / 2) for a, b in pairwise(v) if a + b > 0]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    return float(np.corrcoef(rx, ry)[0, 1])


def boot(fn, n: int, draws: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(draws)]
    vals = [v for v in vals if not math.isnan(v)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cmd_metrics(a) -> None:
    from salproj import hindi_phones as hp
    from salproj.analysis.extract import load_pass

    ph = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("phones-*.csv.gz"))], ignore_index=True)
    en = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("energy-*.csv.gz"))], ignore_index=True)
    en = dict(zip(en.utt_id, en.db, strict=True))
    dec = pd.read_json("results/decodes/lahaja-m3-ctc.jsonl.gz", lines=True, dtype={"speaker_id": str})
    spk_of = dict(zip(dec.utt_id, dec.speaker_id, strict=True))
    urows = []
    for uid, g in ph.groupby("utt_id", sort=False):
        g = g.sort_values("start")
        db = np.array([float(x) for x in str(en[uid]).split()])
        vint, cint, speech = utterance_intervals(g, db)
        vflat = [d for u in vint for d in u]
        cflat = [d for u in cint for d in u]
        pv = [x for u in vint for x in npvi(u)]
        urows.append({"utt_id": uid, "speaker_id": spk_of[uid], "n_v": len(vflat), "n_c": len(cflat),
                      "pct_v": 100 * sum(vflat) / max(sum(vflat) + sum(cflat), 1e-9),
                      "delta_c_ms": 1000 * float(np.std(cflat)) if len(cflat) >= 3 else math.nan,
                      "npvi_v": 100 * float(np.mean(pv)) if len(pv) >= 2 else math.nan,
                      "n_vowels": int(sum(hp.is_vowel(p) for p in g.phone)), "speech_s": speech})
    ut = pd.DataFrame(urows)
    ut.to_csv("results/tta/prosody_utterances.csv.gz", index=False)
    sp = ut.groupby("speaker_id").agg(n_utts=("utt_id", "size"), pct_v=("pct_v", "mean"),
                                      delta_c_ms=("delta_c_ms", "mean"), npvi_v=("npvi_v", "mean"),
                                      vowels=("n_vowels", "sum"), speech_s=("speech_s", "sum")).reset_index()
    sp["rate_vps"] = sp.vowels / sp.speech_s
    # split and merge errors of the registered primary pass (M3 CTC, prereg decodes)
    tok = load_pass(Path(a.run_dir), "primary")["tokens"].merge(dec[["utt_id", "speaker_id"]], on="utt_id")
    seg = tok.groupby("speaker_id").agg(n_words=("tok", "size"), n_split=("op", lambda s: int((s == "SPLIT").sum())),
                                        n_merge=("op", lambda s: int((s == "MERGE").sum()))).reset_index()
    seg["split_merge_rate"] = 100 * (seg.n_split + seg.n_merge) / seg.n_words
    meta = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str})[["speaker_id", "l1_iso", "family"]]
    sp = sp.merge(seg, on="speaker_id").merge(meta, on="speaker_id")
    sp.to_csv("results/tta/prosody_speakers.csv", index=False)
    metrics = ["pct_v", "delta_c_ms", "npvi_v", "rate_vps"]
    out = []
    nn = sp[sp.l1_iso != "hin"].dropna(subset=metrics).reset_index(drop=True)
    for scope, d in (("non_native", nn), ("all", sp.dropna(subset=metrics).reset_index(drop=True))):
        y = d.split_merge_rate.to_numpy()
        for m in metrics:
            x = d[m].to_numpy()
            rho = spearman(x, y)
            lo, hi = boot(lambda i, x=x, y=y: spearman(x[i], y[i]), len(d))
            out.append({"analysis": "spearman_vs_split_merge", "scope": scope, "term": m, "n": len(d),
                        "estimate": round(rho, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
        Z = np.column_stack([np.ones(len(d))] + [(d[m] - d[m].mean()) / d[m].std() for m in metrics])

        def ols(i, Z=Z, y=y):
            return np.linalg.lstsq(Z[i], y[i], rcond=None)[0]

        coef = ols(np.arange(len(d)))
        bs = np.array([ols(np.random.default_rng(k).integers(0, len(d), len(d))) for k in range(2000)])
        for t, m in enumerate(["intercept", *metrics]):
            out.append({"analysis": "ols_split_merge_on_z_metrics", "scope": scope, "term": m, "n": len(d),
                        "estimate": round(float(coef[t]), 4), "ci_lo": round(float(np.percentile(bs[:, t], 2.5)), 4),
                        "ci_hi": round(float(np.percentile(bs[:, t], 97.5)), 4)})
    dra = nn.l1_iso.isin(DRAVIDIAN).to_numpy()
    for m in [*metrics, "split_merge_rate"]:
        x = nn[m].to_numpy()

        def diff(i, x=x):
            di, oi = i[dra[i]], i[~dra[i]]
            return float(x[di].mean() - x[oi].mean()) if len(di) and len(oi) else math.nan

        est = diff(np.arange(len(nn)))
        lo, hi = boot(diff, len(nn))
        out.append({"analysis": "dravidian_minus_other_nonnative", "scope": "non_native", "term": m,
                    "n": len(nn), "estimate": round(est, 3), "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
    res = pd.DataFrame(out)
    res.to_csv("results/tta/prosody_tests.csv", index=False)
    by_l1 = sp.groupby("l1_iso")[[*metrics, "split_merge_rate"]].mean().round(3).reset_index()
    by_l1.to_csv("results/tta/prosody_by_l1.csv", index=False)
    for p in ("prosody_speakers.csv", "prosody_tests.csv", "prosody_by_l1.csv", "prosody_utterances.csv.gz"):
        data.write_meta(Path("results/tta") / p, step="prosody_metrics", pause_s=PAUSE_S, pause_db=PAUSE_DB,
                        hop_s=HOP_S, dravidian=list(DRAVIDIAN), run_dir=a.run_dir)
    print(res.to_string(index=False))
    print(by_l1.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["align", "metrics"])
    ap.add_argument("--parquet-dir", default="")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--run-dir", default="outputs/tta/analysis_real")
    a = ap.parse_args()
    {"align": cmd_align, "metrics": cmd_metrics}[a.cmd](a)


if __name__ == "__main__":
    main()
