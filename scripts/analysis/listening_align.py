"""Word timings for the listening clips (O4) by CTC forced alignment. Ada GPU (or CPU) job.

Model: facebook/mms-1b-all @ 3d33597e with the Hindi adapter (the decoding config of
salproj.decode); its Hindi vocabulary is Devanagari characters with "|" as word delimiter.
Transcript: the LAHAJA `verbatim` (tags removed), normalize_orthographic(nukta="keep",
digits="words") words; characters outside the vocabulary are dropped (a word with none left
gets no timing). Alignment: torchaudio.functional.forced_align on the log-softmax emissions;
frame = 20 ms. Fillers that the transcript does not contain are absorbed by blank frames, so
the edges of words next to a filler are approximate.

Usage: python scripts/analysis/listening_align.py --utts <csv with utt_id> --parquet-dir
       data/lahaja/data --out <timings.csv> [--device cuda]
Output: utt_id, word_index (index in the normalised verbatim word list), word, start, end (s).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj import data
from salproj.analysis import meta as M
from salproj.analysis.extract import norm_words
from salproj.decode import MODELS

FRAME_S = 320 / data.SAMPLE_RATE


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--utts", type=Path, required=True)
    ap.add_argument("--parquet-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    import torchaudio.functional as F
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    cfg = MODELS["mms-1b-all"]
    lang = cfg["params"]["target_lang"]
    proc = AutoProcessor.from_pretrained(cfg["hf_id"], revision=cfg["revision"], target_lang=lang)
    model = Wav2Vec2ForCTC.from_pretrained(cfg["hf_id"], revision=cfg["revision"], target_lang=lang,
                                           ignore_mismatched_sizes=True).to(a.device).eval()
    vocab = proc.tokenizer.get_vocab()
    blank = proc.tokenizer.pad_token_id
    want = set(pd.read_csv(a.utts, dtype=str).utt_id)
    meta = data.load_meta(a.parquet_dir).set_index("utt_id")
    rows = []
    for uid, wav in data.iter_audio(a.parquet_dir, want):
        words = norm_words(M.strip_tags(meta.at[uid, "verbatim"]))
        toks, owner = [], []
        for k, w in enumerate(words):
            ids = [vocab[ch] for ch in w if ch in vocab]
            if not ids:
                continue
            if toks:
                toks.append(vocab["|"])
                owner.append(None)
            toks += ids
            owner += [k] * len(ids)
        if not toks:
            continue
        with torch.inference_mode():
            x = proc(wav, sampling_rate=data.SAMPLE_RATE, return_tensors="pt").input_values
            em = torch.log_softmax(model(x.to(a.device)).logits, -1).cpu()
        ali, _ = F.forced_align(em, torch.tensor([toks], dtype=torch.int32), blank=blank)
        spans = F.merge_tokens(ali[0], torch.zeros_like(ali[0], dtype=torch.float))
        if len(spans) != len(toks):
            raise RuntimeError(f"{uid}: {len(spans)} spans for {len(toks)} tokens")
        bounds: dict[int, list[float]] = {}
        for s, k in zip(spans, owner, strict=True):
            if k is None:
                continue
            b = bounds.setdefault(k, [s.start * FRAME_S, s.end * FRAME_S])
            b[0], b[1] = min(b[0], s.start * FRAME_S), max(b[1], s.end * FRAME_S)
        rows += [{"utt_id": uid, "word_index": k, "word": words[k], "start": round(v[0], 3),
                  "end": round(v[1], 3)} for k, v in sorted(bounds.items())]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    data.write_meta(a.out, script="scripts/analysis/listening_align.py", model=cfg["hf_id"],
                    revision=cfg["revision"], target_lang=lang, frame_s=FRAME_S,
                    n_utts=len(want), n_words=len(rows))
    print(f"wrote {a.out}: {len(rows)} word timings")


if __name__ == "__main__":
    main()
