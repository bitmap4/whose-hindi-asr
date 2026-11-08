"""Dump CTC log-probabilities for LAHAJA, one shard per GPU job, batch size 1.

  run    write outputs/logprobs/<output>/shard-XX-of-YY.npz (+ .meta.json)

Each utterance is stored as a float16 array of shape (T, V+1): the model's CTC output tokens plus
blank, the same tensor the model's own greedy CTC decoder takes its argmax over. For the LAHAJA M3
Conformer the tokens are its SentencePiece pieces and the blank is the last index. The greedy decode of the
stored array is checked against the locked hypothesis in results/decodes; mismatches are listed in the
meta file and make the job exit non-zero.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import time
from pathlib import Path

import numpy as np

from salproj import data
from salproj.decode import MODELS

RUN = "lahaja-m3"
OUTPUT = "lahaja-m3-ctc"
MMS = "mms-1b-all"


def greedy(lp: np.ndarray, vocab: list[str], blank: int) -> str:
    idx = lp.argmax(-1)
    keep = np.concatenate([[True], idx[1:] != idx[:-1]])
    return "".join(vocab[i] for i in idx[keep] if i != blank).replace("▁", " ").strip()


def _mms_logprobs(ids, utts, locked):
    """MMS-1B-all (Hindi adapter), batch size 1. Vocabulary: '|' (word delimiter) is written as '▁' so
    the merger decoder sees a word start; the pad token is the CTC blank."""
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    cfg = MODELS[MMS]
    lang = cfg["params"]["target_lang"]
    proc = AutoProcessor.from_pretrained(cfg["hf_id"], revision=cfg["revision"], target_lang=lang)
    model = Wav2Vec2ForCTC.from_pretrained(cfg["hf_id"], revision=cfg["revision"], target_lang=lang,
                                           ignore_mismatched_sizes=True,
                                           torch_dtype=torch.float32).to("cuda").eval()
    tok = proc.tokenizer
    inv = {i: t for t, i in tok.get_vocab().items()}
    vocab = [("▁" if inv[i] == tok.word_delimiter_token else inv[i]) for i in range(len(inv))]
    out, mismatches = {}, []
    for u in ids:
        enc = proc(utts[u], sampling_rate=data.SAMPLE_RATE, return_tensors="pt")
        with torch.inference_mode():
            logits = model(enc.input_values.to("cuda")).logits[0]
        lp = torch.log_softmax(logits.float(), dim=-1).cpu()
        if proc.decode(lp.argmax(-1)).strip() != locked[u]:
            mismatches.append(u)
        out[u] = lp.numpy().astype(np.float16)
    return out, mismatches, vocab, tok.pad_token_id, cfg


def _load_fleurs(fleurs_dir: str) -> tuple[list[str], dict[str, np.ndarray]]:
    import csv
    import soundfile as sf

    ids, utts = [], {}
    root = Path(fleurs_dir)
    for split in ("dev", "test"):
        tsv = root / f"{split}.tsv"
        if not tsv.exists():
            continue
        with open(tsv, encoding="utf-8") as f:
            for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                uid = f"fleurs_{split}_{Path(r[1]).stem}"
                wav, sr = sf.read(root / "audio" / split / r[1], dtype="float32")
                if sr != data.SAMPLE_RATE:
                    raise RuntimeError(f"{uid}: expected {data.SAMPLE_RATE} Hz, got {sr}")
                ids.append(uid)
                utts[uid] = wav
    return ids, utts


def cmd_run(args) -> None:
    import torch

    cfg = MODELS[RUN]
    lang = "hi"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    t0 = time.time()
    if args.fleurs_dir:
        ids, utts = _load_fleurs(args.fleurs_dir)
        ids = ids[args.shard::args.nshards]
        if args.limit:
            ids = ids[:args.limit]
        out, mismatches, vocab, blank = _nemo_logprobs(cfg, ids, utts, locked=None)
        model_out = "fleurs-m3-ctc"
    else:
        locked = {}
        with gzip.open(args.decodes, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                locked[r["utt_id"]] = r["hyp"]

        meta = data.load_meta(args.parquet_dir)
        ids = meta["utt_id"].tolist()[args.shard::args.nshards]
        if args.limit:
            ids = ids[:args.limit]
        utts = dict(data.iter_audio(args.parquet_dir, set(ids)))
        if len(utts) != len(ids):
            raise RuntimeError(f"loaded {len(utts)} of {len(ids)} utterances")

        if args.model == MMS:
            out, mismatches, vocab, blank, cfg = _mms_logprobs(ids, utts, locked)
            lang = cfg["params"]["target_lang"]
        else:
            out, mismatches, vocab, blank = _nemo_logprobs(cfg, ids, utts, locked)
        model_out = args.model_output
    out_dir = Path(args.out_dir) / model_out
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"shard-{args.shard:02d}-of-{args.nshards:02d}" + (f"-limit{args.limit}" if args.limit else "")
    path = out_dir / f"{stem}.npz"
    np.savez_compressed(path, **out)
    data.write_meta(path, model=model_out, hf_id=cfg["hf_id"], revision=cfg["revision"], lang=lang,
                    blank_id=int(blank), vocab=vocab, n_utts=len(out), dtype="float16",
                    greedy_mismatches=mismatches,
                    gpu=torch.cuda.get_device_name(0), host=platform.node(),
                    seconds=round(time.time() - t0, 1))
    print(f"wrote {path} ({len(out)} utterances, {len(mismatches)} greedy mismatches)")
    if mismatches:
        raise SystemExit(f"{len(mismatches)} greedy decodes differ from the locked file, e.g. {mismatches[:3]}")


def _nemo_logprobs(cfg, ids, utts, locked):
    """LAHAJA NeMo hybrid model, CTC head. The locked hypothesis was decoded with batch size 1 too."""
    import torch

    from salproj.decode import _texts, load_nemo, nemo_encode

    model = load_nemo(cfg, "cuda")
    sp = model.tokenizer
    vocab = [sp.ids_to_tokens([i])[0] for i in range(sp.vocab_size)]
    blank = len(vocab)
    out, mismatches = {}, []
    for u in ids:
        enc, elen = nemo_encode(model, [(u, utts[u])], "cuda")
        with torch.inference_mode():
            lp = model.ctc_decoder(encoder_output=enc)  # (1, T, V+1), log-softmax applied
            ref = _texts(model.ctc_decoding.ctc_decoder_predictions_tensor(
                lp, decoder_lengths=elen, return_hypotheses=False))[0].strip()
        lp = lp[0, : int(elen[0])].float().log_softmax(-1).cpu().numpy()
        if lp.shape[1] != blank + 1:
            raise RuntimeError(f"CTC output width {lp.shape[1]} != vocab {len(vocab)} + blank")
        if locked is not None and (ref != locked[u] or greedy(lp, vocab, blank) != locked[u]):
            mismatches.append(u)
        out[u] = lp.astype(np.float16)
    return out, mismatches, vocab, blank


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--parquet-dir", default="")
    r.add_argument("--fleurs-dir", default="", help="dump FLEURS Hindi logprobs instead of LAHAJA")
    r.add_argument("--model", choices=[RUN, MMS], default=RUN)
    r.add_argument("--decodes", default=None, help="locked decodes (default: results/decodes/<output>.jsonl.gz)")
    r.add_argument("--out-dir", default="outputs/logprobs")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--limit", type=int, default=0)
    r.set_defaults(func=cmd_run)
    args = ap.parse_args()
    args.model_output = OUTPUT if args.model == RUN else MMS
    args.decodes = args.decodes or f"results/decodes/{args.model_output}.jsonl.gz"
    args.func(args)


if __name__ == "__main__":
    main()
