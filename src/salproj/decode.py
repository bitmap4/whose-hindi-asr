"""Decode LAHAJA with open ASR systems, merge shards, and score WER/CER.

Subcommands
  run    decode one shard on GPU (Ada), write outputs/decodes/<model>/shard-XX-of-YY.jsonl
  merge  join shards with references -> results/decodes/<model>.jsonl.gz (+ .meta.json)
  score  per-utterance scores + results/wer_overall.csv; --by-l1 only after tag prereg-v2

All decoding is greedy, fp32, no external LM. See docs/data.md for the settings table.
"""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import subprocess
import time
from pathlib import Path

import pandas as pd

from salproj import data

SEED = 0

MODELS: dict[str, dict] = {
    "whisper-large-v3": {
        "hf_id": "openai/whisper-large-v3",
        "revision": "06f233fe06e710322aca913c1bc4249a0d71fce1",
        "params": {"language": "hi", "task": "transcribe", "num_beams": 1, "do_sample": False,
                   "return_timestamps": False, "max_new_tokens": 440, "dtype": "float32",
                   "long_form": False, "temperature_fallback": False, "lm": None},
    },
    "mms-1b-all": {
        "hf_id": "facebook/mms-1b-all",
        "revision": "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd",
        "params": {"target_lang": "hin", "decoding": "greedy CTC (argmax, collapse, drop blank)",
                   "dtype": "float32", "lm": None},
    },
    # LAHAJA paper's best model (Javed et al. 2024, M3): Conformer-L, hybrid RNN-T/CTC, NeMo checkpoint.
    # One run produces both outputs (same encoder, two decoder heads).
    "lahaja-m3": {
        "hf_id": "https://lahaja.objectstore.e2enetworks.net/m3.nemo",
        "revision": "sha256:f9b9d4f03e2f4191749cd18d9f9c7a5e06cb057d660b928b180b85de54705c52",
        "path": "data/lahaja_models/m3.nemo",
        "params": {"decoders": ["ctc", "rnnt"], "decoding": "greedy (NeMo ctc_decoding / rnnt greedy_batch)",
                   "dither": 0.0, "pad_to": 0, "dtype": "float32", "lm": None},
        "outputs": ["lahaja-m3-ctc", "lahaja-m3-rnnt"],
    },
}

# Output name -> (run key, hyp field in shard file).
OUTPUTS: dict[str, tuple[str, str]] = {
    "whisper-large-v3": ("whisper-large-v3", "hyp"),
    "mms-1b-all": ("mms-1b-all", "hyp"),
    "lahaja-m3-ctc": ("lahaja-m3", "hyp_ctc"),
    "lahaja-m3-rnnt": ("lahaja-m3", "hyp_rnnt"),
}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _version(pkg: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def _batches(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _decode_whisper(cfg, utts, device, batch_size):
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    p = cfg["params"]
    proc = WhisperProcessor.from_pretrained(cfg["hf_id"], revision=cfg["revision"])
    model = WhisperForConditionalGeneration.from_pretrained(
        cfg["hf_id"], revision=cfg["revision"], torch_dtype=torch.float32).to(device).eval()
    out = {}
    for batch in _batches(utts, batch_size):
        if max(len(w) for _, w in batch) > 30 * data.SAMPLE_RATE:
            raise ValueError("utterance > 30 s; long-form decoding is not configured")
        feats = proc.feature_extractor([w for _, w in batch], sampling_rate=data.SAMPLE_RATE,
                                       return_tensors="pt").input_features.to(device)
        with torch.inference_mode():
            ids = model.generate(feats, language=p["language"], task=p["task"],
                                 num_beams=p["num_beams"], do_sample=p["do_sample"],
                                 return_timestamps=p["return_timestamps"],
                                 max_new_tokens=p["max_new_tokens"])
        for (u, _), t in zip(batch, proc.batch_decode(ids, skip_special_tokens=True)):
            out[u] = {"hyp": t.strip()}
    return out


def _decode_mms(cfg, utts, device, batch_size):
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    lang = cfg["params"]["target_lang"]
    proc = AutoProcessor.from_pretrained(cfg["hf_id"], revision=cfg["revision"], target_lang=lang)
    model = Wav2Vec2ForCTC.from_pretrained(cfg["hf_id"], revision=cfg["revision"], target_lang=lang,
                                           ignore_mismatched_sizes=True,
                                           torch_dtype=torch.float32).to(device).eval()
    if proc.tokenizer.target_lang != lang:
        raise RuntimeError(f"tokenizer target_lang={proc.tokenizer.target_lang}, expected {lang}")
    out = {}
    for batch in _batches(utts, batch_size):
        enc = proc([w for _, w in batch], sampling_rate=data.SAMPLE_RATE, padding=True,
                   return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            logits = model(enc.input_values.to(device),
                           attention_mask=enc.attention_mask.to(device)).logits
        lens = model._get_feat_extract_output_lengths(enc.attention_mask.sum(-1)).tolist()
        ids = logits.argmax(-1).cpu()
        for (u, _), row, n in zip(batch, ids, lens):
            out[u] = {"hyp": proc.decode(row[:n]).strip()}
    return out


def load_nemo(cfg, device):
    """Restore a LAHAJA NeMo checkpoint after checking its sha256; deterministic preprocessing.

    The checkpoints come from AI4Bharat's NeMo fork: a one-language "multilingual" tokenizer config and
    a per-language joint output layer (`joint.joint_net.2.hi`). With one language this is the standard
    hybrid model, so the config is rewritten to the upstream form and the layer is renamed; the state
    dict must then load with strict=True.
    """
    import hashlib
    import tarfile
    import tempfile

    import torch
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from omegaconf import OmegaConf, open_dict

    path = Path(cfg["path"])
    want = cfg["revision"].removeprefix("sha256:")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        raise RuntimeError(f"{path}: sha256 {h.hexdigest()} != {want}")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(path) as tf:
            tf.extractall(tmp)
        conf = OmegaConf.load(f"{tmp}/model_config.yaml")
        tok = conf.tokenizer.langs.hi
        local = lambda v: f"{tmp}/{v.removeprefix('nemo:')}"
        with open_dict(conf):
            conf.tokenizer = {"dir": None, "type": tok.type, "model_path": local(tok.model_path),
                              "vocab_path": local(tok.vocab_path),
                              "spe_tokenizer_vocab": local(tok.spe_tokenizer_vocab)}
            for k in ("train_ds", "validation_ds", "test_ds"):
                conf.pop(k, None)
            conf.decoder.pop("multisoftmax", None)
            conf.aux_ctc.decoder.pop("multisoftmax", None)
            conf.joint.pop("multilingual", None)
            conf.joint.pop("language_keys", None)
        model = EncDecHybridRNNTCTCBPEModel(cfg=conf)
        sd = torch.load(f"{tmp}/model_weights.ckpt", map_location="cpu")
    sd = {k.replace("joint.joint_net.2.hi.", "joint.joint_net.2."): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    model.preprocessor.featurizer.dither = cfg["params"]["dither"]
    model.preprocessor.featurizer.pad_to = cfg["params"]["pad_to"]
    return model


def nemo_encode(model, batch, device):
    """Padded batch of (utt_id, wav) to (encoder output B x D x T, encoded lengths)."""
    import numpy as np
    import torch

    lens = torch.tensor([len(w) for _, w in batch], dtype=torch.long)
    sig = np.zeros((len(batch), int(lens.max())), dtype=np.float32)
    for i, (_, w) in enumerate(batch):
        sig[i, :len(w)] = w
    with torch.inference_mode():
        feats, flen = model.preprocessor(input_signal=torch.from_numpy(sig).to(device), length=lens.to(device))
        enc, elen = model.encoder(audio_signal=feats, length=flen)
    return enc, elen


def _texts(res) -> list[str]:
    """NeMo decoding returns (best, all) tuples or lists of str/Hypothesis, depending on version."""
    if isinstance(res, tuple):
        res = res[0]
    return [r if isinstance(r, str) else r.text for r in res]


def _decode_nemo(cfg, utts, device, batch_size):
    import torch

    model = load_nemo(cfg, device)
    out = {}
    for batch in _batches(utts, batch_size):
        enc, elen = nemo_encode(model, batch, device)
        with torch.inference_mode():
            logp = model.ctc_decoder(encoder_output=enc)
            ctc = _texts(model.ctc_decoding.ctc_decoder_predictions_tensor(
                logp, decoder_lengths=elen, return_hypotheses=False))
            rnnt = _texts(model.decoding.rnnt_decoder_predictions_tensor(
                encoder_output=enc, encoded_lengths=elen, return_hypotheses=False))
        for (u, _), c, r in zip(batch, ctc, rnnt):
            out[u] = {"hyp_ctc": c.strip(), "hyp_rnnt": r.strip()}
    return out


DECODERS = {"whisper-large-v3": _decode_whisper, "mms-1b-all": _decode_mms,
            "lahaja-m3": _decode_nemo}


def cmd_run(args) -> None:
    import torch

    torch.manual_seed(SEED)
    cfg = MODELS[args.model]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    meta = data.load_meta(args.parquet_dir)
    ids = meta["utt_id"].tolist()[args.shard::args.nshards]
    if args.limit:
        ids = ids[:args.limit]
    wanted = set(ids)
    utts = list(data.iter_audio(args.parquet_dir, wanted))
    if len(utts) != len(wanted):
        raise RuntimeError(f"loaded {len(utts)} of {len(wanted)} utterances")
    utts.sort(key=lambda x: -len(x[1]))  # long first: early OOM, little padding
    t0 = time.time()
    hyps = DECODERS[args.model](cfg, utts, args.device, args.batch_size)
    secs = time.time() - t0
    if set(hyps) != wanted:
        raise RuntimeError("missing hypotheses")

    out_dir = Path(args.out_dir) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"shard-{args.shard:02d}-of-{args.nshards:02d}" + (f"-limit{args.limit}" if args.limit else "")
    out = out_dir / f"{stem}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for u in ids:
            f.write(json.dumps({"utt_id": u, **hyps[u]}, ensure_ascii=False) + "\n")
    data.write_meta(out, model=args.model, hf_id=cfg["hf_id"], revision=cfg["revision"],
                    params=cfg["params"], batch_size=args.batch_size, device=args.device,
                    gpu=torch.cuda.get_device_name(0), host=platform.node(),
                    torch=torch.__version__, transformers=_version("transformers"), nemo=_version("nemo_toolkit"),
                    seed=SEED, shard=args.shard, nshards=args.nshards, limit=args.limit,
                    n_utts=len(ids), audio_seconds=round(sum(len(w) for _, w in utts) / data.SAMPLE_RATE, 1),
                    decode_seconds=round(secs, 1),
                    dataset=data.LAHAJA_REPO, dataset_revision=data.LAHAJA_REVISION)
    print(f"wrote {out}: {len(ids)} utts in {secs:.0f} s")


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------
def cmd_merge(args) -> None:
    run_key, field = OUTPUTS[args.output]
    shard_dir = Path(args.shard_dir) / run_key
    metas = [json.loads(p.read_text()) for p in sorted(shard_dir.glob("shard-*-of-*.jsonl.meta.json"))]
    metas = [m for m in metas if not m.get("limit")]
    if not metas:
        raise FileNotFoundError(f"no full shards in {shard_dir}")
    nshards = {m["nshards"] for m in metas}
    if len(nshards) != 1 or sorted(m["shard"] for m in metas) != list(range(nshards.pop())):
        raise RuntimeError(f"incomplete or mixed shard set in {shard_dir}")
    for k in ("git_sha", "revision", "params", "batch_size"):
        if len({json.dumps(m[k], sort_keys=True) for m in metas}) != 1:
            raise RuntimeError(f"shards disagree on {k}")
    hyps = {}
    for m in metas:
        p = shard_dir / f"shard-{m['shard']:02d}-of-{m['nshards']:02d}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            hyps[r["utt_id"]] = r[field]
    meta = data.load_meta(args.parquet_dir)
    if set(hyps) != set(meta["utt_id"]):
        raise RuntimeError(f"{len(hyps)} hyps vs {len(meta)} utterances")
    out = Path(args.out_dir) / f"{args.output}.jsonl.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 -> byte-identical gzip for identical content
    with gzip.GzipFile(out, "wb", mtime=0) as gz:
        for r in meta.itertuples(index=False):
            rec = {"utt_id": r.utt_id, "speaker_id": r.speaker_id, "duration": r.duration,
                   "scenario": r.scenario, "ref_verbatim": r.verbatim,
                   "ref_normalized": r.normalized, "ref_text": r.text, "hyp": hyps[r.utt_id]}
            gz.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    m0 = metas[0]
    data.write_meta(out, output=args.output, hyp_field=field, decode_git_sha=m0["git_sha"],
                    hf_id=m0["hf_id"], revision=m0["revision"], params=m0["params"],
                    batch_size=m0["batch_size"], gpu=sorted({m["gpu"] for m in metas}),
                    shard_gpu_host=[[m["shard"], m["gpu"], m.get("host")] for m in metas],
                    torch=m0["torch"],
                    transformers=m0.get("transformers"), nemo=m0.get("nemo"), seed=m0["seed"], nshards=m0["nshards"],
                    decode_dates_utc=sorted(m["date_utc"] for m in metas),
                    decode_seconds_total=round(sum(m["decode_seconds"] for m in metas), 1),
                    n_utts=len(meta), dataset=data.LAHAJA_REPO,
                    dataset_revision=data.LAHAJA_REVISION,
                    fields={"ref_verbatim": "LAHAJA `verbatim`", "ref_normalized": "LAHAJA `normalized`",
                            "ref_text": "LAHAJA `text` (normalized minus [..] glosses/tags)"})
    print(f"wrote {out}: {len(meta)} utts")


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------
REF_FIELDS = {"text": "ref_text", "verbatim": "ref_verbatim"}


def _counts(ref: str, hyp: str) -> dict[str, int]:
    import jiwer

    out = {}
    for unit, ref_u, hyp_u, fn in (("w", ref.split(), hyp.split(), jiwer.process_words),
                                   ("c", list(ref), list(hyp), jiwer.process_characters)):
        if not ref_u:  # jiwer rejects empty references: every hyp token is an insertion
            out.update({f"{unit}_n": 0, f"{unit}_sub": 0, f"{unit}_del": 0, f"{unit}_ins": len(hyp_u)})
            continue
        o = fn(ref, hyp)
        out.update({f"{unit}_n": o.hits + o.substitutions + o.deletions, f"{unit}_sub": o.substitutions,
                    f"{unit}_del": o.deletions, f"{unit}_ins": o.insertions})
    return out


def load_decodes(path: Path) -> pd.DataFrame:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f])


def utterance_scores(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        hyp = data.normalize_min(r.hyp)
        row = {"utt_id": r.utt_id, "hyp_empty": int(hyp == "")}
        for name, field in REF_FIELDS.items():
            c = _counts(data.normalize_min(getattr(r, field)), hyp)
            row.update({f"{name}_{k}": v for k, v in c.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate(s: pd.DataFrame, ref: str) -> dict:
    n_w, n_c = s[f"{ref}_w_n"].sum(), s[f"{ref}_c_n"].sum()
    e_w = s[[f"{ref}_w_sub", f"{ref}_w_del", f"{ref}_w_ins"]].sum()
    e_c = s[[f"{ref}_c_sub", f"{ref}_c_del", f"{ref}_c_ins"]].sum()
    return {"n_utts": len(s), "hours": round(s["duration"].sum() / 3600, 3), "ref_words": int(n_w),
            "wer": round(100 * e_w.sum() / n_w, 2), "sub": round(100 * e_w.iloc[0] / n_w, 2),
            "del": round(100 * e_w.iloc[1] / n_w, 2), "ins": round(100 * e_w.iloc[2] / n_w, 2),
            "cer": round(100 * e_c.sum() / n_c, 2), "empty_hyps": int(s["hyp_empty"].sum()),
            "empty_refs": int((s[f"{ref}_w_n"] == 0).sum())}


def _prereg_tag_exists() -> bool:
    root = Path(__file__).resolve().parents[2]
    r = subprocess.run(["git", "-C", str(root), "tag", "-l", "prereg-v2"], check=True,
                       capture_output=True, text=True)
    return r.stdout.strip() == "prereg-v2"


def cmd_score(args) -> None:
    if args.by_l1 and not _prereg_tag_exists():
        raise SystemExit("refusing --by-l1: git tag prereg-v2 does not exist (docs/conventions.md, "
                         "pre-registration rule)")
    dec_dir = Path(args.decodes_dir)
    outputs = [o for o in OUTPUTS if (dec_dir / f"{o}.jsonl.gz").exists()]
    if not outputs:
        raise FileNotFoundError(f"no decodes in {dec_dir}")
    overall, by_l1 = [], []
    speakers = pd.read_csv(args.speakers, dtype={"speaker_id": str}) if args.by_l1 else None
    for o in outputs:
        df = load_decodes(dec_dir / f"{o}.jsonl.gz")
        s = utterance_scores(df)
        utt_out = dec_dir / f"{o}.scores.csv"
        s.to_csv(utt_out, index=False)
        data.write_meta(utt_out, script="python -m salproj.decode score", decodes=f"{o}.jsonl.gz",
                        normalisation="salproj.data.normalize_min", jiwer=_jiwer_version())
        s = s.merge(df[["utt_id", "speaker_id", "duration", "scenario"]], on="utt_id", validate="1:1")
        for ref in REF_FIELDS:
            for scen, part in [("all", s)] + list(s.groupby("scenario")):
                overall.append({"model": o, "ref": ref, "scenario": scen, **_aggregate(part, ref)})
            if args.by_l1:
                sl = s.merge(speakers[["speaker_id", "l1_iso", "l1_name"]], on="speaker_id",
                             validate="m:1")
                for (iso, name), part in sl.groupby(["l1_iso", "l1_name"]):
                    agg = _aggregate(part, ref)
                    # WER/CER only by L1: no S/D/I split (no error-type breakdown by L1).
                    for k in ("sub", "del", "ins"):
                        agg.pop(k)
                    by_l1.append({"model": o, "ref": ref, "l1_iso": iso, "l1_name": name,
                                  "n_speakers": part["speaker_id"].nunique(), **agg})
    pd.DataFrame(overall).to_csv(args.out_overall, index=False)
    data.write_meta(args.out_overall, script="python -m salproj.decode score", outputs=outputs,
                    normalisation="salproj.data.normalize_min", jiwer=_jiwer_version(),
                    wer="corpus-level: sum(S+D+I)/sum(N) over utterances",
                    cer="Unicode code points after normalisation, spaces included")
    print(f"wrote {args.out_overall}")
    if args.by_l1:
        pd.DataFrame(by_l1).to_csv(args.by_l1, index=False)
        data.write_meta(args.by_l1, script="python -m salproj.decode score --by-l1", outputs=outputs,
                        normalisation="salproj.data.normalize_min", jiwer=_jiwer_version())
        print(f"wrote {args.by_l1}")


def cmd_lock(args) -> None:
    """sha256 of every merged decode file -> prereg/decode_lock.csv (prereg section 2, R2-5)."""
    import datetime
    import hashlib

    dec_dir = Path(args.decodes_dir)
    rows = []
    for o in OUTPUTS:
        p = dec_dir / f"{o}.jsonl.gz"
        meta = json.loads(Path(str(p) + ".meta.json").read_text())
        with gzip.open(p, "rt", encoding="utf-8") as f:
            n = sum(1 for _ in f)
        if n != data.N_UTTS or meta["n_utts"] != data.N_UTTS:
            raise RuntimeError(f"{p}: {n} lines, meta n_utts={meta['n_utts']}, expected {data.N_UTTS}")
        rows.append({"file": p.as_posix(), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                     "model_id": meta["hf_id"], "revision": meta["revision"], "n_utts": n,
                     "created_utc": meta["date_utc"]})
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {args.out} ({len(rows)} files) at "
          f"{datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}")


def _jiwer_version() -> str:
    from importlib.metadata import version

    return version("jiwer")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=sorted(MODELS))
    r.add_argument("--parquet-dir", required=True)
    r.add_argument("--out-dir", default="outputs/decodes")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--nshards", type=int, default=1)
    r.add_argument("--batch-size", type=int, default=8)
    r.add_argument("--device", default="cuda", choices=["cuda"],
                   help="decoding runs on Ada GPUs only (docs/conventions.md)")
    r.add_argument("--limit", type=int, default=0, help="smoke test: first N utts of the shard")

    m = sub.add_parser("merge")
    m.add_argument("--output", required=True, choices=sorted(OUTPUTS))
    m.add_argument("--parquet-dir", required=True)
    m.add_argument("--shard-dir", default="outputs/decodes")
    m.add_argument("--out-dir", default="results/decodes")

    s = sub.add_parser("score")
    s.add_argument("--decodes-dir", default="results/decodes")
    s.add_argument("--out-overall", default="results/wer_overall.csv")
    s.add_argument("--by-l1", default=None, help="path for per-L1 table; needs tag prereg-v2")
    s.add_argument("--speakers", default="results/speakers.csv")

    k = sub.add_parser("lock")
    k.add_argument("--decodes-dir", default="results/decodes")
    k.add_argument("--out", default="prereg/decode_lock.csv")

    args = ap.parse_args(argv)
    {"run": cmd_run, "merge": cmd_merge, "score": cmd_score, "lock": cmd_lock}[args.cmd](args)


if __name__ == "__main__":
    main()
