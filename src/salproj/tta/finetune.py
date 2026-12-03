"""Proposal mitigation "L1 exposure" by fine-tuning M3 (protocol: docs/tta_ft.md).

Two runs from the same M3 checkpoint, same steps and settings:
  exposure  20 h IndicVoices Hindi + 20 h IndicVoices speech in each of six L1s (asm, ben, ory, npi,
            brx, tam), transcripts converted to Devanagari so the Hindi tokenizer can read them
  control   the same 20 h of Hindi + 120 h of other IndicVoices Hindi
No LAHAJA audio is used; training utterances whose text shares a 6-word sequence with a LAHAJA
reference (or equals one) are dropped.

  python -m salproj.tta.finetune prep   --run exposure|control      (download to node-local --root, manifest)
  python -m salproj.tta.finetune train  --run exposure|control
  python -m salproj.tta.finetune decode --run exposure|control --dataset lahaja|indicvoices|fleurs
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import random
import tarfile
import time
import unicodedata
from pathlib import Path

import numpy as np

from salproj import data

REPO = "ai4bharat/IndicVoices"
L1S = {"assamese": "asm", "bengali": "ben", "odia": "ory", "nepali": "npi", "bodo": "brx", "tamil": "tam"}
HOURS_L1, HOURS_HI_BASE, HOURS_HI_EXTRA = 20.0, 20.0, 120.0
MIN_S, MAX_S = 1.0, 20.0
NGRAM = 6
SEED = 2026
IV_VALID = "hindi/valid-00000-of-00001.parquet"


# ---------------------------------------------------------------------------
# text: script conversion to Devanagari
# ---------------------------------------------------------------------------
OFFSET = {"assamese": 0x80, "bengali": 0x80, "odia": 0x200, "tamil": 0x280}
SPECIAL = {"ৰ": "र", "ৱ": "व", "ৎ": "त्",   # Assamese ra, wa; Bengali khanda ta
           "ୱ": "व",                                                   # Odia wa
           "ऴ": "ल", "ळ": "ल", "ऱ": "र", "ऩ": "न"}  # after shift: Tamil zha, lla, rra, nnna


def to_devanagari(text: str, lang: str) -> str:
    text = unicodedata.normalize("NFC", text)
    if lang in OFFSET:
        lo = 0x900 + OFFSET[lang]
        out = []
        for ch in text:
            if ch in SPECIAL:
                out.append(SPECIAL[ch])
                continue
            cp = ord(ch)
            out.append(chr(cp - OFFSET[lang]) if lo <= cp < lo + 0x80 else ch)
        text = "".join(out)
    text = "".join(SPECIAL.get(ch, ch) for ch in unicodedata.normalize("NFC", text))
    return data.normalize_min(text)


def ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def lahaja_blocklist() -> tuple[set[tuple[str, ...]], set[str]]:
    grams, sents = set(), set()
    with gzip.open("results/decodes/lahaja-m3-rnnt.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            ref = data.normalize_min(json.loads(line)["ref_text"])
            sents.add(ref)
            grams |= ngrams(ref.split(), NGRAM)
    return grams, sents


def m3_tokenizer():
    """The Hindi SentencePiece model of M3 (read from the .nemo archive)."""
    import sentencepiece as spm
    from omegaconf import OmegaConf

    from salproj.tta.models import ROOT

    with tarfile.open(ROOT / "m3.nemo") as tf:
        conf = OmegaConf.load(tf.extractfile("./model_config.yaml") if "./model_config.yaml" in tf.getnames()
                              else tf.extractfile("model_config.yaml"))
        name = conf.tokenizer.langs.hi.model_path.removeprefix("nemo:")
        member = next(m for m in tf.getmembers() if m.name.endswith(name))
        return spm.SentencePieceProcessor(model_proto=tf.extractfile(member).read())


# ---------------------------------------------------------------------------
# prep
# ---------------------------------------------------------------------------
def cmd_prep(a) -> None:
    """Download the shards this run needs into node-local storage and write its manifest. Pools are
    filled shard by shard (in file order) until they hold 15% more than the hours needed: Hindi base from
    train shards 0-9, extra Hindi from shards 10 on, each L1 from its first shards. The selection is
    deterministic, so both runs get the same Hindi base."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    root = Path(a.root)
    (root / "iv").mkdir(parents=True, exist_ok=True)
    api = HfApi()
    sp = m3_tokenizer()
    unk = sp.unk_id()
    grams, sents = lahaja_blocklist()
    listing: dict[str, list[str]] = {}

    def shards(lang: str) -> list[str]:
        if lang not in listing:
            listing[lang] = sorted(f.path for f in api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=lang)
                                   if f.path.endswith(".parquet") and "/train-" in f.path)
        return listing[lang]

    stats: dict[str, dict] = {}

    def pool(name: str, lang: str, files: list[str], hours: float) -> list[dict]:
        out, drop, used = [], {"duration": 0, "empty": 0, "unk": 0, "lahaja": 0}, []
        for rel in files:
            if sum(x["duration"] for x in out) >= hours * 3600 * 1.15:
                break
            used.append(rel)
            p = hf_hub_download(REPO, rel, repo_type="dataset", local_dir=root / "iv")
            t = pq.read_table(p, columns=["text", "duration", "speaker_id"]).to_pandas()
            for i, r in enumerate(t.itertuples()):
                if not MIN_S <= r.duration <= MAX_S:
                    drop["duration"] += 1
                    continue
                txt = to_devanagari(r.text, lang) if lang != "hindi" else data.normalize_min(r.text)
                if not txt:
                    drop["empty"] += 1
                    continue
                if unk in sp.encode(txt):
                    drop["unk"] += 1
                    continue
                if txt in sents or ngrams(txt.split(), NGRAM) & grams:
                    drop["lahaja"] += 1
                    continue
                out.append({"lang": lang, "file": rel, "row": i, "duration": round(float(r.duration), 3),
                            "speaker": r.speaker_id, "text": txt})
        stats[name] = {"shards": used, "kept": len(out),
                       "kept_hours": round(sum(x["duration"] for x in out) / 3600, 2), "dropped": drop}
        print(name, json.dumps(stats[name]), flush=True)
        return out

    def take(name: str, items: list[dict], hours: float) -> list[dict]:
        items = items[:]
        random.Random(f"{SEED}-{name}").shuffle(items)
        out, h = [], 0.0
        while items and h < hours * 3600:
            x = items.pop()
            out.append(x)
            h += x["duration"]
        if h < hours * 3600 * 0.98:
            raise RuntimeError(f"{name}: only {h / 3600:.1f} h of {hours} h")
        return out

    rows = take("hindi_base", pool("hindi_base", "hindi", shards("hindi")[:10], HOURS_HI_BASE), HOURS_HI_BASE)
    if a.run == "exposure":
        for lang in L1S:
            rows += take(lang, pool(lang, lang, shards(lang)[:10], HOURS_L1), HOURS_L1)
    else:
        rows += take("hindi_extra", pool("hindi_extra", "hindi", shards("hindi")[10:40], HOURS_HI_EXTRA),
                     HOURS_HI_EXTRA)
    hf_hub_download(REPO, IV_VALID, repo_type="dataset", local_dir=root / "iv")
    out = Path("outputs/tta/ft") / a.run
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "manifest.jsonl.gz", "wt", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    by: dict[str, float] = {}
    for x in rows:
        by[x["lang"]] = by.get(x["lang"], 0) + x["duration"] / 3600
    stats["run"] = {"run": a.run, "utts": len(rows), "hours": {k: round(v, 2) for k, v in by.items()}}
    (out / "prep_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats["run"]), flush=True)


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------
def extract_audio(root: Path, rows: list[dict], scratch: Path) -> list[tuple[Path, list[int], float]]:
    """Write the audio bytes of the selected rows to node-local files; return (path, token ids, seconds)."""
    import pyarrow.parquet as pq

    sp = m3_tokenizer()
    adir = scratch / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    by_file: dict[str, list[dict]] = {}
    for x in rows:
        by_file.setdefault(x["file"], []).append(x)
    out = []
    for rel, xs in by_file.items():
        want = {x["row"]: x for x in xs}
        pf = pq.ParquetFile(root / "iv" / rel)
        i = 0
        for batch in pf.iter_batches(columns=["audio_filepath"], batch_size=256):
            for rec in batch.column(0).to_pylist():
                if i in want:
                    x = want[i]
                    p = adir / f"{x['lang']}_{Path(rel).stem}_{i}.bin"
                    if not p.exists():
                        p.write_bytes(rec["bytes"])
                    out.append((p, sp.encode(x["text"]), x["duration"]))
                i += 1
    return out


def batches(items: list[tuple[Path, list[int], float]], max_s: float, max_n: int, max_cells: int,
            seed: int) -> list[list[int]]:
    """Length-sorted batches with at most max_n utterances, max_s seconds of padded audio, and at most
    max_cells cells in the RNN-T joint tensor (utterances x encoder frames x (tokens + 1))."""
    order = sorted(range(len(items)), key=lambda j: items[j][2])
    out, cur, t_max, u_max = [], [], 0, 0
    for j in order:
        t = int(items[j][2] * 25) + 1                  # 40 ms encoder frames
        u = len(items[j][1])
        nt, nu = max(t_max, t), max(u_max, u)
        if cur and (len(cur) >= max_n or (len(cur) + 1) * nt / 25 > max_s or (len(cur) + 1) * nt * (nu + 1) > max_cells):
            out.append(cur)
            cur, nt, nu = [], t, u
        cur.append(j)
        t_max, u_max = nt, nu
    if cur:
        out.append(cur)
    random.Random(seed).shuffle(out)
    return out


class _Batches:
    def __init__(self, items, groups):
        self.items, self.groups = items, groups

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, k):
        import soundfile as sf

        wavs, ys = [], []
        for j in self.groups[k]:
            p, y, _ = self.items[j]
            w, sr = sf.read(io.BytesIO(p.read_bytes()), dtype="float32")
            if w.ndim > 1:
                w = w.mean(1)
            if sr != data.SAMPLE_RATE:
                raise RuntimeError(f"{p}: {sr} Hz")
            wavs.append(w)
            ys.append(y)
        return wavs, ys


def _collate(b):
    import torch

    wavs, ys = b[0]
    n = torch.tensor([len(w) for w in wavs], dtype=torch.long)
    sig = torch.zeros(len(wavs), int(n.max()))
    for i, w in enumerate(wavs):
        sig[i, : len(w)] = torch.from_numpy(w)
    U = max(len(y) for y in ys)
    tg = torch.zeros(len(ys), max(U, 1), dtype=torch.long)
    for i, y in enumerate(ys):
        tg[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    tl = torch.tensor([len(y) for y in ys], dtype=torch.long)
    return sig, n, tg, tl


def cmd_train(a) -> None:
    import torch
    import torch.nn.functional as F
    import torchaudio.functional as AF
    from torch import nn

    from salproj.tta import models as M

    torch.manual_seed(SEED)
    root, scratch = Path(a.root), Path(a.scratch)
    with gzip.open(Path("outputs/tta/ft") / a.run / "manifest.jsonl.gz", "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    t0 = time.time()
    items = extract_audio(root, rows, scratch)
    print(f"{a.run}: {len(items)} utterances, {sum(x[2] for x in items) / 3600:.1f} h, extracted in "
          f"{time.time() - t0:.0f} s", flush=True)
    groups = batches(items, a.max_batch_s, a.max_batch_n, a.max_cells, SEED)
    dl = torch.utils.data.DataLoader(_Batches(items, groups), batch_size=1, shuffle=False,
                                     num_workers=a.workers, collate_fn=_collate, prefetch_factor=4)
    dev = "cuda"
    m = M.load("m3", dev)
    net = m.net
    net.train()
    for mod in net.modules():                     # small batches: keep the BatchNorm statistics of M3
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            mod.eval()
    w_ctc = float(getattr(net, "ctc_loss_weight", 0.3))
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3)
    total = len(groups)
    warm = min(a.warmup, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(total - warm, 1)))
    scaler = torch.cuda.amp.GradScaler()
    log, run_loss, n_skip = [], [], 0
    t0 = time.time()
    for step, (sig, n, tg, tl) in enumerate(dl):
        sig, n, tg, tl = sig.to(dev), n.to(dev), tg.to(dev), tl.to(dev)
        opt.zero_grad(set_to_none=True)
        enc = elen = g = logits = lp = loss = rnnt = ctc = None
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                enc, elen = net.forward(input_signal=sig, input_signal_length=n)
            enc = enc.float()
            if bool((tl > elen).any()):
                n_skip += 1
                continue
            g, _, _ = net.decoder(targets=tg, target_length=tl)
            logits = net.joint.joint(enc.transpose(1, 2), g.transpose(1, 2))      # (B, T, U+1, V+1)
            rnnt = AF.rnnt_loss(logits.float(), tg.int(), elen.int(), tl.int(), blank=M.BLANK, reduction="mean")
            lp = net.ctc_decoder(encoder_output=enc).float().log_softmax(-1)      # (B, T, V+1)
            ctc = F.ctc_loss(lp.transpose(0, 1), tg, elen, tl, blank=M.BLANK, reduction="mean",
                             zero_infinity=True)
            loss = (1 - w_ctc) * rnnt + w_ctc * ctc
            scaler.scale(loss).backward()
        except torch.cuda.OutOfMemoryError:
            n_skip += 1
            enc = elen = g = logits = lp = loss = rnnt = ctc = None     # free the failed step's tensors
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print(f"step {step}: out of memory, batch of {len(n)} skipped", flush=True)
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run_loss.append([float(rnnt), float(ctc)])
        if (step + 1) % 100 == 0:
            r = np.mean(run_loss, 0)
            rec = {"step": step + 1, "of": total, "rnnt": round(float(r[0]), 4), "ctc": round(float(r[1]), 4),
                   "lr": sched.get_last_lr()[0], "seconds": round(time.time() - t0)}
            log.append(rec)
            print(json.dumps(rec), flush=True)
            run_loss = []
        del logits, lp, g, enc, loss
    out = Path("outputs/tta/ft") / a.run
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}
    torch.save(sd, root / f"{a.run}_fp16.pt")                   # node-local, for the decode step
    (out / "train_log.json").write_text(json.dumps({"run": a.run, "steps": total, "skipped": n_skip,
                                                    "lr": a.lr, "warmup": warm, "max_batch_s": a.max_batch_s,
                                                    "max_cells": a.max_cells,
                                                    "ctc_weight": w_ctc, "log": log,
                                                    "seconds": round(time.time() - t0)}, indent=1))
    print(f"saved {a.run} after {total} steps ({n_skip} skipped) in {time.time() - t0:.0f} s", flush=True)
    if a.hf_repo:
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            api.upload_file(path_or_fileobj=str(root / f"{a.run}_fp16.pt"), path_in_repo=f"{a.run}/model_fp16.pt",
                            repo_id=a.hf_repo, commit_message=f"{a.run}: fine-tuned M3 (fp16 state dict)")
            api.upload_file(path_or_fileobj=str(out / "train_log.json"), path_in_repo=f"{a.run}/train_log.json",
                            repo_id=a.hf_repo, commit_message=f"{a.run}: training log")
            print(f"uploaded {a.run} to {a.hf_repo}", flush=True)
        except (OSError, ValueError) as e:  # HTTP errors are OSErrors; the decode step still runs
            print(f"upload to {a.hf_repo} failed: {type(e).__name__}", flush=True)


# ---------------------------------------------------------------------------
# decode
# ---------------------------------------------------------------------------
def cmd_decode(a) -> None:
    import torch

    from salproj.tta import models as M
    from salproj.tta.o5 import fleurs_items

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = M.load("m3", dev)
    sd = torch.load(Path(a.root) / f"{a.run}_fp16.pt", map_location="cpu")
    m.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=True)
    m.net.eval()
    voc = M.vocab(m)
    if a.dataset == "lahaja":
        meta = data.load_meta(a.parquet_dir)
        refs = dict(zip(meta.utt_id, meta.text, strict=True))
        audio = data.iter_audio(a.parquet_dir, set(refs))
    elif a.dataset == "fleurs":
        import soundfile as sf

        items = fleurs_items()
        refs = {u: r for u, r, _ in items}
        audio = ((u, sf.read(p, dtype="float32")[0]) for u, _, p in items)
    else:
        import pyarrow.parquet as pq
        import soundfile as sf

        p = Path(a.root) / "iv" / IV_VALID
        t = pq.read_table(p, columns=["text"]).to_pandas()
        refs = {f"iv_valid_{i:05d}": data.normalize_min(x) for i, x in enumerate(t.text) if data.normalize_min(x)}

        def gen():
            i = 0
            for b in pq.ParquetFile(p).iter_batches(columns=["audio_filepath"], batch_size=64):
                for rec in b.column(0).to_pylist():
                    u = f"iv_valid_{i:05d}"
                    if u in refs:
                        w, _ = sf.read(io.BytesIO(rec["bytes"]), dtype="float32")
                        yield u, (w if w.ndim == 1 else w.mean(1))
                    i += 1
        audio = gen()
    out = Path("outputs/tta/ft") / a.run
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{a.dataset}.jsonl.gz"
    t0, n = time.time(), 0
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for u, wav in audio:
            enc, elen = M.encode(m, wav, dev)
            lp = M.ctc_logprobs(m, enc, elen).cpu().numpy()
            with torch.inference_mode():
                rnnt = M.greedy_rnnt(m, enc, elen)
            f.write(json.dumps({"utt_id": u, "ref": refs[u], "rnnt": rnnt, "ctc": M.greedy_ctc(lp, voc)},
                               ensure_ascii=False) + "\n")
            n += 1
    data.write_meta(p, step="ft_decode", run=a.run, dataset=a.dataset, n_utts=n, device=dev,
                    seconds=round(time.time() - t0, 1))
    print(f"decode {a.run} {a.dataset}: {n} utts in {time.time() - t0:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "decode"])
    ap.add_argument("--root", default=f"/ssd_scratch/{os.environ.get('USER', 'u')}/tta/ftdata")
    ap.add_argument("--run", choices=["exposure", "control"])
    ap.add_argument("--scratch", default=f"/ssd_scratch/{os.environ.get('USER', 'u')}/tta-ft")
    ap.add_argument("--dataset", choices=["lahaja", "indicvoices", "fleurs"], default="lahaja")
    ap.add_argument("--parquet-dir", default="")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--max-batch-s", type=float, default=90.0)
    ap.add_argument("--max-batch-n", type=int, default=24)
    ap.add_argument("--max-cells", type=int, default=600_000)
    ap.add_argument("--hf-repo", default="", help="Hugging Face model repo to upload the checkpoint to")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"prep": cmd_prep, "train": cmd_train, "decode": cmd_decode}[a.cmd](a)


if __name__ == "__main__":
    main()
