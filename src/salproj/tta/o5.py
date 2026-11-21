"""O5 mitigation without fine-tuning: n-best generation and scoring with the four LAHAJA paper models.

Protocol: docs/tta_o5.md. One shard of utterances per job; three stages share node-local scratch:

  encode  (nemo env, GPU)   CTC log-probs of M1-M4 (Hindi output), greedy CTC and RNN-T outputs
  beam    (lmtools env)     generators (M3 + LM, M2 + LM, M3 + LM + entity bonus), n-best union,
                            4-gram LM score, word counts, unknown-word and gazetteer-word counts
  score   (nemo env, GPU)   CTC log-likelihood under M1-M4 and RNN-T log-likelihood under M1, M3, M4
                            for every hypothesis

Outputs (text, small) go to outputs/tta/o5/<tag>/<dataset>/: greedy-s.jsonl.gz, nbest-s.jsonl.gz,
feats-s.jsonl.gz. The log-prob arrays stay on scratch and are deleted by the batch script.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import time
import unicodedata
from pathlib import Path

import numpy as np

from salproj import data

MODELS = ("m1", "m2", "m3", "m4")
RNNT_MODELS = ("m1", "m3", "m4")
BLANK = 256
NBEST = 16
ENT_BONUS = 2.0          # natural-log bonus per gazetteer word in the entity generator
COMMON_TOP = 3000        # gazetteer words among the most frequent LM words get no bonus
LM_DIR = Path.home() / "sal-project/outputs/lm/hiwiki"
FLEURS_DIR = Path.home() / "sal-project/data/fleurs/hi_in"
IV_FILE = "valid-00000-of-00001.parquet"   # IndicVoices Hindi valid split (ai4bharat/IndicVoices, hindi/)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def fleurs_items() -> list[tuple[str, str, Path]]:
    out = []
    with open(FLEURS_DIR / "test.tsv", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) >= 4:
                out.append((f"fleurs_test_{Path(r[1]).stem}", data.normalize_min(r[3]), FLEURS_DIR / "audio" / "test" / r[1]))
    return sorted(out)


_IV: dict = {}


def iv_items(parquet_dir: str) -> dict[str, tuple[str, str, int]]:
    """IndicVoices Hindi valid: utt_id -> (reference `text` after normalize_min, speaker_id, row).
    Rows with an empty reference are dropped (no words to score)."""
    if parquet_dir not in _IV:
        import pyarrow.parquet as pq

        t = pq.read_table(Path(parquet_dir) / IV_FILE, columns=["text", "speaker_id"]).to_pandas()
        _IV[parquet_dir] = {f"iv_valid_{i:05d}": (data.normalize_min(r.text), r.speaker_id, i)
                            for i, r in enumerate(t.itertuples()) if data.normalize_min(r.text)}
    return _IV[parquet_dir]


def shard_ids(a) -> list[str]:
    if a.dataset == "fleurs":
        ids = [u for u, _, _ in fleurs_items()]
    elif a.dataset == "indicvoices":
        ids = sorted(iv_items(a.parquet_dir))
    else:
        ids = sorted(data.load_meta(a.parquet_dir).utt_id)
    ids = ids[a.shard::a.nshards]
    return ids[: a.limit] if a.limit else ids


def load_audio(a, ids: list[str]) -> dict[str, np.ndarray]:
    if a.dataset == "fleurs":
        import soundfile as sf

        paths = {u: p for u, _, p in fleurs_items()}
        out = {}
        for u in ids:
            wav, sr = sf.read(paths[u], dtype="float32")
            if sr != data.SAMPLE_RATE:
                raise RuntimeError(f"{u}: sample rate {sr}")
            out[u] = wav if wav.ndim == 1 else wav.mean(1)
        return out
    if a.dataset == "indicvoices":
        import io

        import pyarrow.parquet as pq
        import soundfile as sf

        want = {iv_items(a.parquet_dir)[u][2]: u for u in ids}
        out, row = {}, 0
        pf = pq.ParquetFile(Path(a.parquet_dir) / IV_FILE)
        for batch in pf.iter_batches(columns=["audio_filepath"], batch_size=64):
            for x in batch.column(0).to_pylist():
                if row in want:
                    wav, sr = sf.read(io.BytesIO(x["bytes"]), dtype="float32")
                    if sr != data.SAMPLE_RATE:
                        raise RuntimeError(f"{want[row]}: sample rate {sr}")
                    out[want[row]] = wav if wav.ndim == 1 else wav.mean(1)
                row += 1
        if len(out) != len(ids):
            raise RuntimeError(f"indicvoices: {len(ids) - len(out)} utterances without audio")
        return out
    return dict(data.iter_audio(a.parquet_dir, set(ids)))


def out_dir(a) -> Path:
    d = Path("outputs/tta/o5") / a.tag / a.dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def scratch(a) -> Path:
    d = Path(a.scratch) / a.tag / a.dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def nfc(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).split())


# ---------------------------------------------------------------------------
# encode (GPU)
# ---------------------------------------------------------------------------
def cmd_encode(a) -> None:
    import torch

    from salproj.tta import models as M

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ids = shard_ids(a)
    audio = load_audio(a, ids)
    nets = {n: M.load(n, dev) for n in MODELS}
    voc = M.vocab(nets["m3"])
    for n in MODELS:
        if M.vocab(nets[n]) != voc:
            raise RuntimeError(f"{n}: Hindi vocabulary differs from M3")
    arrays, greedy = {}, {}
    refs, spk = {}, {}
    if a.dataset == "fleurs":
        refs = {u: r for u, r, _ in fleurs_items()}
    elif a.dataset == "indicvoices":
        iv = iv_items(a.parquet_dir)
        refs, spk = {u: v[0] for u, v in iv.items()}, {u: v[1] for u, v in iv.items()}
    for u in ids:
        g, T = {}, {}
        for n, m in nets.items():
            enc, elen = M.encode(m, audio[u], dev)
            lp = M.ctc_logprobs(m, enc, elen).cpu().numpy()
            arrays[f"{u}|{n}"] = lp.astype(np.float16)
            T[n] = int(lp.shape[0])
            g[f"ctc_{n}"] = M.greedy_ctc(lp, voc)
            if m.has_rnnt:
                g[f"rnnt_{n}"] = M.greedy_rnnt(m, enc, elen)
        greedy[u] = {"utt_id": u, "T": T, **g}
        if u in refs:   # FLEURS and IndicVoices references are public; LAHAJA ones stay in results/decodes
            greedy[u]["ref"] = refs[u]
        if u in spk:
            greedy[u]["speaker_id"] = spk[u]
    np.savez(scratch(a) / f"lp-{a.shard}.npz", **arrays)
    (scratch(a) / "vocab.json").write_text(json.dumps(voc, ensure_ascii=False), encoding="utf-8")
    p = out_dir(a) / f"greedy-{a.shard}.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for u in ids:
            f.write(json.dumps(greedy[u], ensure_ascii=False) + "\n")
    data.write_meta(p, step="o5_encode", dataset=a.dataset, shard=a.shard, nshards=a.nshards, n_utts=len(ids),
                    models={n: M.SHA[n] for n in MODELS}, device=dev,
                    gpu=torch.cuda.get_device_name(0) if dev == "cuda" else None,
                    seconds=round(time.time() - t0, 1))
    print(f"encode {a.dataset} shard {a.shard}: {len(ids)} utts in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# beam (CPU, lmtools env)
# ---------------------------------------------------------------------------
def entity_words(gaz_path: Path, counts: dict[str, int]) -> set[str]:
    """Gazetteer words outside the COMMON_TOP most frequent LM words. A missing file (smoke tests
    before the gazetteer exists) gives an empty set; the beam meta file records the path."""
    common = {w for w, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:COMMON_TOP]}
    out: set[str] = set()
    if not gaz_path.exists():
        return out
    with gzip.open(gaz_path, "rt", encoding="utf-8") as f:
        next(f)
        for line in f:
            _, _, label = line.rstrip("\n").split("\t")
            for w in data.normalize_min(label).split():
                w = unicodedata.normalize("NFC", w)
                if len(w) >= 2 and w not in common and all("ऀ" <= ch <= "ॿ" for ch in w):
                    out.add(w)
    return out


def read_unigrams(min_count: int = 3) -> dict[str, int]:
    counts = {}
    with open(LM_DIR / "unigrams.tsv", encoding="utf-8") as f:
        for line in f:
            w, c = line.rstrip("\n").split("\t")
            if int(c) < min_count:
                break
            counts[w] = int(c)
    return counts


_W: dict = {}


def _init_worker(npz: str, vocab: list[str], gaz: str) -> None:
    import kenlm

    from salproj.merger import Config, WordLM
    from salproj.tta.nbest import NBestDecoder

    counts = read_unigrams()
    ents = entity_words(Path(gaz), counts)
    lm = WordLM(str(LM_DIR / "hiwiki.4gram.bin"))
    cfg = Config(beam=32, alpha=0.5, beta=1.0, oov_penalty=-15.0)
    _W["z"] = np.load(npz)
    _W["plain"] = NBestDecoder(vocab + ["<blank>"], BLANK, [], counts, lm, cfg)
    _W["ent"] = NBestDecoder(vocab + ["<blank>"], BLANK, [], counts, lm, cfg,
                             bonus={w: ENT_BONUS for w in ents})
    _W["kenlm"] = kenlm
    _W["lm"] = lm
    _W["ents"] = ents


def _beam_one(item: tuple[str, dict]) -> dict:
    u, greedy = item
    z = _W["z"]
    lps = {n: z[f"{u}|{n}"].astype(np.float64) for n in MODELS}
    gens = {"lm_m3": _W["plain"].nbest(lps["m3"], NBEST),
            "lm_m2": _W["plain"].nbest(lps["m2"], NBEST),
            "ent_m3": _W["ent"].nbest(lps["m3"], NBEST)}
    hyps: dict[str, list[str]] = {}
    for g, lst in gens.items():
        for rank, (text, _) in enumerate(lst):
            hyps.setdefault(nfc(text), []).append(f"{g}:{rank}")
    for k, v in greedy.items():
        if k.startswith(("ctc_", "rnnt_")):
            hyps.setdefault(nfc(v), []).append(f"greedy_{k}")
    model = _W["lm"].model
    out = []
    for text, src in hyps.items():
        words = text.split()
        lm = model.score(text, bos=True, eos=True) * math.log(10.0) if words else \
            model.score("", bos=True, eos=True) * math.log(10.0)
        out.append({"text": text, "src": src, "lm": round(lm, 4), "nw": len(words),
                    "noov": sum(w not in model for w in words), "nent": sum(w in _W["ents"] for w in words)})
    return {"utt_id": u, "hyps": out}


def cmd_beam(a) -> None:
    from multiprocessing import Pool

    t0 = time.time()
    npz = scratch(a) / f"lp-{a.shard}.npz"
    vocab = json.loads((scratch(a) / "vocab.json").read_text(encoding="utf-8"))
    greedy = {}
    with gzip.open(out_dir(a) / f"greedy-{a.shard}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            greedy[r["utt_id"]] = r
    items = sorted(greedy.items(), key=lambda kv: -kv[1]["T"]["m3"])   # longest first for load balance
    ents = entity_words(Path(a.gazetteer), read_unigrams())
    (out_dir(a) / "entity_words.txt").write_text("\n".join(sorted(ents)) + "\n", encoding="utf-8")
    p = out_dir(a) / f"nbest-{a.shard}.jsonl.gz"
    res = {}
    with Pool(a.workers, initializer=_init_worker, initargs=(str(npz), vocab, a.gazetteer)) as pool:
        for r in pool.imap_unordered(_beam_one, items, chunksize=1):
            res[r["utt_id"]] = r
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for u in sorted(res):
            f.write(json.dumps(res[u], ensure_ascii=False) + "\n")
    n_h = [len(r["hyps"]) for r in res.values()]
    data.write_meta(p, step="o5_beam", dataset=a.dataset, shard=a.shard, n_utts=len(res),
                    mean_hyps=round(float(np.mean(n_h)), 2), nbest=NBEST, ent_bonus=ENT_BONUS,
                    common_top=COMMON_TOP, lm=str(LM_DIR / "hiwiki.4gram.bin"), beam=32, alpha=0.5, beta=1.0,
                    oov_penalty=-15.0, gazetteer=a.gazetteer, workers=a.workers,
                    seconds=round(time.time() - t0, 1))
    print(f"beam {a.dataset} shard {a.shard}: {len(res)} utts, {np.mean(n_h):.1f} hyps/utt in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# score (GPU)
# ---------------------------------------------------------------------------
def cmd_score(a) -> None:
    import torch

    from salproj.tta import models as M

    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nb = []
    with gzip.open(out_dir(a) / f"nbest-{a.shard}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            nb.append(json.loads(line))
    ids = [r["utt_id"] for r in nb]
    audio = load_audio(a, ids)
    nets = {n: M.load(n, dev) for n in MODELS}
    p = out_dir(a) / f"feats-{a.shard}.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for r in nb:
            u = r["utt_id"]
            texts = [h["text"] for h in r["hyps"]]
            rec = {"utt_id": u}
            for n, m in nets.items():
                ids_list = [M.text_ids(m, t) for t in texts]
                enc, elen = M.encode(m, audio[u], dev)
                lp = M.ctc_logprobs(m, enc, elen)
                rec[f"ctc_{n}"] = [round(x, 4) for x in M.ctc_loglik(lp, ids_list)]
                if m.has_rnnt:
                    rec[f"rnnt_{n}"] = [round(x, 4) for x in M.rnnt_loglik(m, enc, elen, ids_list)]
                if n == "m3":
                    rec["ntok"] = [len(x) for x in ids_list]
            f.write(json.dumps(rec) + "\n")
    data.write_meta(p, step="o5_score", dataset=a.dataset, shard=a.shard, n_utts=len(nb), device=dev,
                    seconds=round(time.time() - t0, 1))
    print(f"score {a.dataset} shard {a.shard}: {len(nb)} utts in {time.time() - t0:.0f} s")


def cmd_entwords(a) -> None:
    """The entity word list of a gazetteer (common LM words removed), for reranking and the entity
    error rate when the gazetteer grew after the beam stage ran."""
    ents = entity_words(Path(a.gazetteer), read_unigrams())
    p = Path(a.out)
    p.write_text("\n".join(sorted(ents)) + "\n", encoding="utf-8")
    data.write_meta(p, step="o5_entwords", gazetteer=a.gazetteer, common_top=COMMON_TOP, n=len(ents))
    print(f"{len(ents)} entity words -> {p}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "beam", "score", "entwords"])
    ap.add_argument("--dataset", choices=["lahaja", "fleurs", "indicvoices"], default="lahaja")
    ap.add_argument("--parquet-dir", default="")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--scratch", default=f"/ssd_scratch/{os.environ.get('USER', 'u')}/tta/o5")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gazetteer", default="results/tta/gazetteer.tsv.gz")
    ap.add_argument("--out", default="results/tta/o5_entity_words.txt")
    a = ap.parse_args()
    {"encode": cmd_encode, "beam": cmd_beam, "score": cmd_score, "entwords": cmd_entwords}[a.cmd](a)


if __name__ == "__main__":
    main()
