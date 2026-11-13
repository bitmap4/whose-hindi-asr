"""Per-talker, training-free adaptation of LAHAJA M3 (CTC head). One Slurm task = one talker.

Idea 1, talker BatchNorm statistics ("Lobanov inside the network"). Each of M3's 17 Conformer
convolution modules has a BatchNorm whose mean and variance were fixed on the training talkers.
Sociophonetics z-scores each talker's formants before comparing accents (Lobanov 1971); vision and
online ASR re-estimate BatchNorm statistics on test data without gradients (AdaBN; Gemello et al.
2019). Installing a talker's raw statistics breaks M3 for every talker, natives included (greedy WER
11.8 to 90.8 for a native Hindi talker; salproj.tta.diag_bn): real-frame variances are about 1.5 times
the stored ones, so the stored statistics live on another scale (padded training batches). The talker
correction is therefore relative, as in Lobanov normalisation: measure the talker and a native
reference (FLEURS Hindi dev, outside LAHAJA) the same way under the source model, and move the stored
statistics by the talker's deviation from the reference,
  mean' = mean_src + LAM * (mean_talker - mean_ref)
  var'  = var_src * (var_talker / var_ref) ** LAM
so a talker who matches the reference keeps the source statistics. No labels, no L1 information.
  bnrel     LAM = 1, mean and variance
  bnrelm    LAM = 1, mean only
  bnrelh    LAM = 0.5, mean and variance
  bnl1o     bnrel with the statistics of another talker with the same L1   (control, step `controls`)
  bnnat     bnrel with a native Hindi talker's statistics (Telugu talker for Hindi targets)  (control)

Idea 2, talker memory for the CTC layer (perceptual learning; Norris et al. 2003). A first pass labels
the talker's frames; at decoding, the non-blank probability mass of every frame is mixed with a
distribution from the talker's labelled frames of the other utterances (leave one utterance out):
  ncm       nearest class mean: softmax over cosine similarity to per-token prototypes (T3A-style)
  knn       k nearest frames (kNN-CTC-style)
Labels come from either the lexicon or the acoustics:
  *lex      CTC forced alignment of the first-pass LM hypothesis (the lexicon decides ambiguous sounds)
  *conf     frames whose CTC argmax is a non-blank token with probability >= CONF (no lexicon)
  *u        (suffix) only frames where the model is unsure (max p(k | non-blank) < CONF), weight BETA_U;
            lexically guided retuning in listeners acts on ambiguous sounds (Norris et al. 2003)
The blank probability of every frame is kept, so speech/non-speech decisions do not change:
  p'(blank) = p(blank);  p'(k) = (1 - p(blank)) * ((1 - BETA) * p(k | non-blank) + BETA * q(k))
Features are the encoder outputs, L2-normalised and centred on the talker's mean labelled frame.

Steps (the batch script chains them and switches conda env: nemo for M3, lmtools for kenlm):
  ref       (nemo)     reference statistics on FLEURS Hindi dev -> outputs/tta/ref/fleurs_hi_dev.npz
  encode    (nemo)     source pass + talker BatchNorm   -> scratch npz, outputs/tta/<tag>/bn/<spk>.npz
  lm        (lmtools)  LM search over given conditions  -> outputs/tta/<tag>/lm/<spk>.<stage>.jsonl
  adapt     (nemo)     alignment, ncm*/knn* conditions  -> scratch npz
  controls  (nemo)     other talkers' BatchNorm stats   -> scratch npz
Greedy texts of every condition go to outputs/tta/<tag>/greedy/<spk>.<stage>.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data

BLANK = 256
CONF = 0.9
BETA = 0.3
BETA_U = 0.5
REF = "outputs/tta/ref/fleurs_hi_dev.npz"
FLEURS_DEV = Path.home() / "sal-project/data/fleurs/hi_in/audio/dev"
TAU = 0.05
KNN_K = 16
MIN_SUPPORT = 5


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------
def utt_table(parquet_dir: str, speakers: str) -> pd.DataFrame:
    meta = data.load_meta(parquet_dir)
    spk = pd.read_csv(speakers, dtype={"speaker_id": str})[["speaker_id", "l1_iso"]]
    meta["speaker_id"] = meta["speaker_id"].astype(str)
    return meta.merge(spk, on="speaker_id", validate="m:1")[["utt_id", "speaker_id", "l1_iso"]]


def speaker_list(utts: pd.DataFrame) -> list[str]:
    return sorted(utts["speaker_id"].unique())


def greedy(lp: np.ndarray, vocab: list[str]) -> str:
    idx = lp.argmax(-1)
    keep = np.concatenate([[True], idx[1:] != idx[:-1]])
    return "".join(vocab[i] for i in idx[keep] if i != BLANK).replace("▁", " ").strip()


def seed_of(*parts: str) -> int:
    return int(hashlib.sha1(":".join(parts).encode()).hexdigest()[:12], 16)


def out_dirs(args) -> dict[str, Path]:
    root = Path(args.out_dir) / args.tag
    d = {k: root / k for k in ("bn", "lm", "greedy")}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    d["scratch"] = Path(args.scratch) / args.tag
    d["scratch"].mkdir(parents=True, exist_ok=True)
    return d


def write_greedy(path: Path, recs: dict[str, dict[str, str]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps({"utt_id": u, **conds}, ensure_ascii=False) + "\n" for u, conds in recs.items())


# ---------------------------------------------------------------------------
# M3 passes (nemo env)
# ---------------------------------------------------------------------------
def _setup(args):
    import torch

    from salproj.tta.m3 import features, load_m3, vocab_of

    torch.set_num_threads(args.threads)
    utts = utt_table(args.parquet_dir, args.speakers)
    spk = speaker_list(utts)[args.task]
    ids = sorted(utts.loc[utts["speaker_id"] == spk, "utt_id"])
    audio = dict(data.iter_audio(args.parquet_dir, set(ids)))
    if len(audio) != len(ids):
        raise RuntimeError(f"loaded {len(audio)} of {len(ids)} utterances")
    model = load_m3("cpu")
    vocab, blank = vocab_of(model)
    if blank != BLANK:
        raise RuntimeError(f"blank {blank} != {BLANK}")
    feats = {u: features(model, audio[u]) for u in ids}
    bns = [m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    if len(bns) != 17:
        raise RuntimeError(f"expected 17 BatchNorm1d in the encoder, found {len(bns)}")
    return utts, spk, ids, model, vocab, feats, bns


def _forward(model, f, fl):
    import torch

    with torch.inference_mode():
        enc, elen = model.encoder(audio_signal=f, length=fl)
        lp = model.ctc_decoder(encoder_output=enc)
    n = int(elen[0])
    return enc[0, :, :n].T.float().numpy(), lp[0, :n].float().log_softmax(-1).numpy()


def _collect(model, bns, feats) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pooled per-channel mean and variance of every BatchNorm input over all frames."""
    import torch

    acc = [[torch.zeros(bn.num_features, dtype=torch.float64) for _ in range(2)] + [0] for bn in bns]

    def hook(i):
        def pre(mod, inp):
            x = inp[0].double()
            acc[i][0] += x.sum((0, 2))
            acc[i][1] += (x * x).sum((0, 2))
            acc[i][2] += x.shape[0] * x.shape[2]
        return pre

    hs = [bn.register_forward_pre_hook(hook(i)) for i, bn in enumerate(bns)]
    try:
        for f, fl in feats.values():
            _forward(model, f, fl)
    finally:
        for h in hs:
            h.remove()
    out = []
    for s, ss, n in acc:
        m = s / n
        out.append(((m).numpy(), (ss / n - m * m).clamp_min(0).numpy()))
    return out


def _install(bns, stats) -> None:
    import torch

    for bn, (m, v) in zip(bns, stats):
        bn.running_mean.copy_(torch.from_numpy(np.asarray(m, dtype=np.float32)))
        bn.running_var.copy_(torch.from_numpy(np.asarray(v, dtype=np.float32)))


def _get(bns) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(bn.running_mean.numpy().copy(), bn.running_var.numpy().copy()) for bn in bns]


def _save_stats(path: Path, stats) -> None:
    np.savez(path, **{f"mean{i}": m for i, (m, _) in enumerate(stats)},
             **{f"var{i}": v for i, (_, v) in enumerate(stats)})


def _load_stats(path, n: int):
    with np.load(path) as z:
        return [(z[f"mean{i}"], z[f"var{i}"]) for i in range(n)]


def relative(src, tal, ref, lam: float = 1.0, mean_only: bool = False):
    """Stored statistics moved by the talker's deviation from the reference (see module doc)."""
    out = []
    for (ms, vs), (mt, vt), (mr, vr) in zip(src, tal, ref):
        m = ms + lam * (mt - mr)
        v = vs if mean_only else vs * (np.clip(vt, 1e-8, None) / np.clip(vr, 1e-8, None)) ** lam
        out.append((m, v))
    return out


def cmd_ref(args) -> None:
    import soundfile as sf
    import torch

    from salproj.tta.m3 import features, load_m3

    torch.set_num_threads(args.threads)
    model = load_m3("cpu")
    bns = [m for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    files = sorted(FLEURS_DEV.glob("*.wav"))
    feats = {}
    for f in files:
        wav, sr = sf.read(f, dtype="float32", always_2d=False)
        if sr != data.SAMPLE_RATE or wav.ndim != 1:
            raise ValueError(f"{f}: sr={sr} ndim={wav.ndim}")
        feats[f.stem] = features(model, wav)
    ref = _collect(model, bns, feats)
    Path(REF).parent.mkdir(parents=True, exist_ok=True)
    _save_stats(Path(REF), ref)
    data.write_meta(REF, step="ref", source=str(FLEURS_DEV), n_utts=len(files),
                    seconds=sum(float(fl[0]) for _, fl in feats.values()) / 100)
    print(f"ref: {len(files)} FLEURS Hindi dev utterances")


def cmd_encode(args) -> None:
    t0 = time.time()
    _, spk, ids, model, vocab, feats, bns = _setup(args)
    d = out_dirs(args)
    src = _get(bns)
    arrays, greedy_out = {}, {u: {} for u in ids}
    for u in ids:
        h, lp = _forward(model, *feats[u])
        arrays[f"H|{u}"] = h.astype(np.float16)
        arrays[f"lp|{u}|none"] = lp.astype(np.float16)
        greedy_out[u]["none"] = greedy(lp, vocab)
    src = _get(bns)
    tal = _collect(model, bns, feats)  # talker statistics under the source model
    ref = _load_stats(REF, len(bns))
    _save_stats(d["bn"] / f"{spk}.npz", tal)
    conds = {"bnrel": relative(src, tal, ref), "bnrelm": relative(src, tal, ref, mean_only=True),
             "bnrelh": relative(src, tal, ref, lam=0.5)}
    for name, stats in conds.items():
        _install(bns, stats)
        for u in ids:
            _, lp = _forward(model, *feats[u])
            arrays[f"lp|{u}|{name}"] = lp.astype(np.float16)
            greedy_out[u][name] = greedy(lp, vocab)
    _install(bns, src)
    w = model.ctc_decoder.decoder_layers[0].weight.detach()[:, :, 0].numpy()
    b = model.ctc_decoder.decoder_layers[0].bias.detach().numpy()
    np.savez(d["scratch"] / f"spk-{spk}.encode.npz", W=w, b=b, **arrays)
    (d["scratch"] / f"spk-{spk}.vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    write_greedy(d["greedy"] / f"{spk}.encode.jsonl", greedy_out)
    data.write_meta(d["greedy"] / f"{spk}.encode.jsonl", step="encode", speaker=spk, n_utts=len(ids),
                    reference=REF, seconds=round(time.time() - t0, 1))
    print(f"encode {spk}: {len(ids)} utts, {time.time() - t0:.0f} s")


def _align(lp: np.ndarray, ids: list[int]) -> np.ndarray | None:
    """Frame labels from CTC forced alignment (torchaudio); BLANK where no token. None if impossible."""
    import torch
    import torchaudio.functional as F

    if not ids:
        return None
    try:
        path, _ = F.forced_align(torch.from_numpy(lp.astype(np.float32)).unsqueeze(0),
                                 torch.tensor([ids], dtype=torch.int32), blank=BLANK)
    except RuntimeError:
        return None
    return path[0].numpy()


def _memory_mix(lp: np.ndarray, q: np.ndarray, beta: float = BETA, unsure_only: bool = False) -> np.ndarray:
    """Keep p(blank); mix the non-blank conditional with q (T x 256, rows sum to 1 or 0)."""
    p = np.exp(lp.astype(np.float64))
    pb = p[:, BLANK:BLANK + 1]
    nb = p[:, :BLANK] / np.clip(1.0 - pb, 1e-12, None)
    has = q.sum(1, keepdims=True) > 0
    if unsure_only:
        has &= nb.max(1, keepdims=True) < CONF
    mixed = np.where(has, (1 - beta) * nb + beta * q, nb)
    out = np.concatenate([(1.0 - pb) * mixed, pb], axis=1)
    return np.log(np.clip(out, 1e-30, None)).astype(np.float32)


def _softmax_rows(x: np.ndarray) -> np.ndarray:
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def cmd_adapt(args) -> None:
    """ncm*/knn* conditions from the source pass and the first-pass LM hypotheses."""
    from salproj.tta.m3 import load_m3

    t0 = time.time()
    d = out_dirs(args)
    utts = utt_table(args.parquet_dir, args.speakers)
    spk = speaker_list(utts)[args.task]
    z = dict(np.load(d["scratch"] / f"spk-{spk}.encode.npz"))
    vocab = json.loads((d["scratch"] / f"spk-{spk}.vocab.json").read_text())
    ids = sorted(k.split("|")[1] for k in z if k.startswith("H|"))
    with open(d["lm"] / f"{spk}.first.jsonl", encoding="utf-8") as f:
        hyp = {r["utt_id"]: r["none"] for r in map(json.loads, f)}
    tok = load_m3("cpu").tokenizer

    H = {u: z[f"H|{u}"].astype(np.float32) for u in ids}
    LP = {u: z[f"lp|{u}|none"].astype(np.float32) for u in ids}
    labels: dict[str, dict[str, np.ndarray]] = {"lex": {}, "conf": {}}
    n_fail = 0
    for u in ids:
        a = _align(LP[u], tok.text_to_ids(hyp[u]) if hyp[u] else [])
        if a is None:
            n_fail += 1
            a = np.full(len(LP[u]), BLANK)
        labels["lex"][u] = a
        am = LP[u].argmax(1)
        labels["conf"][u] = np.where((am != BLANK) & (LP[u].max(1) >= np.log(CONF)), am, BLANK)

    def unit(x):
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)

    arrays, greedy_out = {}, {u: {} for u in ids}
    for src in ("lex", "conf"):
        frames = {u: np.nonzero(labels[src][u] != BLANK)[0] for u in ids}
        for u in ids:
            others = [v for v in ids if v != u and len(frames[v])]
            if others:
                X = unit(np.concatenate([H[v][frames[v]] for v in others]))
                y = np.concatenate([labels[src][v][frames[v]] for v in others])
            else:
                X, y = np.zeros((0, H[u].shape[1]), np.float32), np.zeros(0, int)
            center = X.mean(0) if len(X) else np.zeros(H[u].shape[1], np.float32)
            Xc = unit(X - center) if len(X) else X
            Q = unit(unit(H[u]) - center)
            # nearest class mean
            toks, counts = np.unique(y, return_counts=True)
            toks = toks[counts >= MIN_SUPPORT]
            q_ncm = np.zeros((len(Q), BLANK))
            if len(toks):
                protos = unit(np.stack([Xc[y == k].mean(0) for k in toks]))
                q_ncm[:, toks] = _softmax_rows(Q @ protos.T / TAU)
            # k nearest frames
            q_knn = np.zeros((len(Q), BLANK))
            if len(Xc) >= KNN_K:
                sims = Q @ Xc.T
                nn = np.argpartition(-sims, KNN_K - 1, axis=1)[:, :KNN_K]
                s = np.take_along_axis(sims, nn, 1)
                wgt = _softmax_rows(s / TAU)
                np.add.at(q_knn, (np.repeat(np.arange(len(Q)), KNN_K), y[nn].ravel()), wgt.ravel())
            for name, q in ((f"ncm{src}", q_ncm), (f"knn{src}", q_knn)):
                for suffix, lp in (("", _memory_mix(LP[u], q)),
                                   ("u", _memory_mix(LP[u], q, beta=BETA_U, unsure_only=True))):
                    arrays[f"lp|{u}|{name}{suffix}"] = lp.astype(np.float16)
                    greedy_out[u][name + suffix] = greedy(lp, vocab)
    np.savez(d["scratch"] / f"spk-{spk}.adapt.npz", **arrays)
    write_greedy(d["greedy"] / f"{spk}.adapt.jsonl", greedy_out)
    n_lab = {s: int(sum((labels[s][u] != BLANK).sum() for u in ids)) for s in labels}
    data.write_meta(d["greedy"] / f"{spk}.adapt.jsonl", step="adapt", speaker=spk, n_utts=len(ids),
                    labelled_frames=n_lab, align_failures=n_fail, beta=BETA, beta_u=BETA_U, tau=TAU, knn_k=KNN_K,
                    conf=CONF, min_support=MIN_SUPPORT, seconds=round(time.time() - t0, 1))
    print(f"adapt {spk}: {len(ids)} utts, labelled frames {n_lab}, {n_fail} alignment failures, "
          f"{time.time() - t0:.0f} s")


def donors(utts: pd.DataFrame, spk: str) -> dict[str, str]:
    """bnl1o: another talker with the same L1; bnnat: a native Hindi talker (Telugu for Hindi)."""
    l1 = utts.loc[utts["speaker_id"] == spk, "l1_iso"].iloc[0]
    by_l1 = utts.groupby("l1_iso")["speaker_id"].apply(lambda s: sorted(set(s))).to_dict()
    same = [s for s in by_l1[l1] if s != spk]
    nat = [s for s in by_l1["tel" if l1 == "hin" else "hin"] if s != spk]
    rng = np.random.default_rng(seed_of(spk, "donor"))
    return {"bnl1o": same[rng.integers(len(same))], "bnnat": nat[rng.integers(len(nat))]}


def cmd_controls(args) -> None:
    t0 = time.time()
    utts, spk, ids, model, vocab, feats, bns = _setup(args)
    d = out_dirs(args)
    don = donors(utts, spk)
    src = _get(bns)
    ref = _load_stats(REF, len(bns))
    arrays, greedy_out = {}, {u: {} for u in ids}
    for name, other in don.items():
        _install(bns, relative(src, _load_stats(d["bn"] / f"{other}.npz", len(bns)), ref))
        for u in ids:
            _, lp = _forward(model, *feats[u])
            arrays[f"lp|{u}|{name}"] = lp.astype(np.float16)
            greedy_out[u][name] = greedy(lp, vocab)
    np.savez(d["scratch"] / f"spk-{spk}.controls.npz", **arrays)
    (d["scratch"] / f"spk-{spk}.vocab.json").write_text(json.dumps(vocab, ensure_ascii=False))
    write_greedy(d["greedy"] / f"{spk}.controls.jsonl", greedy_out)
    data.write_meta(d["greedy"] / f"{spk}.controls.jsonl", step="controls", speaker=spk, donors=don,
                    n_utts=len(ids), seconds=round(time.time() - t0, 1))
    print(f"controls {spk}: donors {don}, {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# LM search (lmtools env)
# ---------------------------------------------------------------------------
LM_DIR = Path.home() / "sal-project/outputs/lm/hiwiki"


def cmd_lm(args) -> None:
    from salproj.merger import Config, Decoder, WordLM

    t0 = time.time()
    d = out_dirs(args)
    spk = args.speaker
    z = np.load(d["scratch"] / f"spk-{spk}.{args.src}.npz")
    vocab = json.loads((d["scratch"] / f"spk-{spk}.vocab.json").read_text())
    counts = {}
    with open(LM_DIR / "unigrams.tsv", encoding="utf-8") as f:
        for line in f:
            w, c = line.rstrip("\n").split("\t")
            if int(c) < 3:
                break
            counts[w] = int(c)
    cfg = Config(beam=32, alpha=0.5, beta=1.0, oov_penalty=-15.0)
    dec = Decoder(vocab + ["<blank>"], BLANK, [], counts, WordLM(str(LM_DIR / "hiwiki.4gram.bin")), cfg)
    conds = args.conditions.split(",")
    ids = sorted({k.split("|")[1] for k in z.files if k.startswith("lp|")})
    with open(d["lm"] / f"{spk}.{args.stage}.jsonl", "w", encoding="utf-8") as fo:
        for u in ids:
            rec = {"utt_id": u}
            for c in conds:
                rec[c] = dec.decode(z[f"lp|{u}|{c}"].astype(np.float64))
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    data.write_meta(d["lm"] / f"{spk}.{args.stage}.jsonl", step="lm", speaker=spk, conditions=conds,
                    alpha=cfg.alpha, beta=cfg.beta, beam=cfg.beam, oov_penalty=cfg.oov_penalty,
                    lm=str(LM_DIR / "hiwiki.4gram.bin"), n_utts=len(ids), seconds=round(time.time() - t0, 1))
    print(f"lm {spk} {args.stage}: {len(ids)} utts x {conds} in {time.time() - t0:.0f} s")


def cmd_speaker(args) -> None:
    utts = utt_table(args.parquet_dir, args.speakers)
    sp = speaker_list(utts)
    print(len(sp) if args.task < 0 else sp[args.task])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, needs_data=True):
        p.add_argument("--tag", default="v1")
        p.add_argument("--out-dir", default="outputs/tta")
        p.add_argument("--scratch", required=True)
        if needs_data:
            p.add_argument("--parquet-dir", required=True)
            p.add_argument("--speakers", default="results/speakers.csv")
            p.add_argument("--task", type=int, required=True)
            p.add_argument("--threads", type=int, default=4)

    for name, fn in (("encode", cmd_encode), ("adapt", cmd_adapt), ("controls", cmd_controls)):
        p = sub.add_parser(name)
        common(p)
        p.set_defaults(func=fn)
    p = sub.add_parser("ref")
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(func=cmd_ref)
    p = sub.add_parser("lm")
    common(p, needs_data=False)
    p.add_argument("--speaker", required=True)
    p.add_argument("--src", required=True, choices=["encode", "adapt", "controls"])
    p.add_argument("--stage", required=True)
    p.add_argument("--conditions", required=True)
    p.set_defaults(func=cmd_lm)
    p = sub.add_parser("speaker", help="print the speaker id of a task (or the count with --task -1)")
    p.add_argument("--parquet-dir", required=True)
    p.add_argument("--speakers", default="results/speakers.csv")
    p.add_argument("--task", type=int, default=-1)
    p.set_defaults(func=cmd_speaker)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
