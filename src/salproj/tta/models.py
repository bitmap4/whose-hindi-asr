"""The four LAHAJA paper models (Javed et al. 2024), Hindi output only, for decode-time combination.

M1: Conformer-L trained on IndicVoices Hindi. M2: the multilingual model, IndicVoices in 22 languages,
one 256-token block per language (Hindi is block 6). M3: all Hindi data (the paper's best model, our
baseline). M4: IndicVoices Hindi plus synthetic English-Hindi code-mixed speech. M1, M3 and M4 share one Hindi SentencePiece model (checked by md5).
All four use 4x subsampling of 10 ms frames, so their CTC frames line up.

No parameter is changed. The checkpoints are the shared read-only files in ~/sal-project/data.

  python -m salproj.tta.models inspect     # shapes, tokenizer identity, greedy agreement on 3 utts
"""

from __future__ import annotations

import hashlib
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path.home() / "sal-project/data/lahaja_models"
SHA = {
    "m1": "bd33e1539364b81bfc39429889719e6fa0acac7dca25b1099301e31026bbc26d",
    "m2": "f986732b929152fd092763eaba2a7a16fb9cead0840b1bf4087090b4876ea3b7",
    "m3": "f9b9d4f03e2f4191749cd18d9f9c7a5e06cb057d660b928b180b85de54705c52",
    "m4": "077d06d2de1fdcdb4c827e2a873a06d9b5593bdc64d53674e509a072f3f5766f",
}
V = 256              # Hindi tokens; the blank is id 256 in every Hindi output below
BLANK = V
M2_LANGS = ["as", "bn", "brx", "doi", "kok", "gu", "hi", "kn", "ks", "mai", "ml", "mr", "mni", "ne", "or",
            "pa", "sa", "sat", "sd", "ta", "te", "ur"]


def _check_sha(path: Path, want: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != want:
        raise RuntimeError(f"{path}: sha256 {h.hexdigest()} != {want}")


@dataclass
class Model:
    name: str
    net: object                  # NeMo hybrid model (m1, m3, m4) or a holder of preprocessor/encoder (m2)
    ctc_rows: list[int] | None   # rows of the CTC output layer that form the Hindi output (+ blank)
    has_rnnt: bool
    sp_md5: str                  # md5 of the Hindi SentencePiece model


def _load_hindi(name: str, device: str) -> Model:
    import torch
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from omegaconf import OmegaConf, open_dict

    path = ROOT / f"{name}.nemo"
    _check_sha(path, SHA[name])
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(path) as tf:
            tf.extractall(tmp)
        conf = OmegaConf.load(f"{tmp}/model_config.yaml")
        tok = conf.tokenizer.langs.hi
        local = lambda v: f"{tmp}/{v.removeprefix('nemo:')}"
        md5 = hashlib.md5(Path(local(tok.model_path)).read_bytes()).hexdigest()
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
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    return Model(name, model, None, True, md5)


class _M2:
    """Preprocessor, encoder, CTC output layer and Hindi SentencePiece model of M2."""


def _load_m2(device: str) -> Model:
    import sentencepiece as spm
    import torch
    from nemo.core.classes.common import Serialization
    from omegaconf import OmegaConf

    path = ROOT / "m2.nemo"
    _check_sha(path, SHA["m2"])
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(path) as tf:
            tf.extractall(tmp)
        conf = OmegaConf.load(f"{tmp}/model_config.yaml")
        langs = list(conf.tokenizer.langs.keys())
        if langs != M2_LANGS:
            raise RuntimeError(f"M2 language order changed: {langs}")
        tok = conf.tokenizer.langs.hi
        sp_path = f"{tmp}/{tok.model_path.removeprefix('nemo:')}"
        md5 = hashlib.md5(Path(sp_path).read_bytes()).hexdigest()
        sp = spm.SentencePieceProcessor(model_file=sp_path)
        vocab_all = list(conf.aux_ctc.decoder.vocabulary)
        sd = torch.load(f"{tmp}/model_weights.ckpt", map_location="cpu")
    m = _M2()
    m.preprocessor = Serialization.from_config_dict(conf.preprocessor)
    m.encoder = Serialization.from_config_dict(conf.encoder)
    m.preprocessor.load_state_dict({k[len("preprocessor."):]: v for k, v in sd.items()
                                    if k.startswith("preprocessor.")}, strict=True)
    m.encoder.load_state_dict({k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")},
                              strict=True)
    w_key = [k for k in sd if k.startswith("ctc_decoder.") and k.endswith("weight")]
    b_key = [k for k in sd if k.startswith("ctc_decoder.") and k.endswith("bias")]
    if len(w_key) != 1 or len(b_key) != 1:
        raise RuntimeError(f"M2 CTC layer keys: {w_key} {b_key}")
    m.ctc_w = sd[w_key[0]].squeeze(-1).float()      # (5633, 512)
    m.ctc_b = sd[b_key[0]].float()
    n_out = m.ctc_w.shape[0]
    if n_out != len(M2_LANGS) * V + 1:
        raise RuntimeError(f"M2 CTC rows {n_out}")
    hi = M2_LANGS.index("hi")
    rows = list(range(hi * V, (hi + 1) * V)) + [n_out - 1]
    m.vocab = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    if vocab_all[hi * V:(hi + 1) * V] != m.vocab:
        raise RuntimeError("M2 Hindi block does not match its Hindi SentencePiece model")
    m.sp = sp
    m.preprocessor.featurizer.dither = 0.0
    m.preprocessor.featurizer.pad_to = 0
    for mod in (m.preprocessor, m.encoder):
        mod.to(device).eval()
    m.ctc_w, m.ctc_b = m.ctc_w.to(device), m.ctc_b.to(device)
    return Model("m2", m, rows, False, md5)


def load(name: str, device: str = "cpu") -> Model:
    return _load_m2(device) if name == "m2" else _load_hindi(name, device)


def vocab(m: Model) -> list[str]:
    if m.name == "m2":
        return list(m.net.vocab)
    sp = m.net.tokenizer
    return [sp.ids_to_tokens([i])[0] for i in range(sp.vocab_size)]


def text_ids(m: Model, text: str) -> list[int]:
    if m.name == "m2":
        return list(m.net.sp.encode(text))
    return list(m.net.tokenizer.text_to_ids(text))


def encode(m: Model, wav: np.ndarray, device: str):
    """Encoder output (1, D, T) and length for one waveform."""
    import torch

    sig = torch.from_numpy(wav).unsqueeze(0).to(device)
    n = torch.tensor([sig.shape[1]], device=device)
    with torch.inference_mode():
        feats, flen = m.net.preprocessor(input_signal=sig, length=n)
        return m.net.encoder(audio_signal=feats, length=flen)


def ctc_logprobs(m: Model, enc, elen):
    """(T, 257) float32 log-probabilities over the Hindi tokens and the blank."""
    import torch

    with torch.inference_mode():
        if m.name == "m2":
            x = enc[0].transpose(0, 1)                      # (T, 512)
            rows = torch.tensor(m.ctc_rows, device=x.device)
            logits = x @ m.net.ctc_w[rows].T + m.net.ctc_b[rows]
        else:
            logits = m.net.ctc_decoder(encoder_output=enc)[0]
            # the NeMo CTC decoder returns log-softmax already; renormalising changes nothing
        lp = logits[: int(elen[0])].float().log_softmax(-1)
    return lp


def ctc_loglik(lp, ids_list: list[list[int]]) -> list[float]:
    """log P(token sequence | audio) under CTC, for each hypothesis, from one (T, 257) tensor."""
    import torch
    import torch.nn.functional as F

    T = lp.shape[0]
    out = []
    for i in range(0, len(ids_list), 64):
        chunk = ids_list[i:i + 64]
        tl = torch.tensor([len(x) for x in chunk], dtype=torch.long, device=lp.device)
        tg = torch.tensor([t for x in chunk for t in x] or [0], dtype=torch.long, device=lp.device)
        lps = lp.unsqueeze(1).expand(T, len(chunk), lp.shape[1]).contiguous()
        il = torch.full((len(chunk),), T, dtype=torch.long, device=lp.device)
        with torch.inference_mode():
            nll = F.ctc_loss(lps, tg, il, tl, blank=BLANK, reduction="none", zero_infinity=False)
        out += [max(-float(v), FLOOR) for v in nll.cpu()]
    return out


FLOOR = -1e6   # log-likelihood of a hypothesis that the model cannot align (too long for the audio)


def rnnt_loglik(m: Model, enc, elen, ids_list: list[list[int]], max_cells: int = 120_000_000) -> list[float]:
    """log P(token sequence | audio) under the RNN-T head (M1, M3, M4), for each hypothesis.

    Hypotheses are batched by length so that one batch of joint logits has at most max_cells floats.
    An empty hypothesis scores the all-blank path at prediction step 0.
    """
    import torch
    import torchaudio.functional as AF

    T = int(elen[0])
    f = enc[:, :, :T].transpose(1, 2)                      # (1, T, D)
    out: list[float] = [0.0] * len(ids_list)
    empty = [j for j, x in enumerate(ids_list) if not x]
    if empty:
        with torch.inference_mode():
            tg = torch.zeros((1, 1), dtype=torch.long, device=enc.device)
            g, _, _ = m.net.decoder(targets=tg, target_length=torch.ones(1, dtype=torch.long,
                                                                           device=enc.device))
            logits = m.net.joint.joint(f, g[:, :, :1].transpose(1, 2))      # (1, T, 1, V+1)
            v = float(logits.float().log_softmax(-1)[0, :, 0, BLANK].sum())
        for j in empty:
            out[j] = v
    order = sorted((j for j, x in enumerate(ids_list) if x), key=lambda j: len(ids_list[j]))
    i = 0
    while i < len(order):
        bs = min(64, len(order) - i)
        while bs > 1 and bs * T * (len(ids_list[order[i + bs - 1]]) + 1) * (V + 1) > max_cells:
            bs -= 1          # sorted by length: the last item of the window is the longest
        idx = order[i:i + bs]
        U = max(len(ids_list[j]) for j in idx)
        tg = torch.zeros((len(idx), U), dtype=torch.long, device=enc.device)
        tl = torch.tensor([len(ids_list[j]) for j in idx], dtype=torch.long, device=enc.device)
        for r, j in enumerate(idx):
            tg[r, : len(ids_list[j])] = torch.tensor(ids_list[j], device=enc.device)
        with torch.inference_mode():
            g, _, _ = m.net.decoder(targets=tg, target_length=tl)          # (B, H, U+1)
            logits = m.net.joint.joint(f.expand(len(idx), -1, -1), g.transpose(1, 2))  # (B, T, U+1, V+1)
            nll = AF.rnnt_loss(logits.float(), tg.int(),
                               torch.full((len(idx),), T, dtype=torch.int32, device=enc.device),
                               tl.int(), blank=BLANK, reduction="none")
        for r, j in enumerate(idx):
            out[j] = max(-float(nll[r]), FLOOR)
        i += len(idx)
        del logits
    return out


def greedy_ctc(lp: np.ndarray, voc: list[str]) -> str:
    idx = lp.argmax(-1)
    keep = np.concatenate([[True], idx[1:] != idx[:-1]])
    return "".join(voc[i] for i in idx[keep] if i != BLANK).replace("▁", " ").strip()


def greedy_rnnt(m: Model, enc, elen) -> str:
    res = m.net.decoding.rnnt_decoder_predictions_tensor(encoder_output=enc, encoded_lengths=elen,
                                                          return_hypotheses=False)
    if isinstance(res, tuple):
        res = res[0]
    r = res[0]
    return (r if isinstance(r, str) else r.text).strip()


def main() -> None:
    import argparse
    import json

    import torch

    from salproj import data

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inspect"])
    ap.add_argument("--parquet-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    meta = data.load_meta(a.parquet_dir)
    ids = sorted(meta.utt_id)[:3]
    ref = dict(zip(meta.utt_id, meta.text))
    audio = dict(data.iter_audio(a.parquet_dir, set(ids)))
    report = {}
    for name in ("m1", "m2", "m3", "m4"):
        m = load(name, a.device)
        voc = vocab(m)
        rec = {"sp_md5": m.sp_md5, "vocab_head": voc[:5]}
        for u in ids:
            enc, elen = encode(m, audio[u], a.device)
            lp = ctc_logprobs(m, enc, elen)
            hyp = greedy_ctc(lp.cpu().numpy(), voc)
            rec[u] = {"ref": ref[u], "ctc": hyp, "T": int(elen[0])}
            ll = ctc_loglik(lp, [text_ids(m, ref[u]), text_ids(m, hyp)])
            rec[u]["ctc_ll_ref_hyp"] = [round(x, 2) for x in ll]
            if m.has_rnnt:
                rec[u]["rnnt"] = greedy_rnnt(m, enc, elen)
                rl = rnnt_loglik(m, enc, elen, [text_ids(m, ref[u]), text_ids(m, rec[u]["rnnt"]), []])
                rec[u]["rnnt_ll_ref_hyp_empty"] = [round(x, 2) for x in rl]
        report[name] = rec
        del m
        if a.device == "cuda":
            torch.cuda.empty_cache()
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
