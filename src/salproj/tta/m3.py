"""LAHAJA paper M3 (Javed et al. 2024): load the NeMo checkpoint and run its CTC head.

Copied from salproj.decode.load_nemo on branch lahaja-conformer (lane pfd), so that lane alt does not
import code from the other lane. The checkpoint is the shared read-only file in ~/sal-project/data.
"""

from __future__ import annotations

import hashlib
import tarfile
import tempfile
from pathlib import Path

M3_PATH = str(Path.home() / "sal-project/data/lahaja_models/m3.nemo")
M3_SHA256 = "f9b9d4f03e2f4191749cd18d9f9c7a5e06cb057d660b928b180b85de54705c52"
HOP = 160          # samples per feature frame (window_stride 0.01 s)
SUBSAMPLING = 4    # feature frames per encoder frame
SAMPLES_PER_FRAME = HOP * SUBSAMPLING


def load_m3(device: str = "cpu", path: str = M3_PATH):
    """Restore M3 after checking its sha256. Dither 0 and pad_to 0 make preprocessing deterministic.

    The checkpoint comes from AI4Bharat's NeMo fork (one-language "multilingual" tokenizer config, joint
    layer `joint.joint_net.2.hi`); the config is rewritten to the upstream hybrid model and the state dict
    must load with strict=True.
    """
    import torch
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    from omegaconf import OmegaConf, open_dict

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    if h.hexdigest() != M3_SHA256:
        raise RuntimeError(f"{path}: sha256 {h.hexdigest()} != {M3_SHA256}")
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
    model.preprocessor.featurizer.dither = 0.0
    model.preprocessor.featurizer.pad_to = 0
    return model


def vocab_of(model) -> tuple[list[str], int]:
    sp = model.tokenizer
    vocab = [sp.ids_to_tokens([i])[0] for i in range(sp.vocab_size)]
    return vocab, len(vocab)


def features(model, wav):
    """(1, 80, T_feat) normalised log-mel features and their length for one waveform."""
    import torch

    sig = torch.from_numpy(wav).unsqueeze(0)
    with torch.inference_mode():
        return model.preprocessor(input_signal=sig, length=torch.tensor([sig.shape[1]]))


def ctc_logprobs(model, feats, flen):
    """CTC log-probabilities (T_enc, V+1) as float32 numpy, from given features."""
    import torch

    with torch.inference_mode():
        enc, elen = model.encoder(audio_signal=feats, length=flen)
        lp = model.ctc_decoder(encoder_output=enc)
    return lp[0, : int(elen[0])].float().log_softmax(-1).numpy()
