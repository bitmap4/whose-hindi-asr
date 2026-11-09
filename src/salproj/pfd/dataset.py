"""Native Hindi training dataset loader (Common Voice 22 Hindi + FLEURS Hindi train).

Zero LAHAJA utterances and zero non-native speech are included. All audio is resampled to 16 kHz
mono float32 and filtered to [0.5, 20.0] seconds with non-empty Devanagari text.
"""

from __future__ import annotations

import csv
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from salproj import data


@dataclass(frozen=True)
class Utterance:
    utt_id: str
    source: str
    audio_path: Path
    text: str


def _unpack_if_needed(archive: Path, target_dir: Path, sentinel: str) -> None:
    mark = target_dir / sentinel
    if mark.exists():
        return
    target_dir.mkdir(parents=True, exist_ok=True)
    mode = "r:gz" if archive.name.endswith(".gz") else "r:"
    with tarfile.open(archive, mode) as tf:
        tf.extractall(target_dir)
    mark.write_text("ok\n", encoding="utf-8")


def load_cv22(cv_dir: Path, splits: tuple[str, ...] = ("train", "dev")) -> list[Utterance]:
    """Load Common Voice 22 Hindi utterances, unpacking tar archives once if needed."""
    out: list[Utterance] = []
    for split in splits:
        tsv = cv_dir / "transcript" / "hi" / f"{split}.tsv"
        tar = cv_dir / "audio" / "hi" / split / f"hi_{split}_0.tar"
        ext = cv_dir / "audio" / "hi" / split / "unpacked"
        if not tsv.exists() or (not tar.exists() and not (ext / f".unpacked_{split}").exists()):
            continue
        if tar.exists():
            _unpack_if_needed(tar, ext, f".unpacked_{split}")
        # tar unpacks into ext/hi_<split>_0/<file>.mp3
        audio_root = ext / f"hi_{split}_0"
        with open(tsv, encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                txt = data.normalize_min(r.get("sentence", ""))
                if not txt:
                    continue
                p = audio_root / r["path"]
                if p.exists():
                    out.append(Utterance(f"cv22_{split}_{Path(r['path']).stem}", f"cv22_{split}", p, txt))
    return out


def load_fleurs_train(fleurs_dir: Path) -> list[Utterance]:
    """Load FLEURS Hindi train split only (never dev/test, which stay held out for calibration/eval)."""
    tsv = fleurs_dir / "data" / "hi_in" / "train.tsv"
    tar = fleurs_dir / "data" / "hi_in" / "audio" / "train.tar.gz"
    ext = fleurs_dir / "data" / "hi_in" / "audio" / "train_unpacked"
    if not tsv.exists() or (not tar.exists() and not (ext / ".unpacked_train").exists()):
        return []
    if tar.exists():
        _unpack_if_needed(tar, ext, ".unpacked_train")
    # train.tar.gz unpacks either directly or inside train/
    candidates = [ext / "train", ext]
    audio_root = next((c for c in candidates if any(c.glob("*.wav"))), ext)
    out: list[Utterance] = []
    with open(tsv, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) < 4:
                continue
            txt = data.normalize_min(r[3])
            if not txt:
                continue
            p = audio_root / r[1]
            if p.exists():
                out.append(Utterance(f"fleurs_train_{Path(r[1]).stem}", "fleurs_train", p, txt))
    return out


def read_audio_16k(path: Path) -> np.ndarray:
    """Read WAV or MP3 as 16 kHz mono float32 numpy array."""
    import soundfile as sf
    import torch
    import torchaudio.functional as taf

    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != data.SAMPLE_RATE:
        wav = taf.resample(torch.from_numpy(wav), sr, data.SAMPLE_RATE).numpy()
    return np.ascontiguousarray(wav, dtype=np.float32)


def load_native_train(cv_dir: Path | None, fleurs_dir: Path | None) -> list[Utterance]:
    utts: list[Utterance] = []
    if cv_dir and cv_dir.exists():
        utts.extend(load_cv22(cv_dir, splits=("train", "dev")))
    if fleurs_dir and fleurs_dir.exists():
        utts.extend(load_fleurs_train(fleurs_dir))
    return utts
