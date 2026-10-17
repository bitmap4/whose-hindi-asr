"""LAHAJA loading, speaker table and minimal text normalisation for WER.

LAHAJA on the HF Hub (`ai4bharat/Lahaja`) is 4 parquet shards with one row per
utterance. The audio column `audio_filepath` holds {bytes: WAV, path: name}.
The audio file name stem is the only unique utterance key (`fname` is a
recording id shared by all chunks of one recording). See docs/data.md.
"""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LAHAJA_REPO = "ai4bharat/Lahaja"
LAHAJA_REVISION = "d4ffd2ecbdd933e37c917ddcf620eef159ceb3a7"
SAMPLE_RATE = 16000
N_UTTS = 6152
N_SPEAKERS = 132

META_COLUMNS = [
    "verbatim", "normalized", "text", "duration", "scenario", "fname", "native_language",
    "gender", "age_group", "native_state", "native_district", "sp_id", "lang",
]

_FNAME_RE = re.compile(r"^(?P<fname>\d+)_f(?P<rec_idx>\d+)_chunk_(?P<chunk>\d+)_subchunk_(?P<subchunk>\d+)\.wav$")

# L1 name (as in LAHAJA `native_language`) -> (ISO 639-3 individual code, family, subgroup).
# Individual codes, not macrolanguage codes: Nepali npi (macro nep), Odia ory (macro ori),
# Konkani gom (Goan Konkani; macro kok; all 7 LAHAJA Konkani speakers are from Goa).
L1_INFO: dict[str, tuple[str, str, str]] = {
    "Assamese": ("asm", "Indo-European", "Indo-Aryan"),
    "Bengali": ("ben", "Indo-European", "Indo-Aryan"),
    "Bodo": ("brx", "Sino-Tibetan", "Tibeto-Burman (Boro-Garo)"),
    "Dogri": ("dgo", "Indo-European", "Indo-Aryan"),
    "Gujarati": ("guj", "Indo-European", "Indo-Aryan"),
    "Hindi": ("hin", "Indo-European", "Indo-Aryan"),
    "Kannada": ("kan", "Dravidian", "South Dravidian"),
    "Kashmiri": ("kas", "Indo-European", "Indo-Aryan (Dardic)"),
    "Konkani": ("gom", "Indo-European", "Indo-Aryan"),
    "Maithili": ("mai", "Indo-European", "Indo-Aryan"),
    "Malayalam": ("mal", "Dravidian", "South Dravidian"),
    "Marathi": ("mar", "Indo-European", "Indo-Aryan"),
    "Nepali": ("npi", "Indo-European", "Indo-Aryan"),
    "Odia": ("ory", "Indo-European", "Indo-Aryan"),
    "Punjabi": ("pan", "Indo-European", "Indo-Aryan"),
    "Sindhi": ("snd", "Indo-European", "Indo-Aryan"),
    "Tamil": ("tam", "Dravidian", "South Dravidian"),
    "Telugu": ("tel", "Dravidian", "South-Central Dravidian"),
    "Urdu": ("urd", "Indo-European", "Indo-Aryan"),
}

# District label fixes. Only unambiguous ones; raw value is kept in the speaker table.
DISTRICT_FIXES: dict[tuple[str, str], str] = {("Goa", "North"): "North Goa"}


def parquet_files(parquet_dir: str | Path) -> list[Path]:
    files = sorted(Path(parquet_dir).glob("test-*.parquet"))
    if len(files) != 4:
        raise FileNotFoundError(f"expected 4 LAHAJA parquet shards in {parquet_dir}, found {len(files)}")
    return files


def parse_audio_name(name: str) -> dict[str, str | int]:
    m = _FNAME_RE.match(name)
    if m is None:
        raise ValueError(f"unexpected LAHAJA audio name: {name!r}")
    d = m.groupdict()
    return {"fname": d["fname"], "rec_idx": int(d["rec_idx"]), "chunk": int(d["chunk"]),
            "subchunk": int(d["subchunk"])}


def load_meta(parquet_dir: str | Path) -> pd.DataFrame:
    """All non-audio columns plus utt_id and parsed file-name fields. Audio bytes are not loaded."""
    frames = []
    for f in parquet_files(parquet_dir):
        tb = pq.read_table(f, columns=META_COLUMNS + ["audio_filepath"])
        # Read only the `path` child of the audio struct.
        paths = tb.column("audio_filepath").combine_chunks().field("path").to_pylist()
        df = tb.drop(["audio_filepath"]).to_pandas()
        df["audio_name"] = paths
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    parsed = pd.DataFrame([parse_audio_name(n) for n in df["audio_name"]])
    if not (parsed["fname"] == df["fname"]).all():
        raise ValueError("audio name prefix does not match `fname`")
    df["utt_id"] = df["audio_name"].str.removesuffix(".wav")
    df[["rec_idx", "chunk", "subchunk"]] = parsed[["rec_idx", "chunk", "subchunk"]]
    df = df.rename(columns={"sp_id": "speaker_id"})
    if len(df) != N_UTTS or df["utt_id"].nunique() != N_UTTS:
        raise ValueError(f"expected {N_UTTS} unique utterances, got {len(df)} / {df['utt_id'].nunique()}")
    return df.sort_values("utt_id").reset_index(drop=True)


def iter_audio(parquet_dir: str | Path, utt_ids: set[str] | None = None) -> Iterator[tuple[str, np.ndarray]]:
    """Yield (utt_id, float32 mono waveform at 16 kHz). Fails on any other format."""
    import soundfile as sf

    for f in parquet_files(parquet_dir):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(columns=["audio_filepath"], batch_size=64):
            col = batch.column(0)
            for name, data in zip(col.field("path").to_pylist(), col.field("bytes").to_pylist()):
                utt_id = name.removesuffix(".wav")
                if utt_ids is not None and utt_id not in utt_ids:
                    continue
                wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
                if sr != SAMPLE_RATE or wav.ndim != 1:
                    raise ValueError(f"{utt_id}: sr={sr} ndim={wav.ndim}, expected 16 kHz mono")
                yield utt_id, wav


def speaker_table(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per speaker. Fails if any speaker has more than one value for a speaker field."""
    fields = ["native_language", "native_state", "native_district", "gender", "age_group"]
    g = meta.groupby("speaker_id")
    bad = {c: int((g[c].nunique() > 1).sum()) for c in fields}
    if any(bad.values()):
        raise ValueError(f"speakers with inconsistent metadata: {bad}")
    unknown = set(meta["native_language"]) - set(L1_INFO)
    if unknown:
        raise ValueError(f"L1 names without ISO mapping: {sorted(unknown)}")
    sp = g.agg(
        l1_name=("native_language", "first"),
        state=("native_state", "first"),
        district_raw=("native_district", "first"),
        gender=("gender", "first"),
        age_group=("age_group", "first"),
        minutes=("duration", lambda d: round(d.sum() / 60, 3)),
        n_utts=("utt_id", "size"),
        n_read=("scenario", lambda s: int((s == "Read").sum())),
        n_extempore=("scenario", lambda s: int((s == "Extempore").sum())),
    ).reset_index()
    sp["l1_iso"] = sp["l1_name"].map(lambda x: L1_INFO[x][0])
    sp["family"] = sp["l1_name"].map(lambda x: L1_INFO[x][1])
    sp["subgroup"] = sp["l1_name"].map(lambda x: L1_INFO[x][2])
    sp["district"] = [DISTRICT_FIXES.get((s, d), d) for s, d in zip(sp["state"], sp["district_raw"])]
    cols = ["speaker_id", "l1_iso", "l1_name", "family", "subgroup", "state", "district",
            "district_raw", "gender", "age_group", "minutes", "n_utts", "n_read", "n_extempore"]
    return sp[cols].sort_values(["l1_iso", "speaker_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Minimal normalisation for WER/CER (documented in docs/data.md).
# Deliberately NOT done: nukta folding, chandrabindu/anusvara folding, spelling
# variants, number verbalisation, script transliteration (W3 owns those).
# ---------------------------------------------------------------------------
_TAG_RE = re.compile(r"\[[^\]]*\]")
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), " ")
_WS_RE = re.compile(r"\s+")


def _is_punct(ch: str) -> bool:
    # Unicode P* (includes danda U+0964, double danda U+0965) and S* (symbols such as $, %, +).
    return unicodedata.category(ch)[0] in "PS"


def normalize_min(s: str) -> str:
    """NFC; drop [..] tags; zero-width chars -> space; punctuation/symbols -> space;
    lowercase Latin; collapse whitespace."""
    s = unicodedata.normalize("NFC", s)
    s = _TAG_RE.sub(" ", s)
    s = s.translate(_ZERO_WIDTH)
    s = "".join(" " if _is_punct(ch) else ch for ch in s)
    s = s.lower()
    return _WS_RE.sub(" ", s).strip()


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def git_sha() -> str:
    """Code revision. On Ada (no .git) it comes from $SALPROJ_GIT_SHA, set by scripts/ada/sync.sh."""
    import os
    import subprocess

    env = os.environ.get("SALPROJ_GIT_SHA")
    if env:
        return env
    root = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], check=True,
                             capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain",
                                "--untracked-files=no", "--", "src"],
                               check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError("no git SHA: set SALPROJ_GIT_SHA or run inside the git checkout") from e
    return sha + ("-dirty" if dirty else "")


def write_meta(out_path: str | Path, **fields) -> Path:
    """Write <out_path>.meta.json with git SHA, UTC date and the given fields."""
    import datetime
    import json

    meta = {"git_sha": git_sha(),
            "date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            **fields}
    p = Path(str(out_path) + ".meta.json")
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="LAHAJA metadata tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("speakers", help="write one-row-per-speaker table")
    sp.add_argument("--parquet-dir", required=True)
    sp.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "speakers":
        meta = load_meta(args.parquet_dir)
        tab = speaker_table(meta)
        if len(tab) != N_SPEAKERS:
            raise ValueError(f"expected {N_SPEAKERS} speakers, got {len(tab)}")
        tab.to_csv(args.out, index=False)
        write_meta(args.out, script="python -m salproj.data speakers",
                   dataset=LAHAJA_REPO, dataset_revision=LAHAJA_REVISION,
                   n_speakers=len(tab), n_utts=int(tab["n_utts"].sum()))
        print(f"wrote {args.out}: {len(tab)} speakers, {int(tab['n_utts'].sum())} utterances")


if __name__ == "__main__":
    main()
