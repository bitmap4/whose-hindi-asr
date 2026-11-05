"""Provenance and the decode lock (prereg §1, R2-5).

Every analysis entry point calls :func:`verify_decode_lock` first. It reads the
lock file (default ``prereg/decode_lock.csv``), recomputes the sha256 of every
listed decode file and stops (``SystemExit``) on any mismatch, on a missing
file or when one of the four registered decode files is not listed.

Lock format (W1 writes it): a CSV, optional leading ``#`` lines, with a column
naming the file (``file``, ``path``, ``filename``, ``output`` or ``decode``;
matched by base name) and a column ``sha256``.

Git information on Ada comes from ``.git_prov.json`` (written by
``scripts/analysis/sync_ada.sh``) or ``$SALPROJ_GIT_SHA``; locally from git.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd

from salproj.analysis import SYSTEMS

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOCK = ROOT / "prereg" / "decode_lock.csv"
DEFAULT_DECODES = ROOT / "results" / "decodes"
PREREG_TAG = "prereg-v2"
DECODE_TAG = "prereg-v2-decodes"
_FILE_COLS = ("file", "path", "filename", "output", "decode")


class LockError(SystemExit):
    """Decode lock missing or violated: the analysis must not run."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def read_lock(lock: Path) -> dict[str, str]:
    """Base name -> sha256 from the lock file."""
    if not lock.exists():
        raise LockError(f"decode lock {lock} does not exist; the analysis may not read decodes "
                        "before W1 writes it and the lead tags it (prereg §1)")
    with open(lock, encoding="utf-8") as f:
        lines = [ln for ln in f if not ln.startswith("#") and ln.strip()]
    from io import StringIO

    df = pd.read_csv(StringIO("".join(lines)), dtype=str, keep_default_na=False)
    cols = {c.strip().lower(): c for c in df.columns}
    fcol = next((cols[c] for c in _FILE_COLS if c in cols), None)
    if fcol is None or "sha256" not in cols:
        raise LockError(f"{lock}: need a file column ({'/'.join(_FILE_COLS)}) and a sha256 column, "
                        f"got {list(df.columns)}")
    out: dict[str, str] = {}
    for f, s in zip(df[fcol], df[cols["sha256"]], strict=True):
        name = Path(f.strip()).name
        if name in out and out[name] != s.strip().lower():
            raise LockError(f"{lock}: two different sha256 for {name}")
        out[name] = s.strip().lower()
    return out


def verify_decode_lock(decodes_dir: Path = DEFAULT_DECODES, lock: Path = DEFAULT_LOCK,
                       systems: tuple[str, ...] = SYSTEMS) -> dict[str, str]:
    """Check every registered decode file against the lock; stop on any problem.

    Returns base name -> verified sha256.
    """
    want = read_lock(Path(lock))
    decodes_dir = Path(decodes_dir)
    for s in systems:
        if f"{s}.jsonl.gz" not in want:
            raise LockError(f"{lock} does not list {s}.jsonl.gz")
    checked = {}
    for name, sha in sorted(want.items()):
        p = decodes_dir / name
        if not p.exists():
            raise LockError(f"locked decode file {p} is missing")
        got = sha256_file(p)
        if got != sha:
            raise LockError(f"sha256 mismatch for {p}: lock {sha}, file {got}; stop (prereg R2-5)")
        checked[name] = got
    return checked


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True,
                              text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_info() -> dict:
    """SHA, describe and the prereg tags. Ada: ``.git_prov.json`` from sync_ada.sh."""
    prov = ROOT / ".git_prov.json"
    if prov.exists():
        info = json.loads(prov.read_text())
        info["source"] = ".git_prov.json"
        return info
    sha = _git("rev-parse", "HEAD")
    if sha is None:
        env = os.environ.get("SALPROJ_GIT_SHA")
        if not env:
            raise RuntimeError("no git SHA: run inside the checkout or sync with "
                               "scripts/analysis/sync_ada.sh")
        return {"sha": env, "describe": None, "tags": {}, "dirty": None, "source": "env"}
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts"))
    tags = {}
    for t in (PREREG_TAG, DECODE_TAG):
        s = _git("rev-list", "-n", "1", t)
        if s:
            tags[t] = s
    return {"sha": sha, "describe": _git("describe", "--tags", "--always", "--dirty"),
            "tags": tags, "dirty": dirty, "source": "git"}


def package_versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform(),
           "host": platform.node()}
    for p in ("numpy", "pandas", "pyarrow", "salproj"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = "not installed"
    return out


def prereg_hashes() -> dict[str, str]:
    """sha256 of every pre-registration input file used by the analysis."""
    return {p.name: sha256_file(p) for p in sorted((ROOT / "prereg").glob("*.csv"))}


def provenance(**extra) -> dict:
    return {"date_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "git": git_info(), "versions": package_versions(), "prereg_sha256": prereg_hashes(),
            **extra}


def write_json(path: Path, obj: dict, **prov_extra) -> Path:
    """Write ``obj`` with a ``provenance`` block."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"provenance": provenance(**prov_extra), **obj}
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")
    return path


def write_csv(df: pd.DataFrame, path: Path, **prov_extra) -> Path:
    """CSV with a sidecar ``<path>.meta.json`` holding the provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    Path(str(path) + ".meta.json").write_text(
        json.dumps(provenance(**prov_extra), indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8")
    return path
