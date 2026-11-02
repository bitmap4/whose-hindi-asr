"""Pooled table of `text` -> `verbatim` word differences in the LAHAJA references.

Reference columns only (no audio, no ASR output), pooled over all speakers (no L1 split).
Both sides: normalize_orthographic(nukta="strip_all", digits="words"); `verbatim` with [tags]
removed; word alignment with salproj.align.align (defaults). Writes every (text word,
verbatim words, op) pair seen at least twice to prereg/text_verbatim_pairs.csv. W2 builds
prereg/standardisation_pairs.csv from it by hand (rules in that file's header).

Usage (heavy, ~30 min single core; run on Ada):
  python scripts/phonology/text_verbatim_pairs.py data/derived/lahaja_refs.parquet
"""

from __future__ import annotations

import collections
import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj.align import align
from salproj.normalize import normalize_orthographic


def code_sha() -> str:
    """Git SHA of the code: from git, or from W2_GIT_SHA when run on a synced copy (Ada)."""
    if os.environ.get("W2_GIT_SHA"):
        return os.environ["W2_GIT_SHA"]
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                       check=False)
    if r.returncode != 0:
        raise SystemExit("no git repository and W2_GIT_SHA not set")
    return r.stdout.strip()


def main() -> None:
    refs = pd.read_parquet(sys.argv[1], columns=["text", "verbatim"])
    ops: collections.Counter = collections.Counter()
    pairs: collections.Counter = collections.Counter()
    for r in refs.itertuples():
        v = re.sub(r"\[[^\]]*\]", " ", r.verbatim)
        t = normalize_orthographic(r.text, nukta="strip_all", digits="words").text
        v = normalize_orthographic(v, nukta="strip_all", digits="words").text
        for tok in align(t, v).tokens:
            ops[tok.op] += 1
            if tok.op != "C":
                pairs[(tok.ref_word or "", " ".join(tok.hyp_words), tok.op)] += 1
    n = sum(ops.values())
    out = ROOT / "prereg" / "text_verbatim_pairs.csv"
    sha = code_sha()
    rows = [{"text_word": a, "verbatim_words": b, "op": op, "count": c}
            for (a, b, op), c in pairs.most_common() if c >= 2]
    with open(out, "w", newline="") as f:
        f.write(f"# generated_by=scripts/phonology/text_verbatim_pairs.py git_sha={sha} "
                f"date={dt.date.today().isoformat()} seed=none\n")
        f.write(f"# pooled over all speakers; text tokens {n}; ops "
                + " ".join(f"{k}={v}" for k, v in sorted(ops.items())) + "\n")
        pd.DataFrame(rows).to_csv(f, index=False)
    print(f"wrote {out}: {len(rows)} pairs; ops {dict(ops)}")


if __name__ == "__main__":
    main()
