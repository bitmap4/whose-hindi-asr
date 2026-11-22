"""Copy the LAHAJA reference columns (no audio, no ASR output) into a small parquet file.

Output: data/derived/lahaja_refs.parquet (git-ignored), used by text_verbatim_pairs.py and
build_power_table.py. Row order = parquet shard order; `row` is the row number.

Usage: uv run python scripts/phonology/extract_refs.py [lahaja_parquet_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
COLS = ["sp_id", "native_language", "scenario", "duration", "fname", "text", "normalized",
        "verbatim"]


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "lahaja" / "data"
    files = sorted(src.glob("test-*.parquet"))
    if not files:
        raise SystemExit(f"no LAHAJA parquet files in {src}")
    df = pd.concat([pq.read_table(f, columns=COLS).to_pandas() for f in files],
                   ignore_index=True)
    df.insert(0, "row", range(len(df)))
    out = ROOT / "data" / "derived" / "lahaja_refs.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"wrote {out} ({len(df)} utterances, {df.sp_id.nunique()} speakers)")


if __name__ == "__main__":
    main()
