"""Data files for the report's figures (paper/figures/*.dat), from committed results.

  python -m salproj.tta.report_data
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

NAMES = {"asm": "Assamese", "ben": "Bengali", "brx": "Bodo", "dgo": "Dogri", "gom": "Konkani",
         "guj": "Gujarati", "hin": "Hindi", "kan": "Kannada", "kas": "Kashmiri", "mai": "Maithili",
         "mal": "Malayalam", "mar": "Marathi", "npi": "Nepali", "ory": "Odia", "pan": "Punjabi",
         "snd": "Sindhi", "tam": "Tamil", "tel": "Telugu", "urd": "Urdu"}


def main() -> None:
    out = Path("paper/figures")
    out.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv("results/tta/o5_o5v1_test_wer.csv")
    x = r[(r.system == "full@xfit") & (r.test == "all") & r.group.str.startswith("l1:")].copy()
    x["l1"] = x.group.str[3:]
    x["name"] = x.l1.map(NAMES)
    x = x.sort_values("base_wer").reset_index(drop=True)
    x["i"] = range(len(x))
    x[["i", "name", "speakers", "base_wer", "wer", "rel"]].to_csv(out / "per_l1.dat", sep=" ", index=False)
    print(x[["i", "name", "base_wer", "wer"]].to_string(index=False))


if __name__ == "__main__":
    main()
