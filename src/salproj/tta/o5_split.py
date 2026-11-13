"""O5 speaker split (proposal, section "From analysis to mitigation"): 50/50 within each L1.

Half A chooses the mitigation and its settings; half B tests it once. Speakers of each L1 are sorted by
id and permuted with numpy default_rng(2026); the first floor(n/2) go to A, the rest to B, so an L1 with
an odd count has one more speaker in B.

  python -m salproj.tta.o5_split --speakers results/speakers.csv --out results/tta/o5_split.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from salproj import data

SEED = 2026
# Worst five L1s under the locked M3 CTC greedy decode, as fixed in results/pfd/compare_pfd_v3_L4.csv.
WORST5 = ("asm", "kas", "brx", "npi", "dgo")
WORST1 = "asm"


def split(speakers: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for l1 in sorted(speakers.l1_iso.unique()):
        ids = sorted(speakers.loc[speakers.l1_iso == l1, "speaker_id"].astype(str))
        perm = [ids[i] for i in rng.permutation(len(ids))]
        k = len(ids) // 2
        rows += [{"speaker_id": s, "l1_iso": l1, "half": "A" if i < k else "B"} for i, s in enumerate(perm)]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speakers", default="results/speakers.csv")
    ap.add_argument("--out", default="results/tta/o5_split.csv")
    a = ap.parse_args()
    sp = pd.read_csv(a.speakers, dtype={"speaker_id": str})
    out = split(sp)
    out.to_csv(a.out, index=False)
    data.write_meta(a.out, step="o5_split", seed=SEED, n_A=int((out.half == "A").sum()),
                    n_B=int((out.half == "B").sum()), worst1=WORST1, worst5=list(WORST5))
    print(out.groupby(["l1_iso", "half"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
