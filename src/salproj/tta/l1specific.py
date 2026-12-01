"""How L1-specific are the per-L1 phone confusions? (O5 deviation 8, docs/tta_o5.md.)

Counts: substitutions and deletions (p, q) in error words of the registered primary pass (M3 CTC) and
reference phone counts p, per speaker (`salproj.tta.l1chan.speaker_counts`).

1. Replication. Lift of an L1 cell = (smoothed) rate of p -> q among that L1's speakers over the pooled
   rate, for the substitution types with at least 30 errors. Correlation of log lifts between the half-A
   and half-B speakers of the same L1, against 500 shuffles of the L1 labels within each half.
2. Ceiling. For half-B non-native speakers: errors in excess of the pooled half-A rate, in the cells
   that half-A speakers of the same L1 show as typical (rate above 1.5 times pooled, at least 3 errors),
   against the same count in the typical cells of a random other non-native L1 (seed 0).

  python -m salproj.tta.l1specific
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data
from salproj.tta.l1chan import speaker_counts


def main() -> None:
    num, den = speaker_counts(Path("outputs/tta/analysis_real"))
    spk = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str})[["speaker_id", "l1_iso"]]
    split = pd.read_csv("results/tta/o5_split.csv", dtype={"speaker_id": str})[["speaker_id", "half"]]
    spk = spk.merge(split, on="speaker_id")
    S = list(spk.speaker_id)
    labels, half = spk.l1_iso.to_numpy(), spk.half.to_numpy()
    pairs = Counter()
    for s in S:
        pairs.update(num.get(s, Counter()))
    cells = [c for c, n in pairs.items() if n >= 30]
    N = np.array([[num.get(s, Counter()).get(c, 0) for c in cells] for s in S], float)
    D = np.array([[den.get(s, Counter()).get(c[0], 0) for c in cells] for s in S], float)

    def lifts(lab, mask):
        pooled = N[mask].sum(0) / np.maximum(D[mask].sum(0), 1)
        out = {}
        for x in sorted(set(lab)):
            m = mask & (lab == x)
            if m.any():
                r = (N[m].sum(0) + 0.5 * pooled * 20) / (D[m].sum(0) + 20)
                out[x] = np.log(r / np.maximum(pooled, 1e-9))
        return out

    def stat(lab):
        la, lb = lifts(lab, half == "A"), lifts(lab, half == "B")
        x = np.concatenate([la[k] for k in la if k in lb])
        y = np.concatenate([lb[k] for k in la if k in lb])
        return float(np.corrcoef(x, y)[0, 1])

    obs = stat(labels)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(500):
        perm = labels.copy()
        for h in ("A", "B"):
            idx = np.flatnonzero(half == h)
            perm[idx] = rng.permutation(perm[idx])
        null.append(stat(perm))
    null = np.array(null)
    la, lb = lifts(labels, half == "A"), lifts(labels, half == "B")
    rows = [{"l1": x, "p": a, "q": b, "log_lift_A": round(float(la[x][k]), 3), "log_lift_B": round(float(lb[x][k]), 3)}
            for x in la if x in lb for k, (a, b) in enumerate(cells)]
    rep = pd.DataFrame(rows)
    rep["min_log_lift"] = rep[["log_lift_A", "log_lift_B"]].min(axis=1)
    rep = rep.sort_values("min_log_lift", ascending=False)
    summ = pd.DataFrame([{"n_cells": len(cells), "r_observed": round(obs, 3), "r_null_mean": round(float(null.mean()), 3),
                          "r_null_p95": round(float(np.percentile(null, 95)), 3),
                          "p_shuffle": round(float((null >= obs).mean()), 3), "n_shuffles": 500}])
    # ceiling
    l1_of = dict(zip(spk.speaker_id, spk.l1_iso, strict=True))
    A = [s for s in S if l1_of[s] and dict(zip(S, half))[s] == "A"]
    B = [s for s in S if dict(zip(S, half))[s] == "B"]

    def agg(ss):
        n, d = Counter(), Counter()
        for s in ss:
            n.update(num.get(s, Counter()))
            d.update(den.get(s, Counter()))
        return n, d

    pn, pd_ = agg(A)
    pool = {c: v / max(pd_[c[0]], 1) for c, v in pn.items()}
    typical = {}
    for x in set(l1_of.values()):
        n, d = agg([s for s in A if l1_of[s] == x])
        typical[x] = {c for c, v in n.items() if v >= 3 and v / max(d[c[0]], 1) > 1.5 * pool.get(c, 0)}
    rng = np.random.default_rng(0)
    l1s = sorted(set(l1_of.values()))
    tot = own = other_ = 0.0
    for s in B:
        x = l1_of[s]
        if x == "hin":
            continue
        o = rng.choice([y for y in l1s if y not in (x, "hin")])
        n, d = num.get(s, Counter()), den.get(s, Counter())
        tot += sum(n.values())
        own += sum(max(0.0, n.get(c, 0) - pool.get(c, 0) * d.get(c[0], 0)) for c in typical[x])
        other_ += sum(max(0.0, n.get(c, 0) - pool.get(c, 0) * d.get(c[0], 0)) for c in typical[o])
    ceil = pd.DataFrame([{"b_nonnative_phone_errors": int(tot), "excess_own_l1_cells": round(own, 1),
                          "excess_other_l1_cells": round(other_, 1), "share_own": round(100 * own / tot, 2),
                          "share_other": round(100 * other_ / tot, 2),
                          "l1_specific_share": round(100 * (own - other_) / tot, 2)}])
    out = Path("results/tta")
    for name, df in (("l1_confusion_replication", summ), ("l1_confusion_replication_cells", rep.head(40)),
                     ("l1_specific_ceiling", ceil)):
        df.to_csv(out / f"{name}.csv", index=False)
        data.write_meta(out / f"{name}.csv", step="l1specific", source="primary pass (M3 CTC), o5_split")
    print(summ.to_string(index=False))
    print(rep.head(12).to_string(index=False))
    print(ceil.to_string(index=False))


if __name__ == "__main__":
    main()
