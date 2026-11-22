"""Summarise the P1 power simulation into prereg/power.csv.

Input: results/power/*.csv (copied back from Ada). Power = share of simulations with a fitted
model and one-sided LRT p < 0.05 / K0, K0 = number of candidate contrasts (prereg §6.3).
Simulations whose model could not be fitted count as failures (not supported).

Usage: uv run python scripts/phonology/power_summary.py [results/power] [W2 git sha of the run]
"""

from __future__ import annotations

import datetime as dt
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj import phonology as ph


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "power"
    run_sha = sys.argv[2] if len(sys.argv) > 2 else "unknown"
    files = sorted(src.glob("*.csv"))
    if not files:
        raise SystemExit(f"no simulation files in {src}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    k0 = len(ph.CANDIDATES)
    alpha = 0.05 / k0
    rows = []
    for (c, lor), g in d.groupby(["contrast", "log_or"]):
        sig = (g.p_one < alpha) & g.p_one.notna()
        rows.append({
            "contrast": c, "odds_ratio": round(math.exp(lor), 3),
            "n_sim": len(g), "n_fitted": int(g.p_one.notna().sum()),
            "power": round(float(sig.mean()), 3),
            "power_alpha_0.05": round(float(((g.p_one < 0.05) & g.p_one.notna()).mean()), 3),
            "alpha": round(alpha, 5), "k0": k0,
            "mean_beta": round(float(g.beta.mean()), 3),
            "median_rows": int(g.n_rows.median()), "median_T_rows_lacking": int(g.n_T_lack.median()),
            "re_level_counts": " ".join(f"{int(k)}:{v}" for k, v in
                                        g.re_level.value_counts().sort_index().items()),
            "median_secs": round(float(g.secs.median()), 1),
        })
    out = ROOT / "prereg" / "power.csv"
    with open(out, "w", newline="") as f:
        f.write(f"# generated_by=scripts/phonology/power_summary.py date={dt.date.today()} "
                f"simulation_code_sha={run_sha} seeds=2026*1000+chunk*100+sim\n")
        f.write("# reference-only simulation (no ASR output); model P1/s1 of prereg §5 with the "
                "§5.6 simplification order; power at one-sided alpha = 0.05/K0\n")
        pd.DataFrame(rows).to_csv(f, index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
