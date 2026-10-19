"""Summarise the validation runs on simulated decodes (results/analysis/simulation/<run>/).

Planted truth (salproj.analysis.simulate): scenario "planted" has log OR = log 3 on target units
of lacking L1s for CORONAL_NE, VLEN and SCHWA_FINAL; BREATHY and every contrast of scenario
"null" have none. Writes results/analysis/simulation/validation_summary.csv and
validation_null_replicates.csv (one-sided p < 0.05 share over the null replicates).

Usage: uv run python scripts/analysis/sim_validation.py [results/analysis/simulation]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj.analysis.provenance import write_csv
from salproj.analysis.simulate import PLANTED


def main() -> None:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/analysis/simulation"
    rows, reps = [], []
    for d in sorted(p for p in base.iterdir() if (p / "decisions.json").exists()):
        dec = json.loads((d / "decisions.json").read_text())
        if not dec["provenance"].get("simulated"):
            raise SystemExit(f"{d} is not marked simulated")
        scen = "planted" if d.name.startswith("planted") else "null"
        fits = pd.read_csv(d / "all_fits.csv", keep_default_na=False)
        conf = pd.read_csv(d / "h1_confirmatory.csv")
        for r in fits[fits.variant.eq("primary") | fits.model.eq("O1")].itertuples():
            truth = PLANTED[scen].get(r.contrast, 0.0)
            rows.append({"run": d.name, "scenario": scen, "model": r.model,
                         "contrast": r.contrast, "planted_log_or": truth, "status": r.status,
                         "level": r.level, "beta": r.beta, "ci_lo": r.ci_lo, "ci_hi": r.ci_hi,
                         "p_one": r.p_one, "p_perm": r.p_perm})
        for c in conf.itertuples():
            reps.append({"run": d.name, "scenario": scen, "contrast": c.contrast,
                         "beta": c.beta, "p_used": c.p_used, "p_holm": c.p_holm,
                         "supported": c.supported, "gate": dec["gate"]["augment_transfer_rule"]})
    s = pd.DataFrame(rows)
    write_csv(s, base / "validation_summary.csv", simulated=True)
    r = pd.DataFrame(reps)
    write_csv(r, base / "validation_confirmatory_by_run.csv", simulated=True)
    nul = r[r.scenario == "null"]
    if len(nul):
        g = nul.groupby("contrast").agg(n_runs=("run", "nunique"),
                                        share_p_lt_05=("p_used", lambda x: (x < 0.05).mean()),
                                        share_supported=("supported", "mean"),
                                        mean_beta=("beta", "mean"), sd_beta=("beta", "std"))
        gate = nul.groupby("run").gate.first().mean()
        g["share_runs_gate_passed"] = gate
        write_csv(g.reset_index(), base / "validation_null_replicates.csv", simulated=True)
        print(g.to_string())
    print(s[s.model.isin(["P1", "S1", "O1"])].to_string())


if __name__ == "__main__":
    main()
