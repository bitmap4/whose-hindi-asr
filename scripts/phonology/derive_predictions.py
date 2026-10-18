"""Derive L1 x contrast predictions and L1-Hindi distances from phoneme inventories.

Reads only inventories, literature codings and speaker metadata (no ASR output). Writes:
  prereg/predictions.csv          L1 x contrast: status (lack/have/tie), graded lack, substitution
  prereg/contrasts.csv            contrast definitions (Hindi targets, comparison rule, theory)
  prereg/inventories_selected.csv inventories used per L1
  prereg/groups.csv               L1s and speakers per status; confirmatory rule per contrast
  prereg/substitutions.csv        L1 x contrast x target phone -> predicted hypothesis phones
  prereg/distances.csv            L1-Hindi distances for H2 (over the confirmatory contrasts)

The confirmatory rule needs prereg/power.csv (scripts/phonology/power_p1.R). Without it,
groups.csv says "power not computed" and distances use the candidates passing the count rule.

Usage: uv run python scripts/phonology/derive_predictions.py
"""

from __future__ import annotations

import datetime as dt
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj import phonology as ph

DATA = ROOT / "data" / "phoible"
PREREG = ROOT / "prereg"
INPUTS = ["src/salproj/phonology.py", "scripts/phonology", "prereg/inventories_nonphoible.csv",
          "prereg/overrides.csv", "prereg/schwa_coding.csv", "prereg/power.csv"]


def git_sha() -> str:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *INPUTS], cwd=ROOT,
                           capture_output=True, text=True, check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def header() -> str:
    return (
        f"# generated_by=scripts/phonology/derive_predictions.py git_sha={git_sha()} "
        f"date={dt.date.today().isoformat()}\n"
        f"# phoible={ph.PHOIBLE['repo']} tag={ph.PHOIBLE['tag']} commit={ph.PHOIBLE['commit']} "
        f"sha256={ph.PHOIBLE['sha256']}\n"
        "# rule: graded = mean lack over inventories (lack per inventory = mean of core-only and "
        "all-segment scores); status = lack if graded > 0.5, have if < 0.5, tie if = 0.5; "
        "seed: none (deterministic)\n"
    )


def write(df: pd.DataFrame, path: Path) -> None:
    with open(path, "w", newline="") as f:
        f.write(header())
        df.to_csv(f, index=False)
    print(f"wrote {path.relative_to(ROOT)} ({len(df)} rows)")


def main() -> None:
    csv = DATA / "phoible.csv"
    got = ph.sha256(csv)
    if got != ph.PHOIBLE["sha256"]:
        raise SystemExit(f"phoible.csv checksum {got} != {ph.PHOIBLE['sha256']}; "
                         "run scripts/phonology/fetch_phoible.sh")
    invs = ph.load_inventories(csv, DATA / "InventoryID-Bibtex.csv",
                               PREREG / "inventories_nonphoible.csv")
    overrides = ph.load_overrides(PREREG / "overrides.csv")
    schwa = ph.load_schwa_coding(PREREG / "schwa_coding.csv")
    pred = ph.derive_predictions(invs, overrides, schwa)

    spk = pd.read_csv(ROOT / "results" / "speakers.csv", dtype=str)
    unknown = set(spk.l1_iso) - set(ph.LANG_BY_CODE)
    if unknown:
        raise SystemExit(f"speaker L1 codes without inventory: {unknown}")
    n_spk = spk.l1_iso.value_counts().to_dict()

    groups = ph.family_counts(pred, n_spk)
    power_csv = PREREG / "power.csv"
    power = {}
    if power_csv.exists():
        pw = ph.read_commented_csv(power_csv)
        pw = pw[pw.odds_ratio.astype(float).round(3) == 2.0]  # rule: power at OR = 2
        power = dict(zip(pw.contrast, pw.power.astype(float)))
    res = [ph.confirmatory_rule(r, power.get(r.contrast)) for _, r in groups.iterrows()]
    groups["power"] = groups.contrast.map(power)
    groups["confirmatory"] = [int(ok) for ok, _ in res]
    groups["why_not"] = [why for _, why in res]
    count_ok = [r.contrast for _, r in groups.iterrows()
                if r.candidate and ph.confirmatory_rule(r, 1.0)[0]]
    write(groups, PREREG / "groups.csv")
    tested = [c for c in groups[groups.confirmatory == 1].contrast] or count_ok

    pred["confirmatory"] = pred.contrast.isin(tested).astype(int)
    for r in ph.RULES[1:]:
        pred[f"status_{r}"] = pred[r].astype(float).map(ph.status)
    pred["status_threshold_ge"] = pred.primary_mean.astype(float).map(
        lambda g: "lack" if g >= 0.5 else "have")
    cols = ["l1", "l1_code", "glottocode", "family", "contrast", "contrast_name", "candidate",
            "confirmatory", "status", "lacks_contrast", "graded", "derived_graded",
            "substitution", "override", "source", "n_inventories", "inventory_ids",
            "per_inventory_lack", *ph.RULES, *[f"status_{r}" for r in ph.RULES[1:]],
            "status_threshold_ge"]
    write(pred[cols].rename(columns={"substitution": "predicted_substitution"}),
          PREREG / "predictions.csv")

    write(pd.DataFrame([{
        "contrast": c.id, "name": c.name, "candidate": int(c.candidate),
        "confirmatory": int(c.id in tested), "domain": c.domain,
        "hindi_targets": " ".join(c.targets),
        "hindi_targets_phoible": " ".join(c.targets_phoible),
        "comparison": ("vowel-final words" if c.domain == "word" else
                       f"other {c.domain}s except: {' '.join(c.partners) or '-'}"
                       + ("; word-final phone excluded" if c.non_final else "")),
        "default_substitution": c.default_substitution,
        "derivation": ("literature (prereg/schwa_coding.csv)" if c.predicate is None else
                       "inventory" + (" + allophones" if c.use_allophones else "")),
        "theory": c.theory, "note": c.note,
    } for c in ph.CONTRASTS]), PREREG / "contrasts.csv")

    subs = []
    for r in pred[(pred.status == "lack") & (pred.l1_code != "hin")].itertuples():
        for tgt, hyp in ph.predicted_hyp_phones(r.contrast, r.substitution).items():
            subs.append({"l1_code": r.l1_code, "contrast": r.contrast, "target": tgt,
                         "predicted_hyp_phones": " ".join(sorted(hyp))})
    write(pd.DataFrame(subs), PREREG / "substitutions.csv")

    rows = []
    for code, li in invs.items():
        for inv in li:
            rows.append({
                "l1_code": code, "l1": ph.LANG_BY_CODE[code].name,
                "inventory_id": inv.inventory_id, "source": inv.source,
                "reference": inv.reference, "dialect": inv.dialect,
                "n_segments": len(inv.segs), "n_marginal": sum(s.marginal for s in inv.segs),
                "n_allophones": len(inv.allo),
                "reassigned": ph.REASSIGNED_INVENTORIES.get(inv.inventory_id, ("", ""))[1],
            })
    write(pd.DataFrame(rows), PREREG / "inventories_selected.csv")

    ft = ph.feature_table(ph.load_phoible(csv))
    write(ph.distances(invs, pred, ft, tested), PREREG / "distances.csv")

    print("candidates passing the count rule:", ", ".join(count_ok))
    print("confirmatory (count rule and power):", ", ".join(groups[groups.confirmatory == 1]
                                                            .contrast) or "power not computed")
    m = pred.pivot(index="l1_code", columns="contrast", values="status")
    print(m[[c.id for c in ph.CONTRASTS]].to_string())


if __name__ == "__main__":
    main()
