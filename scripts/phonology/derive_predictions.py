"""Derive L1 x contrast predictions and L1-Hindi distances from phoneme inventories.

Reads only inventories and literature codings (no ASR output). Writes:
  prereg/predictions.csv          L1 x contrast: lacks_contrast, graded lack, substitution, source
  prereg/contrasts.csv            contrast definitions (Hindi targets, theory)
  prereg/inventories_selected.csv inventories used per L1
  prereg/distances.csv            L1-Hindi distances for H2
  prereg/groups.csv               speakers per L_s group (needs W1's results/speakers.csv)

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


def git_sha() -> str:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--", "src/salproj/phonology.py", "scripts/phonology",
         "prereg/inventories_nonphoible.csv", "prereg/overrides.csv", "prereg/schwa_coding.csv"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return sha + ("-dirty" if dirty else "")


def header() -> str:
    return (
        f"# generated_by=scripts/phonology/derive_predictions.py git_sha={git_sha()} "
        f"date={dt.date.today().isoformat()}\n"
        f"# phoible={ph.PHOIBLE['repo']} tag={ph.PHOIBLE['tag']} commit={ph.PHOIBLE['commit']} "
        f"sha256={ph.PHOIBLE['sha256']}\n"
        "# rule: graded = mean lack over inventories (lack per inventory = mean of core-only and "
        "all-segment scores); lacks_contrast = graded > 0.5; seed: none (deterministic)\n"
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

    tested = ph.testable_contrasts(pred)
    pred["confirmatory"] = pred.contrast.isin(tested).astype(int)
    for r in ph.RULES[1:]:
        pred[f"lacks_{r}"] = pred[r].map(ph.binary)
    cols = ["l1", "l1_code", "glottocode", "family", "contrast", "contrast_name", "confirmatory",
            "lacks_contrast", "graded", "derived_graded", "substitution", "override", "source",
            "n_inventories", "inventory_ids", "per_inventory_lack", "primary_mean", "union",
            "best_source", "ra_only"] + [f"lacks_{r}" for r in ph.RULES[1:]]
    write(pred[cols].rename(columns={"substitution": "predicted_substitution"}),
          PREREG / "predictions.csv")

    write(pd.DataFrame([{
        "contrast": c.id, "name": c.name, "hindi_targets": " ".join(c.targets),
        "hindi_targets_phoible": " ".join(c.targets_phoible),
        "hindi_partners": " ".join(c.partners), "default_substitution": c.default_substitution,
        "derivation": "inventory" if c.predicate else "literature (prereg/schwa_coding.csv)",
        "confirmatory": int(c.id in tested), "theory": c.theory, "note": c.note,
    } for c in ph.CONTRASTS]), PREREG / "contrasts.csv")

    rows = []
    for code, li in invs.items():
        for inv in li:
            rows.append({
                "l1_code": code, "l1": ph.LANG_BY_CODE[code].name,
                "inventory_id": inv.inventory_id, "source": inv.source,
                "reference": inv.reference, "dialect": inv.dialect,
                "n_segments": len(inv.segs), "n_marginal": sum(s.marginal for s in inv.segs),
                "reassigned": ph.REASSIGNED_INVENTORIES.get(inv.inventory_id, ("", ""))[1],
            })
    write(pd.DataFrame(rows), PREREG / "inventories_selected.csv")

    ft = ph.feature_table(ph.load_phoible(csv))
    write(ph.distances(invs, pred, ft), PREREG / "distances.csv")

    # Speakers per L_s group (speaker metadata only, from W1's results/speakers.csv).
    spk_csv = ROOT / "results" / "speakers.csv"
    if spk_csv.exists():
        spk = pd.read_csv(spk_csv, dtype=str)
        unknown = set(spk.l1_iso) - set(ph.LANG_BY_CODE)
        if unknown:
            raise SystemExit(f"speaker L1 codes without inventory: {unknown}")
        n_by_l1 = spk.l1_iso.value_counts()
        g = []
        for c in ph.CONTRASTS:
            sub = pred[pred.contrast == c.id]
            lack = sub[sub.lacks_contrast == 1].l1_code
            have = sub[(sub.lacks_contrast == 0) & (sub.l1_code != "hin")].l1_code
            g.append({
                "contrast": c.id, "confirmatory": int(c.id in tested),
                "l1_lacking": " ".join(lack), "n_l1_lacking": len(lack),
                "n_speakers_lacking": int(n_by_l1.reindex(lack).fillna(0).sum()),
                "n_l1_having_nonnative": len(have),
                "n_speakers_having_nonnative": int(n_by_l1.reindex(have).fillna(0).sum()),
                "n_speakers_hindi": int(n_by_l1.get("hin", 0)),
            })
        write(pd.DataFrame(g), PREREG / "groups.csv")
    else:
        print(f"{spk_csv} not found; prereg/groups.csv not written")

    print("confirmatory contrasts:", ", ".join(tested))
    m = pred.pivot(index="l1_code", columns="contrast", values="lacks_contrast")
    print(m[[c.id for c in ph.CONTRASTS]].to_string())


if __name__ == "__main__":
    main()
