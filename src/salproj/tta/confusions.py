"""Phone confusion matrix per L1 (proposal, analysis plan step 2), from the registered primary pass.

Numerators: aligned phone pairs (feature-cost alignment, `hyp_pairs`) inside substituted words of the
M3 CTC decode that have a phone alignment (`phones` table of the primary pass); an empty hyp phone is a
phone deletion. Denominators: every phone of every reference token (G2P of the `text` reference words of
the pass), so a rate is "share of this L1's tokens of phone p that the ASR turned into q".

  python -m salproj.tta.confusions
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

from salproj import data


def main() -> None:
    from salproj.analysis.extract import load_pass
    from salproj.g2p import safe_phones_of

    p = load_pass(Path("outputs/tta/analysis_real"), "primary")
    tok, ph = p["tokens"], p["phones"]
    dec = pd.read_json("results/decodes/lahaja-m3-ctc.jsonl.gz", lines=True, dtype={"speaker_id": str})
    spk = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str})[["speaker_id", "l1_iso"]]
    l1_of_utt = dec[["utt_id", "speaker_id"]].merge(spk, on="speaker_id").set_index("utt_id").l1_iso
    tok = tok.assign(l1=tok.utt_id.map(l1_of_utt))
    denom: Counter = Counter()
    for w, l1 in zip(tok.word, tok.l1, strict=True):
        for q in safe_phones_of(w):
            denom[(l1, q)] += 1
    ph = ph.merge(tok[["tok", "l1"]], on="tok")
    sub = ph[ph.y_pairs == 1].assign(hyp_phone=lambda d: d.hyp_pairs.replace("", "<del>"))
    cm = sub.groupby(["l1", "phone", "hyp_phone"]).size().reset_index(name="n")
    cm["n_ref_phone"] = [denom[(l, q)] for l, q in zip(cm.l1, cm.phone, strict=True)]
    cm["rate_per_1000"] = (1000 * cm.n / cm.n_ref_phone).round(3)
    cm = cm.sort_values(["l1", "n"], ascending=[True, False])
    out = Path("results/tta/confusions_by_l1.csv")
    cm.to_csv(out, index=False)
    top = cm.groupby("l1").head(5)
    top.to_csv("results/tta/confusions_by_l1_top5.csv", index=False)
    for f in (out, Path("results/tta/confusions_by_l1_top5.csv")):
        data.write_meta(f, step="confusions_by_l1", source="outputs/analysis/real passes/primary (read-only copy)",
                        system="lahaja-m3-ctc", alignment="hyp_pairs (feature cost)")
    print(top.to_string(index=False))


if __name__ == "__main__":
    main()
