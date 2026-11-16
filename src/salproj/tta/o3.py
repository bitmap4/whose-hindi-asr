"""O3: the five linguistic levels of the proposal (Table 2) and the share of each L1 group's WER gap
that each level explains. Runs locally from registered results; no new decoding.

Levels from the prediction-free tagger tags (`results/analysis/descriptives/o3_level_shares.csv`,
tagger `tag_free`, primary system M3 CTC, eligible reference tokens):

  segmental phonology  phonological
  prosody              segmentation (exact word splits and merges; the proposal's prosody test)
  morphosyntax         morphosyntactic
  lexicon              lexical, named_entity
  orthography          homophone (same G2P phones, different spelling); orthographic variants are
                       already removed by normalisation, so the orthography test below adds WER
                       before and after orthographic normalisation, CER and phone error rate
  (no level)           deletion

Gap: error tokens per reference token minus the Hindi-L1 value; share = level gap / total gap.

  python -m salproj.tta.o3
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from salproj import data
from salproj.analysis import NATIVE_L1

LEVEL = {"phonological": "segmental phonology", "segmentation": "prosody",
         "morphosyntactic": "morphosyntax", "lexical": "lexicon", "named_entity": "lexicon",
         "homophone": "orthography", "orthographic": "orthography", "deletion": "no level (deletion)"}
ORDER = ["segmental phonology", "prosody", "morphosyntax", "lexicon", "orthography", "no level (deletion)"]


def levels() -> pd.DataFrame:
    t = pd.read_csv("results/analysis/descriptives/o3_level_shares.csv")
    t = t[t.tagger == "tag_free"].assign(level=lambda d: d.tag.map(LEVEL))
    if t.level.isna().any():
        raise ValueError(f"unmapped tags: {sorted(t[t.level.isna()].tag.unique())}")
    g = t.groupby(["l1", "level"]).agg(n=("n", "sum"), per_token=("per_token", "sum"),
                                         n_tokens=("n_tokens", "first")).reset_index()
    full = pd.MultiIndex.from_product([sorted(g.l1.unique()), ORDER], names=["l1", "level"])
    g = g.set_index(["l1", "level"]).reindex(full).reset_index()
    g["n"] = g.n.fillna(0).astype(int)
    g["per_token"] = g.per_token.fillna(0.0)
    g["n_tokens"] = g.groupby("l1").n_tokens.transform("max")
    base = g[g.l1 == NATIVE_L1].set_index("level").per_token
    g["gap_vs_native"] = g.per_token - g.level.map(base)
    tot = g.groupby("l1").gap_vs_native.transform("sum")
    g["share_of_gap"] = np.where((g.l1 != NATIVE_L1) & (tot > 0), g.gap_vs_native / tot, np.nan)
    g["total_gap"] = tot
    return g


def orthography() -> pd.DataFrame:
    """WER (minimal normalisation), WER after orthographic normalisation, CER and PER per L1."""
    from salproj.g2p import safe_phones_of
    from salproj.normalize import normalize_orthographic

    spk = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str})[["speaker_id", "l1_iso"]]
    l1 = dict(zip(spk.speaker_id, spk.l1_iso, strict=True))
    rows = []
    for system in ("lahaja-m3-ctc", "lahaja-m3-rnnt"):
        dec = pd.read_json(f"results/decodes/{system}.jsonl.gz", lines=True, dtype={"speaker_id": str})
        acc: dict[str, np.ndarray] = {}
        for r in dec.itertuples():
            ref, hyp = data.normalize_min(r.ref_text), data.normalize_min(r.hyp)
            ro = normalize_orthographic(ref).text
            ho = normalize_orthographic(hyp).text
            rp = [p for w in ref.split() for p in safe_phones_of(w)]
            hp = [p for w in hyp.split() for p in safe_phones_of(w)]
            v = np.array([Levenshtein.distance(ref.split(), hyp.split()), len(ref.split()),
                          Levenshtein.distance(ro.split(), ho.split()), len(ro.split()),
                          Levenshtein.distance(ref, hyp), len(ref),
                          Levenshtein.distance(rp, hp), len(rp)], dtype=np.int64)
            k = l1[r.speaker_id]
            acc[k] = acc.get(k, 0) + v
        for k, v in sorted(acc.items()):
            rows.append({"system": system, "l1": k, "wer_min": round(100 * v[0] / v[1], 2),
                         "wer_orth": round(100 * v[2] / v[3], 2), "cer": round(100 * v[4] / v[5], 2),
                         "per": round(100 * v[6] / v[7], 2)})
    return pd.DataFrame(rows)


def main() -> None:
    out = Path("results/tta")
    lv = levels()
    lv.to_csv(out / "o3_five_levels.csv", index=False)
    wide = lv[lv.l1 != NATIVE_L1].pivot(index="l1", columns="level", values="share_of_gap")[ORDER]
    wide = wide.assign(total_gap_per_100_tokens=lv[lv.l1 != NATIVE_L1].groupby("l1").total_gap.first() * 100)
    wide.round(3).to_csv(out / "o3_gap_shares_wide.csv")
    ot = orthography()
    ot.to_csv(out / "o3_orthography.csv", index=False)
    for p in ("o3_five_levels.csv", "o3_gap_shares_wide.csv", "o3_orthography.csv"):
        data.write_meta(out / p, step="o3", mapping=LEVEL, source="results/analysis/descriptives/o3_level_shares.csv")
    print(wide.round(2).to_string())
    print(ot[ot.system == "lahaja-m3-ctc"].to_string(index=False))


if __name__ == "__main__":
    main()
