"""Sample H3 agreement sites for annotation (prereg §8). Reference text only, no ASR output.

Sites: words of the `verbatim` reference (tags removed, then
`normalize_orthographic(nukta="keep", digits="words")`) that are in the closed list FORMS.
Speakers: non-native (L1 != Hindi), from results/speakers.csv.
Main sample: speakers in sorted id order; for each speaker the sites are shuffled with a
generator seeded 2026 + the speaker's position in that order; then at most 5 के are taken in
shuffled order, and the sample is filled to at most 25 sites in shuffled order.
Pilot: 100 sites drawn uniformly (seed 2026) from all sites of all non-native speakers; it sets
the drop rule (a form with > 50 % "cannot judge" leaves the list) before the main annotation.
Annotators see only the `verbatim` sentence: the output files hold no L1, speaker or ASR column
except an opaque item id; the key file (item id -> speaker, utterance row) stays with the lead.

Usage: uv run python scripts/phonology/h3_sample_sites.py [out_dir]   (default data/derived/h3)
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from salproj.normalize import normalize_orthographic

SEED = 2026
MAX_PER_SPEAKER = 25
MAX_KE = 5
_FORMS_TEXT = (
    "मेरा मेरे मेरी तेरा तेरे तेरी हमारा हमारे हमारी तुम्हारा तुम्हारे तुम्हारी अपना अपने अपनी "
    "उसका उसके उसकी इसका इसके इसकी उनका उनके उनकी इनका इनके इनकी किसका किसके किसकी "
    "का के की था थे थी रहा रहे रही गया गए गई गये गयी हुआ हुए हुई सकता सकते सकती "
    "वाला वाले वाली लगा लगे लगी"
)
FORMS = tuple(unicodedata.normalize("NFC", w) for w in _FORMS_TEXT.split())
KE = unicodedata.normalize("NFC", "के")


def sites(refs: pd.DataFrame, speakers: set[str]) -> pd.DataFrame:
    rows = []
    for r in refs.itertuples():
        if r.sp_id not in speakers:
            continue
        v = re.sub(r"\[[^\]]*\]", " ", r.verbatim)
        words = normalize_orthographic(v, nukta="keep", digits="words").text.split()
        for i, w in enumerate(words):
            w = unicodedata.normalize("NFC", w)
            if w in FORMS:
                rows.append({"speaker": r.sp_id, "row": r.row, "word_index": i, "form": w,
                             "sentence": " ".join(words)})
    return pd.DataFrame(rows)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "derived" / "h3"
    out.mkdir(parents=True, exist_ok=True)
    refs = pd.read_parquet(ROOT / "data" / "derived" / "lahaja_refs.parquet")
    spk = pd.read_csv(ROOT / "results" / "speakers.csv", dtype=str)
    nonnative = sorted(spk[spk.l1_iso != "hin"].speaker_id)
    s = sites(refs, set(nonnative))
    picked = []
    for k, sp in enumerate(nonnative):
        g = s[s.speaker == sp]
        order = np.random.default_rng(SEED + k).permutation(len(g))
        g = g.iloc[order]
        ke = g[g.form == KE].head(MAX_KE)
        rest = g[g.form != KE].head(MAX_PER_SPEAKER - len(ke))
        take = g[g.index.isin(ke.index) | g.index.isin(rest.index)]  # shuffled order kept
        picked.append(take)
    main_s = pd.concat(picked)
    pilot = s.iloc[np.random.default_rng(SEED).choice(len(s), size=100, replace=False)]
    for name, df in (("main", main_s), ("pilot", pilot)):
        df = df.reset_index(drop=True)
        df.insert(0, "item", [f"{name[0]}{i:05d}" for i in range(len(df))])
        df[["item", "sentence", "word_index", "form"]].to_csv(out / f"h3_{name}_items.csv",
                                                              index=False)
        df[["item", "speaker", "row", "word_index", "form"]].to_csv(out / f"h3_{name}_key.csv",
                                                                     index=False)
    print(f"sites {len(s)} (non-native); main sample {len(main_s)} "
          f"(के {int((main_s.form == KE).sum())}); pilot 100; written to {out}")


if __name__ == "__main__":
    main()
