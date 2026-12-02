"""O6 release bundle: the L1 transfer atlas, per-token error tags, the O5 decode-time system, and the
code pointer. Built locally into outputs/tta/release/ (git-ignored). Publishing it is a separate,
manual decision.

  python -m salproj.tta.release --o5-tag o5v1
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from salproj import data

OUT = Path("outputs/tta/release")

README = """# Whose Hindi does ASR hear? Release bundle

Abhyudit Singh and Archit Choudhary, IIIT Hyderabad.

## Contents

- `atlas/atlas_pooled.csv`: per contrast, the pre-registered transfer interaction (beta3 of the GLMM,
  odds ratio and 95% CI) for the LAHAJA M3 CTC decode, with the model status. Rows whose status is not
  `ok` did not converge and carry no estimate.
- `atlas/atlas_per_l1.csv`: per contrast and L1, the L1 term of the per-L1 model (log-odds `b`, `se`,
  odds ratio and 95% Wald CI) and whether the L1 inventory lacks the contrast (`L` = 1).
- `error_tags/tokens.csv.gz`: every reference token of LAHAJA with the M3 CTC hypothesis word(s), the
  alignment operation (C correct, S substitution, D deletion, SPLIT, MERGE) and the prediction-free
  linguistic tag of each error (phonological, lexical, morphosyntactic, segmentation, homophone,
  named_entity, deletion).
- `o5_system/`: the decode-time mitigation (no model parameter changed): `config.json` (generators,
  features, reranker weights chosen on half A, MBR temperature if used), `gazetteer.tsv.gz` (Wikidata
  Hindi labels, CC0), `entity_words.txt`, and `hyps.jsonl.gz` (baseline and O5 hypotheses for every
  LAHAJA utterance), and the half-B results (`results_*.csv`: WER by group, native Hindi checks on
  IndicVoices and FLEURS, entity error rate).
- `code.txt`: the git commit of the code that produced every file.

## Sources and licences

- LAHAJA (Javed et al., Interspeech 2024), CC BY 4.0: the reference words and utterance ids in
  `error_tags/` and `o5_system/hyps.jsonl.gz` come from it.
- Models: the four LAHAJA paper Conformers (AI4Bharat), Sarvam-1 (sarvamai), wav2vec2 XLSR espeak.
- PHOIBLE 2.0 (CC BY-SA 3.0) for the inventories behind the contrasts.
- Wikidata (CC0) for the gazetteer.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--o5-tag", default="o5v1")
    ap.add_argument("--run-dir", default="outputs/tta/analysis_real")
    a = ap.parse_args()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "atlas").mkdir(parents=True)
    (OUT / "error_tags").mkdir()
    (OUT / "o5_system").mkdir()
    # atlas
    at = pd.read_csv("results/analysis/h1_atlas.csv")
    keep = ["contrast", "variant", "pass", "status", "n_rows", "beta", "se", "or", "or_lo", "or_hi",
            "p_one", "confirmatory"]
    at[[c for c in keep if c in at]].to_csv(OUT / "atlas/atlas_pooled.csv", index=False)
    pl = pd.read_csv("results/analysis/h1_atlas_per_l1.csv")
    pl["or"] = np.exp(pl.b)
    pl["or_lo"], pl["or_hi"] = np.exp(pl.b - 1.96 * pl.se), np.exp(pl.b + 1.96 * pl.se)
    pl.round(4).to_csv(OUT / "atlas/atlas_per_l1.csv", index=False)
    # per-token error tags
    from salproj.analysis.extract import load_pass

    tok = load_pass(Path(a.run_dir), "primary")["tokens"]
    dec = pd.read_json("results/decodes/lahaja-m3-ctc.jsonl.gz", lines=True, dtype={"speaker_id": str})
    spk = pd.read_csv("results/speakers.csv", dtype={"speaker_id": str})[["speaker_id", "l1_iso"]]
    t = tok.merge(dec[["utt_id", "speaker_id"]], on="utt_id").merge(spk, on="speaker_id")
    t = t[["utt_id", "speaker_id", "l1_iso", "i", "word", "hyp", "op", "tag_free"]].rename(
        columns={"i": "token_index", "word": "ref_word", "hyp": "hyp_words", "tag_free": "tag"})
    t.to_csv(OUT / "error_tags/tokens.csv.gz", index=False)
    # O5 system
    w = pd.read_csv(f"results/tta/o5_{a.o5_tag}_test_weights.csv")
    cfg = {"baseline": "LAHAJA M3, RNN-T head, greedy",
           "generators": ["M3 CTC + Wikipedia 4-gram (beam 32, alpha 0.5, beta 1.0, OOV -15), top 16",
                          "M2 (Hindi block) CTC + the same LM, top 16",
                          "M3 CTC + LM + entity word bonus 2.0, top 16",
                          "greedy CTC of M1-M4, greedy RNN-T of M1, M3, M4"],
           "weights_tuned_on_A": w[w.tuned_on == "A"].drop(columns=["tuned_on"]).to_dict("records")}
    (OUT / "o5_system/config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
    for src, dst in (("results/tta/gazetteer.tsv.gz", "gazetteer.tsv.gz"),
                     ("results/tta/o5_entity_words.txt", "entity_words.txt"),
                     (f"results/tta/o5_{a.o5_tag}_test_hyps.jsonl.gz", "hyps.jsonl.gz"),
                     (f"results/tta/o5_{a.o5_tag}_test_wer.csv", "results_wer.csv"),
                     (f"results/tta/o5_{a.o5_tag}_test_indicvoices.csv", "results_native_indicvoices.csv"),
                     (f"results/tta/o5_{a.o5_tag}_test_fleurs.csv", "results_native_fleurs.csv"),
                     (f"results/tta/o5_{a.o5_tag}_test_entity_o5_entity_words_v2.csv", "results_entity.csv")):
        if Path(src).exists():
            shutil.copy(src, OUT / "o5_system" / dst)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    (OUT / "code.txt").write_text(f"branch tta-m3, commit {sha}\n", encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    data.write_meta(OUT / "README.md", step="release", o5_tag=a.o5_tag, n_tokens=len(t))
    with gzip.open(OUT / "error_tags/tokens.csv.gz", "rt", encoding="utf-8") as f:
        n = sum(1 for _ in f) - 1
    print(f"release bundle in {OUT}: {n} tokens, atlas {len(at)} + {len(pl)} rows")


if __name__ == "__main__":
    main()
