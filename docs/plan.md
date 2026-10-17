# Research plan

Source: `proposal/main.pdf` (submitted 9 Oct 2026). This file is the working version.

## Question

LAHAJA (Javed et al., Interspeech 2024) shows Hindi ASR WER differs by speaker L1 (Assamese 20.5% vs Urdu/Sindhi 10.5% for the best model) and attributes this, untested, to L1 influence. We test L1 phonological transfer as a cause of ASR error, at phone level, with predictions fixed before analysis, and use the result to reduce worst-group error.

## Hypotheses (pre-registered in `prereg/`)

- H1: for a Hindi contrast C, tokens of words containing C are more often misrecognised when the speaker's L1 lacks C (interaction beta3 > 0 in the GLMM), for at least half of tested contrasts after Holm correction.
- H2: L1–Hindi phonological distance (from PHOIBLE) predicts speaker WER better than language family or region (AIC, leave-one-L1-out).
- H3: speakers whose L1 lacks grammatical gender (bn, as, or) produce more non-standard agreement, and ASR repairs part of it towards standard Hindi.

## Workstreams

| ID | Workstream | Output |
|----|-----------|--------|
| W1 | Data and decoding on Ada: LAHAJA, metadata, 3 ASR systems (Whisper large-v3, IndicConformer-600M, MMS-1B-all) | `results/decodes/<model>.jsonl`, `results/wer_by_l1.csv` |
| W2 | Phonology: inventories of Hindi and 19 L1s, contrast definitions, predictions | `prereg/predictions.csv`, `prereg/preregistration.md`, tag `prereg-v1` |
| W3 | Pipeline: text normalisation, Hindi G2P with schwa deletion, phone alignment, five-level error tagger | `src/salproj/{normalize,g2p,align,tagger}.py` + tests |
| W4 | Analysis (after `prereg-v1`): GLMM per contrast, distance vs family, prosody, H3 | `results/analysis/*`, figures |
| W5 | Listening/acoustic check: 300 stratified error tokens, two independent labels, phone recogniser as third | `results/listening/*` |
| W6 | Mitigation chosen at the gate; speaker-disjoint 50/50 split within each L1 | `results/mitigation/*` |
| W7 | Paper | `paper/` |

## Quality bar

- Every claim in the paper traces to a committed script and result file.
- Report effect sizes with 95% CIs, not only p-values. Speaker-level clustering is always modelled.
- Separate orthographic noise from real errors before any accent claim.
- Validate the G2P on a hand-checked sample and report its accuracy.
- Adversarial review before freezing predictions, before the gate, and before the paper.
