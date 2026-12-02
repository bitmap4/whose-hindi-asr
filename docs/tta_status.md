# Proposal items: status (lane tta, branch `tta-m3`, 2026-12-03)

Every number below comes from a committed result file. Systems: LAHAJA M3 (paper baseline) unless
stated. No model parameter was changed anywhere (lead's constraint of 2026-12-03).

| Proposal item | Status | Result | Files |
|---|---|---|---|
| O1 predictions dated before analysis | done earlier | `prereg-v1` (19 Oct), `prereg-v2` (primary system M3) | `prereg/` |
| O2 / H1 transfer test | done earlier | 0 of 3 confirmatory contrasts supported | `results/analysis/decisions.json` |
| Plan step 2: phone confusion matrix per L1 | done | top confusion for most L1s, natives included, is f to pʰ (फ़ written फ) | `results/tta/confusions_by_l1*.csv` |
| O3 five levels, share of each L1 gap | done | segmental phonology 49-82% of the gap, lexicon 27-59%, prosody (splits, merges) about 0, morphosyntax at most 9%, orthography at most 11%; orthographic normalisation lowers WER by about 0.5 points for every L1 | `results/tta/o3_*.csv` |
| O4 speaker or model (automatic phone check) | done | inconclusive: both recognisers give the merged or substituted form as often for fillers and native items as for lacking-L1 error items; Praat measures show no lack/have difference | `results/tta/o4_*.csv`, `results/tta/o4/`, `docs/acoustic_check.md` section 10 |
| H2 distance against family and region | done earlier | not supported as registered | `results/analysis/h2_summary.csv` |
| H3 gender agreement (exploratory) | done earlier | counterpart rate about 2x for L1s without grammatical gender | `results/analysis/h3/` |
| Plan step 8: prosody | done | no rhythm metric relates to split and merge errors (Spearman abs rho at most 0.14, all CIs include 0); Dravidian-L1 speakers speak 0.39 vowels/s slower; natives have the most splits and merges | `results/tta/prosody_*.csv` |
| O5 mitigation | done, target met | see below | `docs/tta_o5.md`, `results/tta/o5_o5v1_*` |
| O5 with the study's L1 results (deviations 8, 9) | done, no gain | L1 confusion channel: weight 0 on A, no change; distance-adaptive weights (H2 distance): non-native +0.07 points on B (CI -0.01 to 0.16). L1-specific phone errors are about 1.3% of non-native phone errors | `results/tta/o5_o5v1_*_l1aware.csv`, `src/salproj/tta/l1chan.py` |
| Entity error rate | done | 9.48% to 5.35% on half B | `results/tta/o5_o5v1_test_entity.csv` |
| Native Hindi check | done | IndicVoices Hindi valid (5,530 utterances, 514 speakers): 17.63 to 15.60 (-11.5%, CI of the difference -2.35 to -1.74 points); FLEURS Hindi test: 11.51 to 10.61 | `results/tta/o5_o5v1_test_indicvoices.csv`, `results/tta/o5_o5v1_test_fleurs.csv` |
| Transfer-rule augmentation | not run | needs training; the gate did not select it | |
| O6 release | bundle built locally; repository https://github.com/bitmap4/whose-hindi-asr created empty, MIT licence, not pushed | atlas, 100,127 tagged tokens, O5 system with half-B and native results | `src/salproj/tta/release.py`, `outputs/tta/release/` |
| O5 with person names (`o5v2`, deviation 7) | done | same WER as `o5v1` (half B 11.29, IndicVoices 15.60); entity error rate 7.30% vs 7.62% | `results/tta/o5_o5v2_*` |
| Report | first full draft | 9 pages, every number mapped to its file | `paper/main.tex`, `paper/main.pdf`, `paper/facts.md` |

## O5 (protocol `docs/tta_o5.md`, half B tested once)

System `full`: n-best lists from M3 CTC + Wikipedia 4-gram, M2 CTC + 4-gram and an entity-biased
search, reranked with the CTC scores of the paper's four models, the M3 RNN-T score, the 4-gram LM,
Sarvam-1 and an entity-word count. Weights from half A. Baseline: M3 RNN-T greedy (paper: 14.3%).

| Group (half B) | Baseline | `full` | Relative | 95% CI of the difference (points) |
|---|---|---|---|---|
| Assamese, worst L1 (3 speakers) | 23.40 | 15.58 | -33.4% | [-10.59, -3.18] |
| Worst-5 L1s (16 speakers) | 16.23 | 13.29 | -18.1% | [-4.45, -1.89] |
| All (70 speakers) | 13.97 | 11.28 | -19.3% | [-3.26, -2.26] |
| Native LAHAJA (5 speakers) | 11.92 | 10.76 | -9.8% | [-2.26, 0.10] |
| FLEURS Hindi test (native) | 11.51 | 10.61 | -7.8% | [-1.53, -0.33] (utterances) |
| IndicVoices Hindi valid (native, 514 speakers) | 17.63 | 15.60 | -11.5% | [-2.35, -1.74] |

Cross-fitted over all 132 speakers: all 14.35 to 11.57 (-19.4%), Assamese 21.00 to 15.13 (-28.0%,
sign-flip p = 0.031 over 6 speakers), best-to-worst L1 gap 11.38 to 8.44 points.

Ablations (cross-fitted, all speakers / Assamese): LM only -9.7% / -10.8%; LM + RNN-T + M2 (L1
exposure) -18.7% / -26.6%; LM + RNN-T + M1, M4 (extra Hindi) -15.1% / -20.9%.
