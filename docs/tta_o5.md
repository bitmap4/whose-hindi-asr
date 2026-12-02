# O5 mitigation without fine-tuning: protocol

Status: written 2026-12-03 before any O5 system is scored on half B. Changes after the first half-B score
go to the deviations list at the end, with date and reason.

## Objective (proposal O5)

Reduce worst-L1-group WER by at least 15% relative, with no increase in average WER on LAHAJA or on
native Hindi speech. Constraint added by the lead on 2026-12-03: no fine-tuning. No model parameter is
updated. Every component works at decoding time.

## Baseline

- LAHAJA paper M3 (`data/lahaja_models/m3.nemo`, sha256 `f9b9d4f0...`), greedy decoding, RNN-T head (the
  default decoder of the hybrid model). Our decode gives 14.35% overall; the paper reports 14.3%.
  Locked file: `results/decodes/lahaja-m3-rnnt.jsonl.gz`. The CTC head (14.69%) is reported as a
  second baseline.
- Reference `text`, `salproj.data.normalize_min`, corpus WER, as everywhere in the project.

## Split

`results/tta/o5_split.csv` (`python -m salproj.tta.o5_split`, seed 2026): within each L1, half of the
speakers (rounded down) go to A and the rest to B: 62 speakers in A, 70 in B, 3 Assamese speakers in each.
A chooses the system and its weights. B tests it once.

## Groups

- Worst L1: Assamese (`asm`), the worst L1 in the paper and in both baselines.
- Worst-5 L1s: `asm`, `kas`, `brx`, `npi`, `dgo` (fixed earlier from the CTC greedy decode).
- Also: all speakers, non-native, native LAHAJA (10 Hindi-L1 speakers), best-to-worst gap (highest minus
  lowest L1 WER on B, non-native L1s), FLEURS Hindi test (native read speech, public). The proposal named
  IndicVoices Hindi for the native check; IndicVoices needs a Hugging Face login, which is not available
  on Ada, so FLEURS Hindi test replaces it until a login exists.
- Entity error rate: share of reference tokens that are numbers, dates or names (gazetteer built from
  Wikidata labels, `docs/tta_entities.md`) and are not matched in the hypothesis alignment.

## Components (proposal mapping)

| Proposal mitigation | Decode-time version | Status |
|---|---|---|
| L1 exposure (20 h of L1 speech in fine-tuning) | Add the paper's multilingual model M2 (trained on IndicVoices in 22 languages, including the speakers' L1s) as a scorer next to M3. No training. | run |
| Control: 20 h of extra Hindi | Add the paper's Hindi models M1 (IndicVoices Hindi, 65 h) and M4 (the same 65 h plus 65 h of synthetic English-Hindi code-mixed speech) instead | run |
| Entity biasing | Word bonus for gazetteer words in the beam search and an entity-count feature in reranking | run |
| Transfer-rule augmentation with TTS | Needs training. The gate did not select it (0 of 3 contrasts). | not run |

Language model: the existing Hindi Wikipedia 4-gram (KenLM, `outputs/lm/hiwiki`) and Sarvam-1 (2B,
`sarvamai/sarvam-1`, public). Both are checked for overlap with LAHAJA references before use (share of
utterances with an 8-word sequence that occurs in the LM text, for the n-gram LM).

## System

1. Generators, per utterance. CTC prefix beam search (`salproj.merger.Decoder` without mergers, beam 32,
   alpha 0.5, beta 1.0, OOV -15), top 16 final hypotheses each: (a) M3 CTC + LM; (b) M2 CTC (Hindi output
   block) + LM; (c) as (a) with the entity bonus.
   Plus the greedy outputs of the CTC heads of M1-M4 and of the M3 RNN-T head. The union is the n-best list.
2. Features for each hypothesis: CTC log-likelihood under M1, M2, M3, M4; RNN-T log-likelihood under M1,
   M3, M4; 4-gram LM log-probability; number of words; number of LM-unknown words; number of gazetteer
   words; Sarvam-1 log-probability.
3. Reranker: score = sum of weight x feature. Weights are chosen on A by coordinate search over fixed
   grids (3 passes, start from the M3 + LM setting), minimising total word errors of all A speakers.
   One global weight vector for all L1s.

## Test and decision

- Score the chosen system once on B. Report each group with a speaker bootstrap 95% CI of the difference
  to the baseline (2000 draws, seed 0) and a paired sign-flip test over speakers.
- O5 is met iff worst-L1 (Assamese) WER on B falls by at least 15% relative against the RNN-T greedy
  baseline, and the point estimates of all-speaker WER on B, native LAHAJA WER on B and FLEURS Hindi
  test WER do not rise.
- Ablations on B (reported, not used for choices): without M2; without M1/M4; with M2 instead of M1/M4;
  without the entity features; without Sarvam-1; LM only.
- Secondary: cross-fitting (weights from B tested on A, pooled with the main test) for an all-speaker
  estimate.

## Deviations

1. 2026-12-03, before any half-B score of an O5 system. Generator (b) was the frame-level mean of the
   CTC posteriors of M1-M4. In the 24-utterance smoke run (`outputs/tta/o5/smoke`, shard 0 of 256) its
   top hypothesis had 33.1% WER against 10.2% for (a): the four models emit their CTC spikes at different
   frames, so the averaged posterior is dominated by blanks and doubled tokens. (b) is now M2 + LM. The
   models are still combined at the sequence level by the reranker (step 2). No weight was tuned on
   these utterances.
2. 2026-12-03, before any O5 score. The Wikidata API throttled the gazetteer download, so the beam
   stage's entity bonus uses the categories cached at launch (`results/tta/gazetteer_beam.tsv.gz`: states,
   districts, tehsils, cities). The reranker's gazetteer-word feature and the entity error rate use the
   full gazetteer (`results/tta/o5_entity_words.txt`) once it is complete.
3. 2026-12-03, before any O5 score. Added (a) a dev mode: every design choice is made on half A alone,
   split again within each L1 (seed 2027) into A1 (tuning) and A2 (checking); half B is not read until
   the one test; and (b) a minimum Bayes risk variant of the primary system (`full_mbr`): the n-best
   hypothesis with the lowest expected word errors under p(h) proportional to exp(score / T), with the
   reranker's weights and T from {0.25, 0.5, 1, 2, 4} chosen on the training half. Which of `full` and
   `full_mbr` is the primary system is decided in dev mode and written here before the test.
4. 2026-12-03, before the dev choice of the primary system and before any half-B score. The Wikidata
   API kept throttling the person category (people with Indian citizenship), so the final gazetteer
   (`results/tta/gazetteer.tsv.gz`) has the other eight categories only: states, districts, tehsils,
   cities, rivers, banks, parties, government programmes. "Names" in the entity error rate are
   therefore place and organisation names.
5. 2026-12-03, dev result (A1 tunes, A2 checks; `results/tta/o5_o5v1_dev_*`), written before the half-B
   test. `full_mbr` changed A2 all-speaker WER by -0.03 points against `full` (11.54 against 11.57) and
   Assamese WER by +0.09. The rule fixed here: MBR is adopted only if it lowers A2 all-speaker WER by at
   least 0.1 points. It does not, so the primary system for the test is `full`. Everything else is
   unchanged.
6. 2026-12-04, after the half-B test of `o5v1`. Access to IndicVoices was granted, so the native Hindi
   check the proposal named is added: IndicVoices Hindi valid split (5,530 utterances, `text` reference,
   empty references dropped), decoded by the same pipeline (`--dataset indicvoices`) and reranked with
   the weights already tuned on A (`results/tta/o5_o5v1_test_weights.csv`, read from file; nothing is
   tuned on it). CI: speaker bootstrap of the WER difference. FLEURS stays as a second native check.
   The FLEURS check now recounts gazetteer words with the same list as LAHAJA (before, it used the list
   of the beam stage); its WER did not change. Result (`results/tta/o5_o5v1_test_indicvoices.csv`):
   `full` 17.63 to 15.60 (-11.5%; speaker bootstrap CI of the difference -2.35 to -1.74 points; 514
   speakers, 88,337 words).
7. 2026-12-04, after the half-B test of `o5v1`, before any score of `o5v2`. The person category was
   obtained from the QLever SPARQL endpoint over the same Wikidata statements (11,057 people with a
   Hindi label; `results/tta/gazetteer_v2.tsv.gz`, nine categories; 10,631 entity words in
   `results/tta/o5_entity_words_v2.txt`). Two uses:
   (a) the entity error rate of the `o5v1` test hypotheses is recomputed with the nine-category name
       list (no decoding or reranking change; `results/tta/o5_o5v1_test_entity_o5_entity_words_v2.csv`);
   (b) `o5v2`: the same system with the nine-category gazetteer in both the beam stage's entity bonus
       (this also ends deviation 2) and the gazetteer-word feature. Same generators, features, grids,
       tuning and dev rule (A1 tunes, A2 checks), then one test on B. Because half B was already seen
       through `o5v1`, `o5v1` stays the primary O5 result and `o5v2` is reported next to it as the
       complete entity-biasing variant.
   Result (`results/tta/o5_o5v2_*`). Dev (A2): `full` 11.60 against 11.57 for `o5v1`. Test (B): all
   11.29 (`o5v1` 11.28), Assamese 15.53 (15.58), worst-5 13.28 (13.29), native 10.61 (10.76); FLEURS
   10.60 (10.61); IndicVoices 15.60 (15.60); cross-fitted all 11.56 (11.57). Entity error rate on B with the nine-category list:
   7.30% against 7.62% for `o5v1` and 11.80% for the baseline; names 19.16% against 20.90% and 26.85%.
   Person names change WER by at most 0.15 points in any group and lower the name error rate by 1.7
   points.
8. 2026-12-04, before any score of the systems below (dev or test). An L1-aware component that uses the
   study's own results, because `o5v1` treats every speaker the same. Basis: the per-L1 phone
   confusion matrices of plan step 2 (registered primary pass, M3 CTC errors) replicate across speakers:
   the correlation of per-L1 confusion lifts (L1 rate over pooled rate, 60 substitution types with at
   least 30 errors) between half-A and half-B speakers of the same L1 is 0.149, against 0.059 when L1
   labels are shuffled across speakers (p = 0.024, 500 shuffles). The replicated cells match known
   transfer: Bengali ə to oː, Assamese n and ɳ, Odia ʃ to s, Tamil and Kashmiri dʒ to z. This check and
   an n-best oracle (best candidate per utterance: 5.82% WER for non-native speakers on B, against
   11.30% chosen by `full`) used half-B baseline errors and candidate lists, not any system's choices.
   Component (`salproj.tta.l1chan`): a phonological channel P(M3 output phone | reference phone, L1)
   from the confusion counts of training speakers only (A in test mode, A1 in dev mode; a training
   speaker's own features use counts without that speaker), the L1 channel shrunk toward the pooled
   one (K = 100 phones). Features for each candidate: `chan_pool`, log P(M3 greedy CTC output |
   candidate) under the pooled channel, and `chan_l1`, the same under the speaker's L1 channel minus
   `chan_pool`. The speaker's L1 is taken from the LAHAJA metadata (a user who states their first
   language). Systems: `full_chan` (`full` + `chan_pool`, L1-blind) and `full_chan_l1` (+ `chan_l1`),
   tuned as before; control `full_chan_l1_wrongl1`: the A weights of `full_chan_l1` with each speaker
   scored under another L1's channel (random, seed 0).
   Test of the L1 information: `full_chan_l1` against `full_chan` on non-native B speakers (speaker
   bootstrap CI and sign-flip test of the WER difference); secondary: worst-5, Assamese, native, and
   `full_chan_l1` against the wrong-L1 control. The L1 channel counts as helping only if the
   non-native CI lies below 0 and the wrong-L1 control is worse than `full_chan_l1`. Dev mode runs
   first (A1 tunes, A2 checks); K and the grids are fixed here and not changed after the dev result.
   Dev result of deviation 8 (A1 tunes, A2 checks; written before its test): non-native A2 WER 11.68
   for `full_chan_l1`, 11.67 for `full_chan` and `full`, 11.71 for the wrong-L1 control. Ceiling check
   on the confusion counts: of the B non-native speakers' phone substitutions, 8.2% are in excess of
   the pooled rate in the cells A speakers of the same L1 show as typical (rate above 1.5 times pooled),
   and 6.8% in the cells of a random other L1, so about 1.3% of phone errors are L1-specific.
9. 2026-12-04, before any score of `full_dist`. A second L1-aware component, from H2 instead of the
   confusion cells: the L1's phonological distance from Hindi (H2's registered primary measure,
   `d_contrast_graded_candidates` in `results/analysis/h2_l1_table.csv`, computed from PHOIBLE
   inventories without ASR data), scaled to [0, 1] by its largest value, Hindi set to 0. The weights of
   the 4-gram LM, Sarvam-1 and M2 become w + w_d x d (features `lm_d`, `llm_d`, `m2_d` = feature x d),
   so the weighting can shift toward context and toward the multilingual model as the L1 gets further
   from Hindi. Native speakers (d = 0) are decoded exactly as by `full`. System `full_dist` = `full` +
   the three terms, tuned as before. Control `full_dist_wrongl1`: the A weights of `full_dist` with the
   distances permuted among non-native L1s (no L1 keeps its own; seed 0). Same test and rule as in
   deviation 8, with `full` as the L1-blind reference: helps only if the non-native CI of the
   difference to `full` lies below 0 and the control is worse than `full_dist`. Grids fixed here.
   Correction (2026-12-04, after the test): the replication check above counted, for each substitution
   type, the speakers with that error instead of the errors. The committed script
   (`python -m salproj.tta.l1specific`, `results/tta/l1_confusion_replication*.csv`) counts errors: 75
   types with at least 30 errors, correlation 0.175 against 0.088 with shuffled L1 labels (p = 0.004).
   The most replicated cells: Assamese ʈ to t̪ and ə to ɔ, Telugu ʊ to ə, Tamil k to kʰ, Odia ʃ to s. The
   ceiling is unchanged (`results/tta/l1_specific_ceiling.csv`: 8.19% against 6.84%, 1.35% L1-specific).
   Nothing in the design of deviations 8 and 9 depended on this check.
   Results of deviations 8 and 9 (`results/tta/o5_o5v1_{dev,test}_l1aware.csv`). Dev: `full_dist`
   against `full`, non-native A2 +0.19 points (CI 0.06 to 0.32). Its tuned base weights differ from
   those of `full`, so native speakers change too (d = 0 removes only the distance terms). Test (B):
   tuning on A gave `chan_pool` and `chan_l1` weight 0, so `full_chan` and `full_chan_l1` equal `full`;
   `full_dist` against `full`: non-native +0.07 (CI -0.01 to 0.16), Assamese -0.44 (3 speakers), native
   -0.19 (5 speakers). Neither component meets its rule: the speaker's L1 did not improve decoding.
