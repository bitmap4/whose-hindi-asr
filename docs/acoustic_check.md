# Automatic phone check (W5): protocol

Status: draft by W4, 2026-10-19 (as a listening study); changed on 2026-10-20 to a fully automatic check (`prereg/amendment-01.md`). **Run authorised by the lead on 2026-12-03** (instruction to complete every open proposal item). Lane tta runs it on branch `tta-m3`; the sample is drawn after this commit. Changes to the steps below are listed in §10. The sampling code (`src/salproj/analysis/phonecheck.py`) was committed before that.

No person listens to, labels or annotates any item. Every step is a script.

## 1. Question

For ASR errors on the target phones of the confirmatory contrasts (CORONAL_NE, BREATHY, VLEN), do a pretrained phone recogniser and automatic acoustic measures show the standard Hindi phone, the substitute that the L1 inventory predicts, or something else? This gives evidence on speaker transfer (the speaker said the substitute) against recogniser error (the speaker said the standard phone).

This is a validation and robustness analysis. It is not confirmatory and does not change H1, H2, H3 or the gate.

## 2. Items

- Population: P1 target rows (role T, y = 1) of the primary system `lahaja-m3-ctc`, default outcome view, non-native speakers whose L1 has status lack or have for the contrast (prereg §5.2). Only phones the ASR changed in every co-optimal alignment.
- 300 error items: 100 per confirmatory contrast; per contrast 50 from lacking L1s, 50 from having L1s; within a group, round robin over the L1s in a seeded random order, one random row at a time. At most 3 items per speaker (all contrasts together), at most 1 item per token. If a stratum has too few rows, its shortfall is reported (`check_strata.csv`, column `shortfall`) and not refilled from other strata.
- 30 filler items (10 per contrast): target rows with y = 0 (the ASR kept the phone) in the same erroneous tokens. Fillers estimate how often the recogniser and the measures show a substitute where the ASR heard the standard phone.
- Native baseline: the same measures on the target phones of the same words from the 10 Hindi-L1 speakers (all their tokens of those words, no sampling).
- Seed 2026 (`numpy.random.default_rng`). Item ids `L0000…` in a random order.

## 3. Segments and timings

- Segment 1: the target word with one word of context on each side (start of the previous word − 50 ms to end of the next word + 50 ms). Segment 2: the full utterance.
- Word timings: CTC forced alignment of the `verbatim` transcript (tags removed, `normalize_orthographic(nukta="keep", digits="words")`) with `facebook/mms-1b-all` @ `3d33597e`, Hindi adapter (`scripts/analysis/word_align.py`, `slurm/analysis_word_align.sbatch`). The `text` token of the item is mapped to its `verbatim` word with `salproj.align.align`. If the token has no `verbatim` word (op D), the item has segment 2 only.
- Phone timings inside the word: forced alignment of the word's G2P phones to the CTC emissions of the phone recogniser (§4) on segment 1.

## 4. Phone recogniser

- Primary: `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (multilingual wav2vec2 phoneme CTC; Xu et al. 2022), greedy decoding of segment 1. The revision hash goes into the output provenance.
- Sensitivity: Allosaurus (universal phone recogniser) on the same segments.
- The recognised phone at the target is the recogniser phone whose frames overlap the target interval most. A fixed table maps recogniser symbols to the phone set of `salproj.hindi_phones`. It is committed before the recogniser runs on any item and is not changed after.
- `phonecheck.categorise` maps the phone to: standard (the reference phone) / predicted substitute for this speaker's L1 (for a having L1, the union of the lacking L1s' `predicted_hyp_phones` in `prereg/substitutions.csv`, the D1 rule of prereg §5.6) / other / deleted (no phone at the target).

## 5. Acoustic measures

Measured by script (Praat algorithms through Parselmouth) on the target interval of §3. Nobody inspects or corrects a measurement by hand.

| Contrast | Measure | Direction for the predicted substitute |
|---|---|---|
| BREATHY (bʱ d̪ʱ ɖʱ dʒʱ ɡʱ → plain voiced) | duration of the release-to-modal-voicing interval; H1–H2 (dB) over the first 30 ms of the following vowel | shorter interval, lower H1–H2 |
| CORONAL_NE, stops (t̪ d̪ ʈ ɖ and aspirated → alveolar) | F3 at the offset of the preceding vowel minus F3 at its midpoint; VOT for the voiceless stops | retroflex target: less F3 lowering; dental target: more F3 lowering than the native baseline |
| CORONAL_NE, affricates (tʃ dʒ → s z) | closure present before the frication (silence or voice-bar interval ≥ 20 ms) | no closure |
| VLEN (ɪ iː ʊ uː, nasal variants) | vowel duration divided by the speaker's mean vowel duration; F1 and F2 at the midpoint | smaller long/short duration ratio and F1/F2 difference |

Burst detection, formant tracking and alignment edges all have errors. Items where a measure fails (no burst, no F3 track) are counted and reported, not imputed.

## 6. Outcomes

- Per contrast and L group: share of each recogniser category with a 95 % CI (Wilson), on error items, fillers and the native baseline; the same for Allosaurus.
- Per contrast and L group: median and IQR of each acoustic measure on error items, fillers and the native baseline.
- Agreement between the two recognisers (share of items with the same category) and between the recogniser category and the direction of the acoustic measure. These are descriptive. There is no κ, because there are no human raters.
- No confirmatory test (prereg §12; `prereg/amendment-01.md`).

## 7. Commands

```bash
# after lead approval, on Ada, after the real analysis run has its primary pass:
python -m salproj.analysis check-sample --run-dir outputs/analysis/real --out outputs/phonecheck \
  --protocol-approved
sbatch --export=ALL,UTTS=outputs/phonecheck/check_utts.csv,OUT=outputs/phonecheck/timings.csv \
  slurm/analysis_word_align.sbatch
python -m salproj.analysis check-segments --key outputs/phonecheck/check_key.csv \
  --timings outputs/phonecheck/timings.csv --parquet-dir data/lahaja/data --out outputs/phonecheck/segments
```

`check-sample` verifies the decode lock first and refuses the registered decodes without `--protocol-approved`.

## 8. Limits

- The recogniser was trained on read speech with espeak phonemisations. It has no ground truth for accented Hindi and can share biases with the ASR systems.
- The acoustic measures are automatic and noisy. One item can show a substitute because of a measurement error, so only group shares are reported.

## 9. Open points for the lead

- Approve or change: 300 + 30 fillers; equal contrast shares; 50/50 lack/have; cap 3 per speaker; the two recognisers; the measures in §5.
- Not built yet: the recogniser step, the symbol mapping table and the acoustic measures (§4, §5). The aligner has not been run on LAHAJA audio yet.
- Audio segments are LAHAJA data: they stay in `outputs/` (git-ignored) and are not shared outside the project.

## 10. Changes made when the check was run (lane tta, 2026-12-03)

Written before the recogniser runs on any item.

- Run dir: a read-only copy of the registered analysis run (`~/sal-project/outputs/analysis/real`, the run
  behind `results/analysis/decisions.json`), sampled locally where the git tags exist.
- Symbol table: `results/tta/o4_symbol_map.csv`, committed before the recogniser runs. Recogniser
  symbols with no Hindi counterpart are kept as raw symbols (category other). Two of them are reported
  separately because the prereg describes them as the merged realisation: alveolar `t d` for
  CORONAL_NE stop targets and plain `i u` for VLEN targets.
- Acoustic measures: H1-H2 at the onset of the following vowel (BREATHY); F3 at the offset of the
  preceding vowel minus F3 at its midpoint (CORONAL_NE stops); a closure before the frication
  (CORONAL_NE affricates); vowel duration over the speaker's mean vowel duration and F1/F2 at the
  midpoint (VLEN). The release-to-voicing interval (BREATHY) and VOT are not measured: both need burst
  detection, which has no ground truth here.
- Allosaurus runs from a package installed into node-local scratch for the job.
