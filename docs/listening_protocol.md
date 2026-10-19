# Listening study (O4): protocol

Status: draft by W4, 2026-10-19. **Not approved. Nobody samples, exports clips or listens before the lead approves this file.** The approval is a commit by the lead that changes the status line, made before `listen-sample` runs on the registered decodes. The sampling code (`src/salproj/analysis/listening.py`) is committed before that.

## 1. Question

For ASR errors on the target phones of the confirmatory contrasts (CORONAL_NE, BREATHY, VLEN), did the speaker say the standard Hindi phone, the substitute that the L1 inventory predicts, something else, or can a listener not tell? This separates speaker transfer (the speaker said the substitute) from recogniser error (the speaker said the standard phone).

## 2. Items

- Population: P1 target rows (role T, y = 1) of the primary system `indicconformer-600m-ctc`, default outcome view, non-native speakers whose L1 has status lack or have for the contrast (prereg §5.2). Only phones the ASR changed in every co-optimal alignment.
- 300 error items: 100 per confirmatory contrast; per contrast 50 from lacking L1s, 50 from having L1s; within a group, round robin over the L1s in a seeded random order, one random row at a time. At most 3 items per speaker (all contrasts together), at most 1 item per token. If a stratum has too few rows, its shortfall is reported (`listening_strata.csv`, column `shortfall`) and not refilled from other strata.
- 30 filler items (10 per contrast): target rows with y = 0 (the ASR kept the phone) in the same erroneous tokens. Listeners do not know which items are fillers. Fillers estimate how often listeners hear a substitute where the ASR heard the standard phone.
- Seed 2026 (`numpy.random.default_rng`). Item ids `L0000…` in a random order.

## 3. Material per item

- Clip 1: the target word with one word of context on each side (start of the previous word − 50 ms to end of the next word + 50 ms). Clip 2: the full utterance.
- Word timings: CTC forced alignment of the `verbatim` transcript (tags removed, `normalize_orthographic(nukta="keep", digits="words")`) with `facebook/mms-1b-all` @ `3d33597e`, Hindi adapter (`scripts/analysis/listening_align.py`, `slurm/analysis_listen_align.sbatch`). The `text` token of the item is mapped to its `verbatim` word with `salproj.align.align`. If the token has no `verbatim` word (op D), the item has clip 2 only.
- Item file (`listening_items.csv`): item id, the target word (Devanagari), its G2P phones with the target phone in brackets, the closed answer set, clip file names. It has no L1, speaker, L group, filler flag, ASR output or hypothesis phone.
- Clip files are named by item id only. The key (`listening_key.csv`: utterance, speaker, L1, L, contrast, ASR hypothesis word and phone, filler flag) stays with the lead.

## 4. Answer set (closed)

Per item, one of:

1. the standard Hindi phone (the reference phone);
2. each predicted L1 substitute of that target phone: the union, over all L1s that lack the contrast, of `predicted_hyp_phones` in `prereg/substitutions.csv` (so the options do not depend on the speaker's L1);
3. `other`;
4. `cannot tell`.

Options are shown as IPA with a typical Devanagari letter (`ʈ (ट)`).

## 5. Listeners and procedure

- Two listeners, Hindi-proficient, trained on the IPA symbols of the answer sets with 10 practice items from Hindi-L1 speakers (not in the sample). They work alone, on headphones, in a quiet room.
- Each listener gets the items in their own random order (`sheets/listening_labels_<A|B>.csv`). They may replay both clips without limit. They see no ASR output and no speaker information.
- After both finish: κ (§6). Disagreements are not resolved for the κ; for the analysis a third listening by both together decides, and the record of the discussion is kept.

## 6. Agreement and outcomes

- Cohen's κ on the option chosen; κ on the category (standard / predicted substitute for this speaker's L1 / other / cannot tell; for a having L1, "predicted" = the union of the lacking L1s' sets, the D1 rule of prereg §5.6); κ on the error items only (`python -m salproj.analysis listen-kappa`).
- Reported per contrast and L group: share of each category with a 95 % CI (Wilson), on error items and on fillers. No confirmatory test: the listening study is descriptive (prereg §12 has no listening hypothesis).
- A phone recogniser as a third rater (plan W5) is not built here.

## 7. Commands

```bash
# after lead approval, on Ada, after the real analysis run has its primary pass:
python -m salproj.analysis listen-sample --run-dir outputs/analysis/real --out outputs/listening \
  --protocol-approved
sbatch --export=ALL,UTTS=outputs/listening/listening_utts.csv,OUT=outputs/listening/timings.csv \
  slurm/analysis_listen_align.sbatch
python -m salproj.analysis listen-clips --key outputs/listening/listening_key.csv \
  --timings outputs/listening/timings.csv --parquet-dir data/lahaja/data --out outputs/listening/clips
# after listening:
python -m salproj.analysis listen-kappa --key outputs/listening/listening_key.csv \
  --items outputs/listening/listening_items.csv --a <A.csv> --b <B.csv> --out results/listening/kappa.json
```

`listen-sample` verifies the decode lock first and refuses the registered decodes without `--protocol-approved`.

## 8. Open points for the lead

- Approve or change: 300 + 30 fillers; equal contrast shares; 50/50 lack/have; cap 3 per speaker; the union answer set.
- The aligner has not been run on LAHAJA audio yet (the MMS weights are not on Ada yet). Its word edges next to unscripted fillers are approximate; clip 1 has 50 ms padding; listeners can always use clip 2.
- Audio clips are LAHAJA data: they stay in `outputs/` (git-ignored) and are not shared outside the project.
