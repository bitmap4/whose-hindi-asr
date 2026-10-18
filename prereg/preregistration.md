# Pre-registration: L1 phonological transfer in Hindi ASR errors (LAHAJA)

- Status: revised draft after the adversarial review (`reviews/prereg_review.md`, `reviews/prereg_proposed_changes.md`, commit `24c0cd3`) and the lead's decisions. Frozen by the git tag `prereg-v1` (set by the lead). Changes after the tag go to §14 with date and reason.
- Written: 2026-10-17, revised 2026-10-18, by W2. Code and data: `src/salproj/phonology.py`, `scripts/phonology/`, `prereg/*`, `docs/phonology.md`.
- Blindness: predictions come only from phoneme inventories (PHOIBLE 2.0; Ghai 1980 for Dogri) and primary descriptions read by W2 (page numbers in `prereg/overrides.csv`, `prereg/schwa_coding.csv`). W2 did not open any decode, score or error statistic. Other inputs: `results/speakers.csv` (metadata) and the LAHAJA reference columns `text`, `normalized`, `verbatim` (pooled `text`/`verbatim` table; reference-only power simulation).
- Review finding IDs (F-…) are cited where a section resolves them; §13 lists all of them.

## 1. Data, systems, speakers

- LAHAJA, Hugging Face `ai4bharat/Lahaja` @ `d4ffd2ec` (`docs/data.md`): 6152 utterances, 132 speakers, 19 values of `native_language` (self-reported L1).
- Reference: `text` (primary), with the standardisation-pair exclusion of §9. `verbatim` (tags removed) for H3 and robustness R6.
- ASR systems (W1; greedy, no external LM): **`indicconformer-600m-ctc` @ `2a77d305` (primary for H1 and H2)**; replications `mms-1b-all` @ `3d33597e`, `whisper-large-v3` @ `06f233fe`, `indicconformer-600m-rnnt`. The primary system's training data are not documented; its tokenizer is the IndicVoices tokenizer, and LAHAJA's read sentences and extempore questions come from IndicVoices (Javed et al. 2024). Therefore every model includes scenario, R3 is extempore-only, and "robust" needs β3 > 0 also for `mms-1b-all` (F-M6).
- **Speakers for H1 and H2: the 122 non-native speakers (18 L1s).** The 10 Hindi-L1 speakers are a reported native baseline (§5.6), not part of any L_s group (F-M5). Urdu (3 speakers, living in Karnataka, Tamil Nadu and Telangana, the Dakhini area; standard Urdu inventories may not describe them) stays in and is flagged; robustness R13 drops Urdu.

## 2. Hypotheses

- **H1 (transfer, omnibus).** Inside misrecognised words, errors fall on Hindi target phones of the K confirmatory contrasts that the speaker's L1 lacks (as coded in §4) more often than expected from the phone, its position and the speaker's L1. Test: model O1 (§5.3). H1 is supported iff β_X > 0 with one-sided LRT p < 0.05 **and** L1-profile permutation p < 0.05.
- **H1 per contrast (atlas and decision gate).** For each confirmatory contrast c (§3), model P1 (§5.2; SCHWA_FINAL: §5.2.1). Contrast c is supported iff β3 > 0 with Holm-adjusted one-sided LRT p < 0.05 over the K confirmatory contrasts. **Gate: transfer-rule augmentation iff at least 2 (= ⌈K/2⌉) of the K contrasts are supported** (justification in §6.3).
- **H2 (distance).** Across the 18 non-native L1s, L1–Hindi phonological distance d predicts the L1's error rate better than language family or region (§7).
- **H3 (gender agreement).** Speakers whose L1 has no arbitrary grammatical gender on inanimate nouns produce more non-standard Hindi agreement (H3a); an ASR system with a stronger language model changes a larger share of non-standard forms to their standard counterpart (H3b) (§8).

## 3. Contrasts

Definitions: `prereg/contrasts.csv`, `docs/phonology.md` §4. Targets are `salproj.hindi_phones` symbols (the G2P alphabet). Comparison phones (T = 0 rows of P1): the other phones of the same class (consonants or vowels) in the same token, except the listed partners.

| ID | Hindi targets (T = 1) | Comparison phones (T = 0) | Predicted substitution (L_s = 1) | Status |
|---|---|---|---|---|
| CORONAL_NE | t̪ t̪ʰ d̪ d̪ʱ ʈ ʈʰ ɖ ɖʱ tʃ tʃʰ dʒ dʒʱ | other consonants except s z ʃ ʂ | dental and retroflex → one alveolar series; tʃ → s, dʒ → z | confirmatory (flagged "L1-confounded": 2 L1s, one state) |
| BREATHY | bʱ d̪ʱ ɖʱ dʒʱ ɡʱ | other consonants except b d̪ ɖ dʒ ɡ | Cʱ → C; Dogri, Punjabi: C + tone, initial devoicing | confirmatory |
| SIB_SH | ʃ (ष is ʃ in the G2P) | other consonants except s | ʃ → s; Tamil: ʃ → s or tʃ | exploratory (simulated power 0.495 < 0.5) |
| FLAP | ɽ ɽʱ | other consonants except ɖ ɖʱ r | ɽ → ɖ or r | exploratory (simulated power 0.285 < 0.5) |
| VLEN | ɪ iː ʊ uː ɪ̃ ĩː ʊ̃ ũː, not word-final | other vowels, not word-final | ɪ, iː → i; ʊ, uː → u | confirmatory |
| SCHWA_FINAL | word whose surface form ends in an obstruent after a deleted final schwa | vowel-final words | final vowel added, or the word is split | confirmatory (L_s from `schwa_coding.csv`) |
| Z, F | z; f | — | z → dʒ; f → pʰ, or pʰ → f | exploratory (loan contrasts, F-M3) |
| NASAL_LEX | lexical nasal vowels; no है/हैं, no inflectional -ें -ों -ीं -एँ | — | Ṽ → V or VN | exploratory (F-B3) |
| SIB_S | s | — | s → ʃ (Bengali) | exploratory (1 L1) |
| ASP, VOICING, V_B | as in `contrasts.csv` | — | — | exploratory (< 2 L1s lack) |
| DENT_RETRO, AFFRIC | the two parts of CORONAL_NE | — | — | atlas only |

Changes from the first draft (F-B1, F-B3): DENT_RETRO and AFFRIC are merged (same two L1s); SIB → SIB_SH (80.7 % of the old SIB target tokens had only /s/, which the lacking L1s have); SCHWA → SCHWA_FINAL (the old target counted medial deletion and standardised वह/यह); VLEN drops word-final vowels (the G2P lengthens them); Z, F, NASAL become exploratory. After the power screen (§6.3), SIB_SH and FLAP are exploratory too.

**Confirmatory rule (fixed now).** A candidate contrast is confirmatory iff, after ties are removed (§4): ≥ 2 non-native L1s lack it, ≥ 3 have it, ≥ 10 speakers lack it, and the simulated power of its P1 test at OR = 2 is ≥ 0.5 (§6.3). **K = 4 (CORONAL_NE, BREATHY, VLEN, SCHWA_FINAL; §6.3).** K does not change after the tag. A confirmatory contrast whose model cannot be fitted (§5.5) counts as not supported. CORONAL_NE is flagged "L1-confounded" (2 L1s, one state).

**Theory.** Contrastive analysis (Lado 1957) gives the candidate. Each L_s = 1 cell is a candidate single-category assimilation (PAM-L2, Best & Tyler 2007), inferred from the inventory. L_s is a proxy: it ignores L2 input and proficiency (SLM-r, Flege & Bohn 2021) and allophony except where §4 codes it. SLM (Flege 1987; 1995) predicts that experienced L2 users learn "new" sounds better than "similar" ones; this is one reason Z and F are exploratory (F-m1).

## 4. L_s

- Source: `prereg/predictions.csv`, column `status`, by the speaker's `native_language` (Konkani = `gom`).
- Graded L = mean lack over the L1's inventories; lack per inventory = mean of the predicate on core (non-marginal) segments and on all segments.
- **Status: lack iff graded L > 0.5; have iff graded L < 0.5; tie iff graded L = 0.5.** Tie cells are excluded from that contrast's primary models (neither group). R4 and R5 use both tie resolutions (F-M1).
- Fixes: (a) a voiceless fricative written `ç` (RA and SPA spelling of श) counts as the palatal sibilant (F-M2); (b) FLAP and F are coded by phone availability: ɽ (f, ɸ) as a phoneme **or** as a PHOIBLE allophone (F-B4).
- Overrides (`prereg/overrides.csv`): each row has a primary source read by W2, with page. Without a readable primary source the mechanical value is kept. Rows: Odia, Malayalam, Nepali, Telugu FLAP → have; Gujarati, Marathi VLEN → lack; Bengali SIB_S → lack; Tamil SIB_SH substitution text. R5 reports the purely mechanical coding.
- SCHWA_FINAL: `prereg/schwa_coding.csv`; every non-tie row cites a primary page; L1s without a primary page read are ties (excluded).

**Status matrix (candidate contrasts; L = lack, h = have, t = tie):**

| L1 | speakers | CORONAL_NE | BREATHY | SIB_SH | FLAP | VLEN | SCHWA_FINAL |
|---|---|---|---|---|---|---|---|
| Assamese | 6 | L | h | L | L | L | h |
| Bengali | 10 | h | h | h | h | L | h |
| Bodo | 6 | L | L | L | L | L | t |
| Dogri | 6 | h | L | h | h | h | h |
| Gujarati | 4 | h | h | h | t | L | t |
| Kannada | 8 | h | h | h | L | h | t |
| Kashmiri | 7 | h | L | h | L | h | t |
| Konkani | 7 | h | t | t | L | t | t |
| Maithili | 6 | h | h | t | t | L | t |
| Malayalam | 11 | h | t | h | h | h | L |
| Marathi | 6 | h | h | h | L | L | h |
| Nepali | 5 | h | h | L | h | L | h |
| Odia | 8 | h | h | L | h | L | L |
| Punjabi | 7 | h | L | h | h | h | h |
| Sindhi | 5 | h | h | h | h | h | L |
| Tamil | 5 | h | L | L | h | h | L |
| Telugu | 12 | h | h | h | h | h | L |
| Urdu | 3 | h | h | h | h | h | t |

| Contrast | L1s lack / have / tie | Speakers lack / have / tie | Min. attainable L1 permutation p |
|---|---|---|---|
| CORONAL_NE | 2 / 16 / 0 | 12 / 110 / 0 | 1/153 = 0.0065 |
| BREATHY | 5 / 11 / 2 | 31 / 73 / 18 | 1/4368 = 0.00023 |
| SIB_SH | 5 / 11 / 2 | 30 / 79 / 13 | 1/4368 = 0.00023 |
| FLAP | 6 / 10 / 2 | 40 / 72 / 10 | 1/8008 = 0.00012 |
| VLEN | 8 / 9 / 1 | 51 / 64 / 7 | 1/24310 = 0.00004 |
| SCHWA_FINAL | 5 / 6 / 7 | 41 / 40 / 41 | 1/462 = 0.0022 |

## 5. H1: variables, models, tests

### 5.1 Common definitions

- Text: reference `text` and hypothesis, both `normalize_orthographic(·, nukta="keep", digits="words")`, default rule set of `salproj.normalize` at the tag. Word alignment: `salproj.align.align(ref, hyp, max_span=4, cost="feature", nukta="keep")` at the tag (feature cost only orders equal-error word paths).
- Eligible token: a reference word that passes §9.
- **Token error e_t = `err_phone`** of `align`: 1 iff the phones of the aligned hypothesis differ from the reference phones (`nukta="keep"`, so z/dʒ and f/pʰ still differ); D is 1; SPLIT/MERGE that differ only in word boundaries are 0. Spelling-only variants are not recognition errors. Known cost: true homophones (जाति/जाती) count as correct. `err_string` is robustness R7.
- **Phone-level outcome (primary).** For each erroneous token, the reference phones (surface G2P) and the hypothesis phones are aligned with **unit cost** (`cost="unit"`). y_tj = 1 iff reference phone j is substituted or deleted in every co-optimal unit-cost alignment; y_tj = 0 iff it is matched to an identical phone in every co-optimal alignment; otherwise the row is dropped and counted (P-B4; W3 provides `coopt_phone_status(ref, hyp)`).
- pos_tj: initial, medial or final phone of the word (`phonology.positions`). mclass_j: stop, affricate, fricative, nasal, liquid, glide (`phonology.manner_classes`).
- T and C_w: `salproj.phonology.phone_roles(phones, c, word)` gives the T/C rows; `token_role(word, phones)` for SCHWA_FINAL; `c_w(...)` for word-level C_w.
- Covariates: nph = surface phones of the word; logf = log(1 + f_w) from the source fixed in `prereg/frequency_source.txt` (hiwiki-20261001, sha1 recorded); eng = the word has an English gloss in `normalized`; scen = Read/Extempore; rate = speaking rate (G2P vowels / audio duration, pauses included); age_group; gender; belt = the speaker's state is in UP, MP, BR, JH, RJ, HR, DL, CG, UK, HP or CH; snr = mean WADA-SNR of the utterance (W1 computes it from audio before the tag). Continuous covariates are z-scored over the analysed rows.

### 5.2 P1: per-contrast phone-level model (primary for the atlas and the gate)

Rows: one per reference phone j with role T or C for c, of an eligible token t with `err_phone = 1` and op ∈ {S, SPLIT, MERGE}, said by a non-native speaker whose L1 has status lack or have for c; no hypothesis word of t is malformed or in Latin script. The question: within an erroneous token, does the error fall on the target phone more often for L_s = 1 speakers than for L_s = 0 speakers?

```r
p1 <- glmer(y ~ T * L + pos * L + mclass + scen
              + (1 | word) + (1 | token) + (1 + T | speaker) + (1 + T | L1),
            data = d, family = binomial,
            control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
p0 <- update(p1, . ~ . - T:L)
```

VLEN: no `mclass`. β3 = coefficient of `T:L`. Test: LRT of p1 vs p0; one-sided p = p_LRT / 2 if β3 > 0, else 1 − p_LRT / 2. Holm over the K confirmatory contrasts, family-wise α = 0.05. Report exp(β3) with a 95 % profile CI and the model-implied probabilities of the four T × L cells. Within a token, word length, frequency, loan status, context and the speaker's overall error rate are constant, so they cancel (F-B2). `(1 | word)` and `(1 | token)` are the word and phone-context intercepts; `(1 + T | speaker)` and `(1 + T | L1)` let the target effect vary by speaker and by L1, so β3 is judged against L1-to-L1 variation, not token-to-token variation (F-B1).

**L1 permutation p (robustness; required for "robust").** Fit `glmer(y ~ T * L1 + pos + mclass + scen + (1 | word) + (1 | token) + (1 + T | speaker))`; b_l = T slope of L1 l; S = mean b_l over lacking L1s − mean over having L1s. Recompute S for every assignment of the lack label to the same number of L1s among the L1s with status lack or have (all assignments if ≤ 10,000, else 10,000 random, seed 2026). p_perm = share of assignments with S ≥ S_obs (observed included). The minimum attainable p_perm is in §4. It is reported for every contrast together with that minimum. For CORONAL_NE the minimum is 0.0065: its permutation test can reach p < 0.05 but carries little information.

#### 5.2.1 P1 for SCHWA_FINAL (token level)

Rows: eligible tokens with `err_phone = 1` and op ∈ {S, SPLIT}, non-native speakers, L1 status lack or have; T from `token_role` (T = obstruent-final after a deleted final schwa; C = vowel-final). y = 1 iff the token is a SPLIT, or the unit-cost alignment has a vowel inserted after the last reference phone, or the hypothesis phones equal the reference's `underlying=True` form.

```r
s1 <- glmer(y ~ T * L + nph + logf + scen + (1 | word) + (1 + T | speaker) + (1 + T | L1),
            family = binomial, ...)
```

Test of `T:L` as in §5.2; enters the Holm family if SCHWA_FINAL is confirmatory.

### 5.3 O1: omnibus model for H1

Rows: all phones (consonants and vowels) of the P1 tokens (non-native speakers). X_tj = 1 iff phone j is a target of a confirmatory contrast whose status is lack for the speaker's L1. Rows where phone j is a target of a contrast with status tie for that L1 are dropped. SCHWA_FINAL is not in O1.

```r
o1 <- glmer(y ~ X + phone + pos + scen + (1 | word) + (1 | token) + (1 | speaker) + (1 | L1)
              + (1 | phone:L1), family = binomial, ...)
o0 <- update(o1, . ~ . - X)
```

`(1 | phone:L1)` absorbs any phone × L1 deviation; β_X asks whether the predicted cells deviate more than the other cells. Test: LRT o1 vs o0, one-sided. Profile permutation: fit o0 once; S = mean BLUP of `phone:L1` over cells with X = 1 − mean over the other cells (cells weighted equally); permute the L1 → lack-profile mapping over the 18 L1s (10,000 random permutations, seed 2026); p_perm = share with S ≥ S_obs. Minimum attainable p_perm = 1/10,000.

### 5.4 W1: word-level model (secondary; the proposal's Eq. 1 with controls)

Rows: eligible tokens of non-native speakers with L1 status lack or have for c. C = `c_w(...)`. acc = logit of the speaker's `err_phone` rate on tokens with no target of any contrast whose status is lack for the speaker's L1.

```r
w1 <- glmer(e ~ C * L + nph * L + logf * L + eng * L + scen * L + C * acc
              + rate + age_group + gender + belt + snr
              + (1 + C + nph || speaker) + (1 + C | L1) + (1 + L | word),
            family = binomial, ...)
```

Report β3 (`C:L`) with a 95 % CI. W1 does not enter the success count.

### 5.5 Fitting and simplification (all models)

bobyqa, maxfun 2e5. A fit fails if it is singular or does not converge (max |gradient| > 0.002 after `allFit`; the best log-likelihood among converged optimizers is used). On failure, simplify in this order and stop at the first model that fits: (1) remove random-effect correlations (`||`); (2) remove `(1 | word)` (P1, O1) or the `L | word` slope (W1); (3) remove the T (C) slope by speaker; (4) remove the T (C) slope by L1 — then β3 is tested by p_perm only. If no model fits, the contrast counts as not supported. The final structure is reported for every model. Software: R 4.3.3, lme4 1.1-35.5, data.table 1.17.8 (`scripts/phonology/ada_salr.yml`).

### 5.6 Native baseline, specificity, direction

- The same P1 rows for the 10 Hindi-L1 speakers give the native T effect per contrast (reported with CI, not tested).
- Specificity matrix: for target set c and lack assignment c′ (every confirmatory c′), S(c, c′) from the P1 L1-slope model of c. Transfer predicts S(c, c) > median over c′ ≠ c of S(c, c′). A supported contrast is "specific" if this holds.
- Placebo targets {k, m} (lacking in no L1): P1 with each confirmatory lack assignment; β3 expected near 0. Reported.
- Direction D1: among target-phone rows with a substitution, z = 1 iff the hypothesis phone is in the predicted set for the speaker's L1 (`prereg/substitutions.csv`; L_s = 0 speakers: union of the predicted sets). `glmer(z ~ L + pos + (1 | speaker) + (1 | L1))`; odds ratio with 95 % CI.

### 5.7 Fixed analysis choices

| Choice | Value |
|---|---|
| Primary system | `indicconformer-600m-ctc` @ `2a77d305` |
| Reference | `text` with §9 eligibility and the standardisation-pair exclusion; `verbatim` for H3 and R6 |
| Normalisation | `normalize_orthographic(nukta="keep", digits="words")`, default rules, code at the tag |
| Token error | `err_phone` |
| Word alignment | `align(max_span=4, cost="feature", nukta="keep")` |
| Phone alignment for outcomes | `cost="unit"`; co-optimal ambiguity dropped |
| Speakers | non-native (122) for H1 and H2; Urdu kept and flagged; Hindi-L1 = native baseline |
| L_s | `status` in `prereg/predictions.csv` at the tag; ties excluded |
| Frequency | `prereg/frequency_source.txt` |
| Inference | LRT (one-sided by sign); Holm over K; p_perm (seed 2026) required for "robust" |
| Random effects | (1 \| word) + (1 \| token) + (1 + T \| speaker) + (1 + T \| L1); §5.5 order |
| Seeds | 2026 for permutations, sampling and simulation |
| Tagger (O3, not the gate) | `TaggerConfig(predicted_pairs=frozenset())` (prediction-free) is primary for O3 and every level-share claim; the default `PREDICTED_PAIRS` run is sensitivity; δ = 0.75 and the lists as in `salproj.tagger` at the tag; the δ sweep is descriptive |
| Gate | P1 count only (§2); tag shares, k, δ do not enter |
| ष | the G2P writes ʃ (flag `ssa`); SIB_SH targets are ʃ |
| G2P accuracy | held-out word accuracy 93.4 % (`docs/pipeline.md`) |

## 6. Outcomes, robustness, power

### 6.1 Outcomes

- H1 supported / failed: §2 (O1).
- Contrast c supported: §2 (P1, Holm). Not supported: any other result. Contrary: β3 < 0 with the two-sided 95 % CI below 0.
- Contrast c **robust**: supported, and p_perm < 0.05, and β3 > 0 for `mms-1b-all`, and β3 > 0 in R1–R6 and in R9 for every left-out L1. Contrast c **specific**: §5.6.
- CORONAL_NE rests on 2 L1s recorded in one state (Assam). It is reported as "L1-confounded" whatever the result, and called robust only if also specific.

### 6.2 Robustness models (do not change the success count)

| ID | Change |
|---|---|
| R1 | W1 (word level) |
| R2 | Hindi-L1 speakers added to the L_s = 0 group (the first draft's pooling) |
| R3 | extempore utterances only |
| R4 | graded L instead of status; ties at 0.5 included |
| R5 | mechanical coding (no overrides): primary mean, `union`, `best_source`, `ra_only`, threshold ≥ 0.5, `old_rule` (old Z rule, no allophones) |
| R6 | reference `verbatim` (tags removed) instead of `text` |
| R7 | `err_string` instead of `err_phone`; `nukta="strip_loan"` and `"strip_all"` for e_t, with targets from the un-stripped reference |
| R8 | other systems: `mms-1b-all`, `whisper-large-v3`, `indicconformer-600m-rnnt` |
| R9 | leave out each lacking L1 in turn; report the range of β3 |
| R10 | conditional logistic regression stratified by token (`survival::clogit`), speaker-clustered SE |
| R11 | word types said by both L_s groups only |
| R12 | feature-cost phone alignment instead of unit cost |
| R13 | without Urdu |

### 6.3 Power simulation and the success criterion

Reference-only: `scripts/phonology/build_power_table.py` (eligible reference tokens of non-native speakers, P1 roles, L1 status; no ASR output) and `scripts/phonology/power_p1.R` (run on Ada with Slurm). Generative model: token error probability 0.15 (LAHAJA paper: IndicConformer-family WER 14–19 %), speaker SD 0.5 and L1 SD 0.3 on the logit; within an erroneous token each phone is wrong with probability 0.30 (token SD 0.5); L1 slope SD 0.3 on T; an extra log-OR on target phones of lacking L1s. SCHWA_FINAL: P(final-vowel or split error | erroneous token) = 0.10, word SD 0.5. The P1/s1 model of §5.2 is fitted with the §5.5 order (in the simulation a fit fails on `isSingular` or an lme4 convergence message; `allFit` is not run). Power = share of simulations with one-sided LRT p < 0.05 / K₀, K₀ = 6 candidates; failed fits count as non-significant. The null runs (OR = 1) check the type I error of the LRT with this random-effects structure. Seeds 2026·1000 + chunk·100 + sim. Results: `prereg/power.csv`.

**Results** (`prereg/power.csv`; simulation code at `871fc70`; 200 simulations at OR = 2 and 100 at OR = 1 per contrast; α = 0.05/6 = 0.0083 one-sided):

| Contrast | Rows per simulation (median) | T rows of lacking L1s | Power at OR = 2 | Rejection at OR = 1 (α/6) | Rejection at OR = 1 (α = 0.05) | Fits ending at level 4 / 5 (OR = 2) | Status |
|---|---|---|---|---|---|---|---|
| CORONAL_NE | 28,546 | 681 | 0.64 | 0.01 | 0.04 | 102 / 1 of 200 | **confirmatory** (L1-confounded) |
| BREATHY | 24,236 | 172 | 0.56 | 0.01 | 0.08 | 83 / 56 | **confirmatory** |
| VLEN | 14,083 | 2,128 | 0.92 | 0.02 | 0.08 | 103 / 6 | **confirmatory** |
| SCHWA_FINAL | 7,426 | 734 | 0.56 | 0.01 | 0.05 | 43 / – | **confirmatory** |
| SIB_SH | 25,880 | 134 | 0.495 | 0.02 | 0.04 | 70 / 75 | exploratory (power < 0.5) |
| FLAP | 24,733 | 77 | 0.285 | 0.00 | 0.02 | 51 / 110 | exploratory (power < 0.5) |

Levels refer to §5.5 (4 = no T slope by speaker; 5 = no T slope by L1). Failed fits (2–15 %) count as non-significant. Reading:
- **K = 4** confirmatory contrasts: CORONAL_NE, BREATHY, VLEN, SCHWA_FINAL. SIB_SH (0.495, Monte Carlo SE 0.035) misses the pre-set 0.5 by a hair and is exploratory by the rule; FLAP has too few target rows (77) for power.
- **Gate = ⌈K/2⌉ = 2 of 4.** If all four effects are OR = 2 (and, conservatively, each is tested at 0.05/6 instead of the Holm thresholds for K = 4), the probability of ≥ 2 supported contrasts is 0.91 (≥ 3: 0.60; all 4: 0.19), treating the tests as independent. Under the null (all OR = 1) the observed per-contrast rejection rates (0.01–0.02) give P(≥ 2) ≈ 0.001; Holm bounds the family-wise rate at 0.05 in any case. A gate of 3 or 4 would have power 0.60 or 0.19, so 2 is the largest count with high power.
- Type I error: at α/6 the null rejection rate is 0–2 % (nominal 0.8 %; Monte Carlo SE ≈ 0.9 pp); at α = 0.05 it is 2–8 % (SE ≈ 2.2 pp; BREATHY and VLEN 8 %). The LRT with this random-effects structure may be mildly anti-conservative; this is one reason "robust" also needs p_perm < 0.05.
- In 40–80 % of simulations the fit was singular and the §5.5 order removed the T slope by speaker (level 4) or by L1 (level 5). Level 5 means the prereg tests β3 by p_perm only (§5.5); the simulation kept the LRT p there. For BREATHY, SIB_SH and FLAP, level 5 is frequent, so the real test may often be the permutation test.
- Simulation simplifications: PIRLS-only fits (nAGQ = 0; one full fit took 200 s with nAGQ = 0 vs 459 s with nAGQ = 1 on a SIB_SH data set); `isSingular` and lme4 convergence messages instead of `allFit`; the standardisation-pair exclusion approximated (2,464 non-native tokens dropped); W2 added phone-level word (SD 0.3), speaker (SD 0.3) and L1 (SD 0.2) intercepts to the review's generative model so that every fitted variance exists.

## 7. H2: distance vs family vs region

- Unit: the 18 non-native L1s. Outcome y_l = log of the L1's corpus-level error rate: (Σ `err_phone` over eligible reference tokens + insertions) / (eligible reference tokens), primary system. Weight: number of eligible tokens.
- Predictors: d = `d_contrast_graded_tested` in `prereg/distances.csv` (mean graded L over the K confirmatory contrasts; ties count 0.5); family = Indo-Aryan / Dravidian / Sino-Tibetan; region = zone of the modal `native_state` of the L1's speakers: North (JK, HP, PB, HR, DL, UK, UP, RJ, CH), Central (MP, CG), East (BR, JH, WB, OD), Northeast (AS, AR, MN, ML, MZ, NL, SK, TR), West (GJ, MH, GA, DNHDD), South (KA, KL, TN, AP, TS, PY). Controls in every model: read share, mean logf of the L1's reference tokens, English share.
- Models (weighted least squares on 18 points): M0: y ~ controls; M_D: + d; M_F: + family; M_R: + region.
- Primary criterion: leave-one-L1-out RMSE (18 folds; an L1 whose family or region level is absent from the training fold is predicted by M0). Secondary: AICc.
- **H2 supported** iff the slope of d is > 0 with a 95 % CI (t with the residual df) that excludes 0, **and** LOLO RMSE(M_D) < LOLO RMSE(M_F) and < LOLO RMSE(M_R). Otherwise failed.
- Robustness: speaker-level LMM `lmer(y_s ~ d + read_share + age_group + gender + (1 | L1), REML = FALSE)` with LRT for d; without Urdu; `d_jaccard_inventory` and `d_feature_hindi_to_l1` (after the `ç` fix); mechanical d (`d_contrast_mechanical_tested`); Hindi-L1 speakers added with a `native` indicator in every model.
- Directional predictions (d, highest first): Bodo 0.88 > Tamil, Odia 0.50 > Assamese 0.42 > Maithili, Gujarati, Kashmiri, Konkani 0.375 > Malayalam 0.31 > Telugu 0.30 > Bengali, Marathi, Nepali, Punjabi, Sindhi, Dogri 0.25 > Kannada, Urdu 0.125 (`prereg/distances.csv`). With K = 4, d takes few distinct values (ties); the Jaccard and feature distances (robustness) are finer. Directional claims: the d slope is positive; Kannada and Telugu are predicted below Tamil; Malayalam is predicted between Telugu and Tamil. The proposal's "explains the Kannada and Malayalam result" is not a test (F-m5); the testable form is this ordering and the sign of the d slope.

## 8. H3: gender agreement

- Groups: G′ = L1s without arbitrary grammatical gender on inanimate nouns: Assamese, Bengali, Odia, Bodo (no gender) and Tamil, Telugu, Kannada, Malayalam (semantic gender only). Nepali and Maithili join G′ only if a cited grammar (page) shows no agreement for inanimate nouns; W2 read none before the tag, so they stay in the comparison group. Comparison: the other non-native L1s. Secondary: three levels (none / semantic / grammatical), ordinal (F-M10).
- Sites: tokens of the `verbatim` reference (tags removed, `normalize_minimal`) in this closed list (masc. -ā / masc. obl. or pl. -e / fem. -ī): मेरा मेरे मेरी, तेरा तेरे तेरी, हमारा हमारे हमारी, तुम्हारा तुम्हारे तुम्हारी, अपना अपने अपनी, उसका उसके उसकी, इसका इसके इसकी, उनका उनके उनकी, इनका इनके इनकी, किसका किसके किसकी, का के की, था थे थी, रहा रहे रही, गया गए गई (गये गयी), हुआ हुए हुई, सकता सकते सकती, वाला वाले वाली, लगा लगे लगी. The gender counterpart of an -ā/-e form is the -ī form; of an -ī form, the -ā and -e forms.
- Sampling: at most 25 sites per speaker, at most 5 of them के, stratified by form, seed 2026. A pilot of 100 random sites (blind, any speaker) sets one rule before the main annotation: a form with > 50 % "cannot judge" in the pilot is dropped from the list.
- Annotation: two annotators label each site standard / non-standard / cannot judge from the `verbatim` sentence only, blind to L1, speaker and ASR output; Cohen's κ reported; disagreements resolved by discussion; "cannot judge" dropped.
- **H3a:** `glmer(nonstd ~ G + (1 | speaker) + (1 | L1) + (1 | form), family = binomial)`, non-native speakers. Supported iff the G coefficient > 0, one-sided LRT p < 0.05.
- **H3b:** non-standard sites with an aligned hypothesis word (alignment of `verbatim`, tags removed, vs hypothesis). r = 1 iff the hypothesis word is the gender counterpart. `glmer(r ~ system + (1 | site) + (1 | speaker), family = binomial)` with system = `whisper-large-v3` vs `indicconformer-600m-ctc`. Supported iff the Whisper coefficient > 0, one-sided LRT p < 0.05 (a decoder with a stronger language model repairs more). It fails if the two systems repair equally often or the CTC system repairs more. Reported, not tested: repair share per system with 95 % CI; the counterpart rate at standard sites; the counterpart rate at non-agreement word-final aː/iː sites (acoustic baseline).
- **H3 supported** iff H3a and H3b are both supported. H3 is not in the Holm family of H1.

## 9. Exclusions (fixed now; counts reported)

- Utterances (per ASR system): empty hypothesis, or more than 3 × the reference word count.
- Reference tokens: a non-Devanagari character after normalisation; strict `g2p_word` raises; G2P flags `code_mixed`, `latin_lexicon`, `latin_rules`, `numeral`, `mixed_script`, `malformed`.
- **Standardisation pairs (F-M11).** A `text` token is excluded if it aligns (after `normalize_orthographic(nukta="strip_all", digits="words")` on both sides, `salproj.align.align` defaults) with a `verbatim` word such that the pair is in `prereg/standardisation_pairs.csv`. W2 built that list before the tag from the pooled `text` → `verbatim` table (`prereg/text_verbatim_pairs.csv`, no L1 information): colloquial or lexical variants only. Pairs of a predicted type (nasal loss such as हैं/है, an added final vowel such as कर्नाटक/कर्नाटका, sibilant, aspiration, vowel length, flap) are not listed; those tokens stay. The list has 41 pairs covering 2,821 of 100,127 `text` tokens in the pooled table (2.8 %; all speakers; वह/वो 1,106, यह/ये 594, पर/पे 426, कर/के 189, बहुत/बहोत 103, छः/छे 102, न/ना 89). R6 uses `verbatim` as the reference.
- Hypothesis words that the lenient G2P repairs (`hyp_malformed`) or that are in Latin script: the token keeps its `err_phone`; it is excluded from phone-level rows (P1, O1, D1). Counts per system reported pooled; per L1 only after the tag.
- Phone rows with an ambiguous co-optimal alignment (§5.1): dropped and counted.
- English-glossed tokens: kept (covariate `eng`); excluded from the exploratory Z and F analyses.
- No speaker, frequency or duration exclusions. No outlier removal.

## 10. Confounds

| Confound | Handling |
|---|---|
| Non-nativeness vs transfer | Non-native speakers only; L_s = 0 = non-natives whose L1 has c |
| Word length, frequency, loans, context, overall accentedness | Within-token phone design (P1, O1); W1 interactions; `acc × C` in W1 |
| L1 = state = recording campaign | (1 + T \| L1); L1 permutation; specificity matrix and placebo (§5.6) |
| Read vs extempore; IndicVoices prompt overlap | scen in every model; R3; MMS replication for "robust" |
| Hindi exposure, age, gender | belt, age_group, gender in W1 and H2; education not available (limitation) |
| Recording quality | snr in W1 |
| Region-specific words, named entities | R11; P1 is within-token |
| Standardised reference (5.3 % of `text` tokens differ from `verbatim`) | standardisation-pair exclusion (§9); R6 |
| Orthographic noise | `err_phone`; R7 |
| Alignment bias towards predicted pairs | unit-cost phone alignment, ambiguous rows dropped; R12 |
| G2P errors | held-out word accuracy 93.4 %; the G2P also runs on hypothesis words, so errors are not independent of L_s (P-B1); the within-token design limits the effect |
| Inventory source, variety, ties | §4 status and overrides; R4, R5; Dhaka/Pakistani and duplicate-source checks in `docs/phonology.md` |

## 11. Sample size caveat

- 3 (Urdu) to 12 (Telugu) speakers per L1. L_s is constant within an L1, so the effective number of independent units for the L_s effects is the number of L1s with status lack or have (11–18 per contrast), not the number of speakers. Pooling all speakers whose L1 lacks c into L_s = 1 gives 12–51 speakers per lacking group.
- CORONAL_NE: 2 L1s, 12 speakers, one state. Its L1 permutation test cannot reach p < 0.0065.
- The power simulation (§6.3) assumes the effect size and variance components stated there; real power may be lower. A non-significant contrast is not evidence of no transfer; effect sizes and CIs are reported for every contrast.

## 12. Exploratory analyses (no confirmatory claims)

- Loan contrasts Z and F (English-glossed tokens excluded; targets from the un-stripped reference; scored only for systems whose pooled hypothesis nukta count is ≥ 0.5 × the pooled reference count, computed once); NASAL_LEX; SIB_S (Bengali s → ʃ); ASP (Tamil); VOICING; V_B; Assamese s → x.
- Per-L1 β3 estimates (atlas), including DENT_RETRO and AFFRIC separately.
- O3 decomposition from `salproj.tagger` with `predicted_pairs=frozenset()` (primary for every statement about level shares and how much of an L1 group's WER gap each level explains). The default run (predicted pairs exempt from the edit cap) is sensitivity: with it, the predicted error types become "phonological" more easily, and L_s = 1 speakers are expected to make them, so a larger phonological share would partly restate H1.

## 13. Review findings → resolution

| ID | Resolution |
|---|---|
| F-B1 | (1 + T \| speaker) + (1 + T \| L1) in every primary model; LRT; L1 permutation with its minimum p (§4) for "robust"; CORONAL_NE merge; §5.5 order |
| F-B2 | primary test at phone level within erroneous tokens (P1, O1); W1 secondary with controls |
| F-B3 | SIB_SH (ʃ only), SCHWA_FINAL, VLEN non-final, NASAL exploratory (NASAL_LEX) |
| F-B4 | FLAP by phone availability (PHOIBLE allophones) plus 4 page-cited overrides; Gujarati and Marathi VLEN → lack (page-cited) |
| F-M1 | ternary status; ties excluded; both resolutions in R4/R5 |
| F-M2 | `ç` counted as ʃ (code and check); wrong statements removed from `docs/phonology.md` |
| F-M3 | Z, F exploratory |
| F-M4 | O1 omnibus for H1; gate on power-screened contrasts (§6.3) |
| F-M5 | non-native speakers only; Hindi-L1 baseline; Urdu flagged; R13 |
| F-M6 | scen in every model; R3 extempore; MMS for "robust" |
| F-M7 | belt, age, gender, snr (W1); R11; L1 random slope and permutation |
| F-M8 | H2 on 18 L1s, L1-level outcome, LOLO primary, AICc secondary |
| F-M9 | §5.7 fixed choices; frequency source fixed; software versions |
| F-M10 | H3 rewritten (G′, (1 \| L1), (1 \| form), system contrast for H3b) |
| F-M11 | standardisation-pair exclusion; R6 |
| F-m1 | theory wording (§3) |
| F-m2 | page citations for every non-tie literature cell; uncited cells are ties |
| F-m3 | Telugu coded 1 from a page-cited source (all native words end in vocoids); Konkani and Maithili ties |
| F-m4 | old Z rule and no-allophone coding in R5 (`old_rule`) |
| F-m5 | directional H2 predictions instead of "explains" |

## 14. Deviations

None yet. Any change after `prereg-v1` is listed here with date, reason and effect.

## References

Full list in `docs/phonology.md`. Core: Lado (1957); Flege (1987; 1995); Flege & Bohn (2021); Best & Tyler (2007); Ohala (1983; 1994); Moran & McCloy (2019, PHOIBLE 2.0); Ghai (1980); Grierson (1903; 1905; 1906); Bates et al. (2015, lme4); Barr et al. (2013); Clark (1973); Holm (1979); Javed et al. (2024, LAHAJA).
