# Pre-registration: L1 phonological transfer in Hindi ASR errors (LAHAJA)

> **Amended 2026-10-20: `prereg/amendment-01.md` (zero-labelling design).** No human labels anything. H3 (§2, §8) is now exploratory and automatic; the listening check is an automatic phone check (§12). This file is the current text; the original is at the tag `prereg-v1`.

- Status: revised draft after two adversarial reviews (`reviews/prereg_review.md` and `reviews/prereg_proposed_changes.md`, commit `24c0cd3`; `reviews/prereg_review_round2.md`, commit `117d550`) and the lead's decisions. Frozen by the git tag `prereg-v1` (set by the lead). Changes after the tag go to §14 with date and reason.
- Written: 2026-10-17; revised 2026-10-18 and 2026-10-19, by W2. Code and data: `src/salproj/phonology.py`, `scripts/phonology/`, `prereg/*`, `docs/phonology.md`. Outcome code (W3): `src/salproj/{align,outcomes}.py` at `ee528a6`, `e538e57`, `6cca540` (`docs/pipeline.md` §4a).
- Blindness: predictions come only from phoneme inventories (PHOIBLE 2.0; Ghai 1980 for Dogri) and primary descriptions read by W2 (pages in `prereg/overrides.csv`, `prereg/schwa_coding.csv`). W2 did not open any decode, score or error statistic. Other inputs: `results/speakers.csv` (metadata), the LAHAJA reference columns `text`, `normalized`, `verbatim` (pooled `text`/`verbatim` table; reference-only power simulation; H3 site sample), and the Hindi Wikipedia dump (word frequencies).
- Review finding IDs (F-…, R2-…) are cited where a section resolves them; §13 lists all of them.

## 1. Data, systems, speakers

- LAHAJA, Hugging Face `ai4bharat/Lahaja` @ `d4ffd2ec` (`docs/data.md`): 6152 utterances, 132 speakers, 19 values of `native_language` (self-reported L1).
- Reference: `text` (primary), with the standardisation-pair exclusion of §9. `verbatim` (tags removed) for H3 and robustness R6.
- ASR systems (W1; greedy, no external LM): **`indicconformer-600m-ctc` @ `2a77d305` (primary for H1 and H2)**; replications `mms-1b-all` @ `3d33597e`, `whisper-large-v3` @ `06f233fe`, `indicconformer-600m-rnnt`. The primary system's training data are not documented; its tokenizer is the IndicVoices tokenizer, and LAHAJA's read sentences and extempore questions come from IndicVoices (Javed et al. 2024). Therefore every model includes scenario, R3 is extempore-only, and "robust" needs β3 > 0 also for `mms-1b-all` (F-M6).
- Hypothesis files: no decode existed when this pre-registration was frozen (tag `prereg-v1`). After decoding, W1 records the sha256 of `results/decodes/indicconformer-600m-ctc.jsonl.gz`, `indicconformer-600m-rnnt.jsonl.gz`, `whisper-large-v3.jsonl.gz` and `mms-1b-all.jsonl.gz` in `prereg/decode_lock.csv` and the lead tags that commit `prereg-v1-decodes` before any analysis script reads them. Every analysis must verify these checksums and stop if one differs (R2-5).
- **Speakers for H1 and H2: the 122 non-native speakers (18 L1s).** The 10 Hindi-L1 speakers are a reported native baseline (§5.6), not part of any L_s group (F-M5). Urdu (3 speakers, living in Karnataka, Tamil Nadu and Telangana, the Dakhini area; standard Urdu inventories may not describe them) stays in and is flagged; robustness R13 drops Urdu.

## 2. Hypotheses

- **H1 (transfer, omnibus).** Inside misrecognised words, errors fall on Hindi target phones of the K confirmatory contrasts that the speaker's L1 lacks (as coded in §4) more often than expected from the phone, its position and the speaker's L1. Test: model O1 (§5.3). H1 is supported iff β_X > 0 with one-sided LRT p < 0.05 **and** L1-profile permutation p < 0.05.
- **H1 per contrast (atlas and decision gate).** For each confirmatory contrast c (§3), model P1 (§5.2). Contrast c is supported iff β3 > 0 with Holm-adjusted one-sided p < 0.05 over the K confirmatory contrasts (LRT p; p_perm when the model reaches level 5, §5.2). **Gate: transfer-rule augmentation iff at least 2 of the K = 3 contrasts count as supported, where CORONAL_NE counts only if it is supported and also "specific" (§5.6)** (justification in §6.3; R2-6).
- **H2 (distance).** Across the 18 non-native L1s, L1–Hindi phonological distance d predicts the L1's error rate better than language family or region (§7).
- **H3 (gender agreement; exploratory since amendment 01).** At automatically found agreement sites, compare per L1 group how often each ASR system, and the `text` reference, gives the `verbatim` form or its gender counterpart (§8). No confirmatory claim.

## 3. Contrasts

Definitions: `prereg/contrasts.csv`, `docs/phonology.md` §4. Targets are `salproj.hindi_phones` symbols (the G2P alphabet). Comparison phones (T = 0 rows of P1): the other phones of the same class (consonants or vowels) in the same token, except the listed partners.

| ID | Hindi targets (T = 1) | Comparison phones (T = 0) | Predicted substitution (L_s = 1) | Status |
|---|---|---|---|---|
| CORONAL_NE | t̪ t̪ʰ d̪ d̪ʱ ʈ ʈʰ ɖ ɖʱ tʃ tʃʰ dʒ dʒʱ | other consonants except s z ʃ ʂ | dental and retroflex → one alveolar series; tʃ → s, dʒ → z | **confirmatory** (flagged "L1-confounded": 2 L1s, one state) |
| BREATHY | bʱ d̪ʱ ɖʱ dʒʱ ɡʱ | other consonants except b d̪ ɖ dʒ ɡ | Cʱ → C; Dogri, Punjabi: C + tone, initial devoicing | **confirmatory** |
| VLEN | ɪ iː ʊ uː ɪ̃ ĩː ʊ̃ ũː, not word-final | other vowels, not word-final | ɪ, iː → i; ʊ, uː → u | **confirmatory** |
| SCHWA_FINAL | word whose surface form ends in an obstruent after a deleted final schwa | vowel-final words | one epenthetic vowel after the word | exploratory (simulated power 0.475 < 0.5 after the Odia recoding) |
| SIB_SH | ʃ (ष is ʃ in the G2P) | other consonants except s | ʃ → s; Tamil: ʃ → s or tʃ | exploratory (simulated power 0.495 < 0.5) |
| FLAP | ɽ ɽʱ | other consonants except ɖ ɖʱ r | ɽ → ɖ or r | exploratory (simulated power 0.285 < 0.5) |
| Z, F | z; f | — | z → dʒ; f → pʰ, or pʰ → f | exploratory (loan contrasts, F-M3) |
| NASAL_LEX | lexical nasal vowels; no है/हैं, no inflectional -ें -ों -ीं -एँ | — | Ṽ → V or VN | exploratory (F-B3) |
| SIB_S | s | — | s → ʃ (Bengali) | exploratory (1 L1) |
| ASP, VOICING, V_B | as in `contrasts.csv` | — | — | exploratory (< 2 L1s lack) |
| DENT_RETRO, AFFRIC | the two parts of CORONAL_NE | — | — | atlas only |

The six **candidates** are CORONAL_NE, BREATHY, SIB_SH, FLAP, VLEN, SCHWA_FINAL. Changes from the first draft (F-B1, F-B3): DENT_RETRO and AFFRIC are merged (same two L1s); SIB → SIB_SH (80.7 % of the old SIB target tokens had only /s/, which the lacking L1s have); SCHWA → SCHWA_FINAL (the old target counted medial deletion and standardised वह/यह); VLEN drops word-final vowels (the G2P lengthens them); Z, F, NASAL become exploratory. After the power screen (§6.3), SIB_SH and FLAP are exploratory; after the Odia recoding (R2-1) and the rerun of its simulation, SCHWA_FINAL is exploratory too.

**Confirmatory rule (fixed before the power simulation, unchanged).** A candidate is confirmatory iff, after ties are removed (§4): ≥ 2 non-native L1s lack it, ≥ 3 have it, ≥ 10 speakers lack it, and the simulated power of its P1 test at OR = 2 is ≥ 0.5 (§6.3). **K = 3: CORONAL_NE, BREATHY, VLEN.** K does not change after the tag. A confirmatory contrast whose model cannot be fitted (§5.5) counts as not supported.

**Theory.** Contrastive analysis (Lado 1957) gives the candidate. Each L_s = 1 cell is a candidate single-category assimilation (PAM-L2, Best & Tyler 2007), inferred from the inventory. L_s is a proxy: it ignores L2 input and proficiency (SLM-r, Flege & Bohn 2021) and allophony except where §4 codes it. SLM (Flege 1987; 1995) predicts that experienced L2 users learn "new" sounds better than "similar" ones; this is one reason Z and F are exploratory (F-m1).

## 4. L_s

- Source: `prereg/predictions.csv`, column `status`, by the speaker's `native_language` (Konkani = `gom`).
- Graded L = mean lack over the L1's inventories; lack per inventory = mean of the predicate on core (non-marginal) segments and on all segments.
- **Status: lack iff graded L > 0.5; have iff graded L < 0.5; tie iff graded L = 0.5.** Tie cells are excluded from that contrast's primary models (neither group). R4 and R5 use both tie resolutions (F-M1).
- Fixes: (a) a voiceless fricative written `ç` (RA and SPA spelling of श) counts as the palatal sibilant (F-M2); (b) FLAP and F are coded by phone availability: ɽ (f, ɸ) as a phoneme **or** as a PHOIBLE allophone (F-B4); a nasalised flap [ɽ̃] does not count (R2-6). Only 12 of the 53 inventories have allophone data; an inventory without it scores FLAP on its phonemes only.
- Overrides (`prereg/overrides.csv`): each row has a primary source read by W2, with page. Without a readable primary source the mechanical value is kept. Rows: Odia, Malayalam, Nepali, Telugu FLAP → have; Gujarati, Marathi VLEN → lack; Bengali SIB_S → lack; Tamil SIB_SH substitution text. R5 reports the purely mechanical coding.
- SCHWA_FINAL: `prereg/schwa_coding.csv`; every non-tie row cites a primary page; L1s without a primary page read are ties (excluded). **Odia is a tie** (R2-1): standard (Katki) Odia adds a final vowel to C-final words (Guru, Nayak & Sanyal 2025: 186), but Sambalpuri has C-final words (cor, ɡoɽ, kol; pp. 185, 187), and 5 of the 8 LAHAJA Odia speakers live in Bargarh and Sundergarh (western Odisha). W2 read pp. 184–188 of the paper.

**Status matrix (candidate contrasts; L = lack, h = have, t = tie; bold = confirmatory):**

| L1 | speakers | **CORONAL_NE** | **BREATHY** | **VLEN** | SCHWA_FINAL | SIB_SH | FLAP |
|---|---|---|---|---|---|---|---|
| Assamese | 6 | L | h | L | h | L | L |
| Bengali | 10 | h | h | L | h | h | h |
| Bodo | 6 | L | L | L | t | L | L |
| Dogri | 6 | h | L | h | h | h | h |
| Gujarati | 4 | h | h | L | t | h | t |
| Kannada | 8 | h | h | h | t | h | L |
| Kashmiri | 7 | h | L | h | t | h | L |
| Konkani | 7 | h | t | t | t | t | L |
| Maithili | 6 | h | h | L | t | t | t |
| Malayalam | 11 | h | t | h | L | h | h |
| Marathi | 6 | h | h | L | h | h | L |
| Nepali | 5 | h | h | L | h | L | h |
| Odia | 8 | h | h | L | t | L | h |
| Punjabi | 7 | h | L | h | h | h | h |
| Sindhi | 5 | h | h | h | L | h | h |
| Tamil | 5 | h | L | h | L | L | h |
| Telugu | 12 | h | h | h | L | h | h |
| Urdu | 3 | h | h | h | t | h | h |

| Contrast | L1s lack / have / tie | Speakers lack / have / tie | Min. attainable L1 permutation p |
|---|---|---|---|
| **CORONAL_NE** | 2 / 16 / 0 | 12 / 110 / 0 | 1/153 = 0.0065 |
| **BREATHY** | 5 / 11 / 2 | 31 / 73 / 18 | 1/4368 = 0.00023 |
| **VLEN** | 8 / 9 / 1 | 51 / 64 / 7 | 1/24310 = 0.00004 (all 24,310 assignments enumerated) |
| SCHWA_FINAL | 4 / 6 / 8 | 33 / 40 / 49 | 1/210 = 0.0048 |
| SIB_SH | 5 / 11 / 2 | 30 / 79 / 13 | 1/4368 = 0.00023 |
| FLAP | 6 / 10 / 2 | 40 / 72 / 10 | 1/8008 = 0.00012 |

## 5. H1: variables, models, tests

### 5.1 Common definitions

- Text: reference `text` and hypothesis, both `normalize_orthographic(·, nukta="keep", digits="words")`, default rule set of `salproj.normalize` at the tag. Word alignment: `salproj.align.align(ref, hyp, max_span=4, cost="feature", nukta="keep")` at the tag (feature cost only orders equal-error word paths).
- Eligible token: a reference word that passes §9.
- **Token error e_t = `err_phone`** of `align`: 1 iff the phones of the aligned hypothesis differ from the reference phones (`nukta="keep"`, so z/dʒ and f/pʰ still differ); D is 1. Exact SPLIT and MERGE (an exact string or phone match across a word boundary) have `err_phone = 0` by construction. Spelling-only variants are not recognition errors. Known cost: true homophones (जाति/जाती) count as correct. `err_string` is robustness R7.
- **Phone-level outcome (primary).** For each P1-eligible token, the reference phones (surface G2P) and the hypothesis phones of the outcome view are aligned with **unit cost**. y_tj = 1 iff reference phone j is substituted or deleted in every co-optimal unit-cost alignment; y_tj = 0 iff it is matched to an identical phone in every co-optimal alignment; otherwise the row is dropped and counted (`salproj.align.coopt_phone_status`, via `salproj.outcomes.phone_rows`).
- **Outcome view (R2-2).** Word-level e_t, WER and token eligibility use the exact alignment. For phone-level outcomes (P1, O1, D1, SCHWA_FINAL) an S token marked `fuzzy = ("split", …)` takes the hypothesis words of its fuzzy window, except that an inserted word whose surface phones are a single vowel is never added: `salproj.outcomes.VIEW_DEFAULT = "no_single_vowel"` (one of `outcomes.VIEWS = ("no_single_vowel", "exact", "fuzzy")`; `outcomes.hyp_words_for_outcome(al, tok, view)`; `token_phone_status`, `phone_rows` and `schwa_final_outcome` take `view=`). The window is found with `align` defaults (`cost="feature"`, `split_tau = 0.25`). Robustness R14: `view="exact"` (no reattachment); R15: `view="fuzzy"` (no single-vowel restriction); R16: `align(..., fuzzy_cost="unit")` (changes only the window).
- pos_tj: initial, medial or final phone of the word (`phonology.positions`). mclass_j: stop, affricate, fricative, nasal, liquid, glide (`phonology.manner_classes`).
- T and C_w: `salproj.phonology.phone_roles(phones, c, word)` gives the T/C rows; `token_role(word, phones)` for SCHWA_FINAL; `c_w(...)` for word-level C_w.
- Covariates:
  - nph = surface phones of the word.
  - logf = log(1 + f_w), f_w = count of the normalised word in hiwiki-20261001 (`prereg/frequency_source.txt`). Counts for every normalised LAHAJA reference type are committed as `prereg/word_freq.csv` before the tag (extractor `scripts/phonology/word_freq.py`; dump sha1 and sha256 in its header) (R2-5).
  - eng = 1 iff, in `normalized`, the word is directly followed by a bracket token whose content starts with an upper-case Latin letter (`[Film]`); `normalized` words are split at hyphens; in an utterance whose `normalized` word count (brackets removed) differs from `text`, eng = 0 for all its words (the rule of `english_flags` in `reviews/prereg_review_checks.py`).
  - scen = Read/Extempore; rate = speaking rate (G2P vowels / audio duration, pauses included); age_group; gender; belt = the speaker's state is in UP, MP, BR, JH, RJ, HR, DL, CG, UK, HP or CH.
  - snr is **removed** (R2-5): no SNR implementation or values exist before the tag. Recording conditions are absorbed by the speaker intercepts and slopes.
  - Continuous covariates are z-scored over the analysed rows.

### 5.2 P1: per-contrast phone-level model (primary for the atlas and the gate)

Rows: one per reference phone j with role T or C for c, of a token t that is P1-eligible (`salproj.outcomes.p1_eligible`: `err_phone = 1`, op = S, no `hyp_malformed`, no `hyp_latin`), said by a non-native speaker whose L1 has status lack or have for c. op = S: exact SPLIT and MERGE have `err_phone = 0` by construction and are never rows (W3 M7). A fuzzy merge (an S token with deleted neighbours) is an S row; its deleted neighbours are D tokens and are not rows. `hyp_latin` = a hypothesis word carries the G2P flag `code_mixed` (it contains Latin letters) (W3 M6). The question: within an erroneous token, does the error fall on the target phone more often for L_s = 1 speakers than for L_s = 0 speakers?

```r
p1 <- glmer(y ~ T * L + pos * L + mclass + scen
              + (1 | word) + (1 | token) + (1 + T | speaker) + (1 + T | L1),
            data = d, family = binomial, nAGQ = 1,
            control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
p0 <- update(p1, . ~ . - T:L)
```

VLEN: no `mclass`. β3 = coefficient of `T:L`. Test: LRT of p1 vs p0 with statistic max(0, 2(ℓ1 − ℓ0)); one-sided p = p_LRT / 2 if β3 > 0, else 1 − p_LRT / 2. Holm over the K confirmatory contrasts, family-wise α = 0.05. Report exp(β3) with a 95 % profile CI and the model-implied probabilities of the four T × L cells. Within a token, word length, frequency, loan status, context and the speaker's overall error rate are constant, so they cancel (F-B2). `(1 | word)` and `(1 | token)` are the word and phone-context intercepts; `(1 + T | speaker)` and `(1 + T | L1)` let the target effect vary by speaker and by L1, so β3 is judged against L1-to-L1 variation, not token-to-token variation (F-B1).

**L1 permutation p.** Fit `glmer(y ~ T * L1 + pos + mclass + scen + (1 | word) + (1 | token) + (1 + T | speaker))`; b_l = T slope of L1 l; S = mean b_l over lacking L1s − mean over having L1s. Recompute S for every assignment of the lack label to the same number of L1s among the L1s with status lack or have: all N assignments if N ≤ 50,000 (then p_perm = #{assignments with S ≥ S_obs} / N, the observed one included), else N = 50,000 random assignments with seed 2026 (then p_perm = (1 + #{S* ≥ S_obs}) / (1 + N)). For the confirmatory contrasts all assignments are enumerated (153, 4,368, 24,310). The minimum attainable p_perm is in §4 and is reported with every p_perm. **When the model reaches level 5 (no T slope by L1, §5.5), the one-sided p_perm replaces the LRT p for this contrast in the Holm family** (R2-5). p_perm < 0.05 is also required for "robust" (§6.1).

#### 5.2.1 SCHWA_FINAL (token level; exploratory)

Rows: P1-eligible tokens (op = S), non-native speakers, L1 status lack or have; T from `token_role` (T = surface form ends in an obstruent after a deleted final schwa; C = vowel-final). Hypothesis phones from the outcome view (§5.1). y = `salproj.outcomes.schwa_final_outcome(al, tok, view="no_single_vowel")`: y = 1 iff (a) the hypothesis phones equal the reference's `underlying=True` form, or (b) `salproj.align.coopt_final_epenthesis(ref, hyp)` = 1, i.e. in every co-optimal unit-cost alignment exactly one phone is inserted after the last reference phone and that phone is a vowel. y = 0 iff `coopt_final_vowel_insertion` = 0 (no co-optimal alignment inserts a vowel there). Otherwise (some do, some do not) the row is dropped and counted (R2-2).

```r
s1 <- glmer(y ~ T * L + nph * L + logf + scen + (1 | word) + (1 + T | speaker) + (1 + T | L1),
            family = binomial, nAGQ = 1, ...)
```

Test of `T:L` as in §5.2. SCHWA_FINAL is exploratory (§3), so s1 is reported but is not in the Holm family or the gate. Robustness: R14 (exact view) and R15 (unrestricted fuzzy view).

### 5.3 O1: omnibus model for H1

Rows: all phones (consonants and vowels) of the P1-eligible tokens (non-native speakers). X_tj = 1 iff phone j is a target of a confirmatory contrast whose status is lack for the speaker's L1. Dropped rows: phone j is a target of a contrast with status tie for that L1; and (R2-6) phone j is a target of a non-confirmatory candidate contrast (SIB_SH, FLAP; SCHWA_FINAL is token-level and has no phone targets) whose status is lack for the speaker's L1. SCHWA_FINAL is not in O1.

```r
o1 <- glmer(y ~ X + phone + pos + scen + (1 | word) + (1 | token) + (1 | speaker) + (1 | L1)
              + (1 | phone:L1), family = binomial, nAGQ = 1, ...)
o0 <- update(o1, . ~ . - X)
```

`(1 | phone:L1)` absorbs any phone × L1 deviation; β_X asks whether the predicted cells deviate more than the other cells. Test: LRT o1 vs o0 (statistic max(0, 2(ℓ1 − ℓ0))), one-sided. Profile permutation: fit o0 once; S = mean BLUP of `phone:L1` over cells with X = 1 − mean over the other cells (cells weighted equally); permute the L1 → lack-profile mapping over the 18 L1s (50,000 random permutations, seed 2026); p_perm = (1 + #{S* ≥ S_obs}) / (1 + 50,000). Minimum attainable p_perm ≈ 0.00002.

### 5.4 W1: word-level model (secondary; the proposal's Eq. 1 with controls)

Rows: eligible tokens of non-native speakers with L1 status lack or have for c. C = `c_w(...)`. acc = logit of the speaker's `err_phone` rate on tokens with no target of any **confirmatory** contrast whose status is lack for the speaker's L1 (R2-5).

```r
w1 <- glmer(e ~ C * L + nph * L + logf * L + eng * L + scen * L + C * acc
              + rate + age_group + gender + belt
              + (1 + C + nph || speaker) + (1 + C | L1) + (1 + L | word),
            family = binomial, nAGQ = 1, ...)
```

Report β3 (`C:L`) with a 95 % CI. W1 does not enter the success count.

### 5.5 Fitting and simplification (all models)

Laplace approximation (nAGQ = 1); bobyqa, maxfun 2e5. A fit fails if `isSingular(m, tol = 1e-4)` is true or it does not converge (max |gradient| > 0.002 after `allFit` with the lme4 default optimizer set; the best log-likelihood among converged optimizers is used). The null model (p0, o0, …) is fitted with the same random-effects structure and the same procedure as its full model. The LRT statistic is max(0, 2(ℓ1 − ℓ0)). On failure, simplify in this order and stop at the first model that fits: (1) remove random-effect correlations (`||`); (2) remove `(1 | word)` (P1, O1) or the `L | word` slope (W1) — for s1 this step is skipped (no word term is removed); (3) remove the T (C) slope by speaker; (4) remove the T (C) slope by L1 — this is "level 5" in the counting of §6.3 and then β3 is tested by p_perm (§5.2). If no model fits, the contrast counts as not supported. The final structure is reported for every model. Software: R 4.3.3, lme4 1.1-35.5, data.table 1.17.8 (`scripts/phonology/ada_salr.yml`).

### 5.6 Native baseline, specificity, direction

- The same P1 rows for the 10 Hindi-L1 speakers give the native T effect per contrast (reported with CI, not tested).
- Specificity matrix: for target set c and lack assignment c′ (every one of the 6 candidates c′), S(c, c′) from the P1 L1-slope model of c. Transfer predicts S(c, c) > median over c′ ≠ c of S(c, c′). A supported contrast is "specific" if this holds. CORONAL_NE counts toward the gate only if it is specific (§2).
- Placebo targets {k, m} (lacking in no L1): P1 with each confirmatory lack assignment; β3 expected near 0. Reported.
- Direction D1: among target-phone rows with y = 1, z = 1 iff the hypothesis phone is in the predicted set for the speaker's L1 (`prereg/substitutions.csv`; L_s = 0 speakers: union of the predicted sets). The hypothesis phone is `PhoneRow.hyp` (the substituting phone when every co-optimal alignment agrees); rows with y = 1 where it is `None` (deletion, or several substituting phones) are dropped and counted (W3 M3). `glmer(z ~ L + pos + (1 | speaker) + (1 | L1))`; odds ratio with 95 % CI.

### 5.7 Fixed analysis choices

| Choice | Value |
|---|---|
| Primary system | `indicconformer-600m-ctc` @ `2a77d305` |
| Reference | `text` with §9 eligibility and the standardisation-pair exclusion; `verbatim` for H3 and R6 |
| Normalisation | `normalize_orthographic(nukta="keep", digits="words")`, default rules, code at the tag |
| Token error | `err_phone` (exact alignment) |
| Word alignment | `align(max_span=4, cost="feature", nukta="keep")` |
| Phone outcomes | `coopt_phone_status` (unit cost, co-optimal ambiguity dropped); view `VIEW_DEFAULT = "no_single_vowel"` |
| Fuzzy window | feature cost, `split_tau = 0.25` (W3 M5); R16: `fuzzy_cost="unit"` |
| `phone_pairs` | feature-cost `TokenAlignment.phone_pairs` feed only the tagger (O3); no pre-registered outcome uses them. R12 derives per-phone y from `phone_pairs` (pair op ≠ C) instead of the co-optimal unit-cost status (W3 M4) |
| Speakers | non-native (122) for H1 and H2; Urdu kept and flagged; Hindi-L1 = native baseline |
| L_s | `status` in `prereg/predictions.csv` at the tag; ties excluded |
| Frequency | `prereg/word_freq.csv` (hiwiki-20261001; `prereg/frequency_source.txt`) |
| Inference | LRT (one-sided by sign, statistic max(0, ·)); Holm over K = 3; p_perm replaces the LRT p at level 5; p_perm < 0.05 required for "robust" |
| Random effects | (1 \| word) + (1 \| token) + (1 + T \| speaker) + (1 + T \| L1); nAGQ = 1; §5.5 order |
| Seeds | 2026 for permutations, sampling and simulation |
| Tagger (O3, not the gate) | `TaggerConfig(predicted_pairs=frozenset())` (prediction-free) is primary for O3 and every level-share claim; the default `PREDICTED_PAIRS` run is sensitivity; δ = 0.75 and the lists as in `salproj.tagger` at the tag; the δ sweep is descriptive |
| Gate | P1 results only (§2); tag shares, k, δ do not enter |
| ष | the G2P writes ʃ (flag `ssa`) |
| G2P accuracy | held-out word accuracy 93.4 % (`docs/pipeline.md`) |

## 6. Outcomes, robustness, power

### 6.1 Outcomes

- H1 supported / failed: §2 (O1).
- Contrast c supported: §2 (P1, Holm). Not supported: any other result. Contrary: β3 < 0 with the two-sided 95 % CI below 0.
- Contrast c **robust**: supported, and p_perm < 0.05, and β3 > 0 for `mms-1b-all`, and β3 > 0 in R1–R6, R14 and in R9 for every left-out L1. Contrast c **specific**: §5.6.
- CORONAL_NE rests on 2 L1s recorded in one state (Assam). It is reported as "L1-confounded" whatever the result; it counts toward the gate and is called robust only if also specific.

### 6.2 Robustness models (do not change the success count)

| ID | Change |
|---|---|
| R1 | W1 (word level) |
| R2 | Hindi-L1 speakers added to the L_s = 0 group (the first draft's pooling) |
| R3 | extempore utterances only |
| R4 | graded L instead of status; ties at 0.5 included |
| R5 | mechanical coding (no overrides): primary mean, `union`, `best_source`, `ra_only`, threshold ≥ 0.5, `old_rule` (old Z rule, no allophones), duplicate-source inventories dropped |
| R6 | reference `verbatim` (tags removed) instead of `text` |
| R7 | `err_string` instead of `err_phone`; `nukta="strip_loan"` and `"strip_all"` for e_t, with targets from the un-stripped reference |
| R8 | other systems: `mms-1b-all`, `whisper-large-v3`, `indicconformer-600m-rnnt` |
| R9 | leave out each lacking L1 in turn; report the range of β3 |
| R10 | conditional logistic regression stratified by token (`survival::clogit`), speaker-clustered SE |
| R11 | word types said by both L_s groups only |
| R12 | per-phone y from feature-cost `phone_pairs` (pair op ≠ C) instead of the co-optimal unit-cost status |
| R13 | without Urdu |
| R14 | outcome view `"exact"` |
| R15 | outcome view `"fuzzy"` (single-vowel words reattached) |
| R16 | `align(..., fuzzy_cost="unit")` for the fuzzy window |

### 6.3 Power simulation and the success criterion

Reference-only: `scripts/phonology/build_power_table.py` (eligible reference tokens of non-native speakers, P1 roles, L1 status; no ASR output) and `scripts/phonology/power_p1.R` (run on Ada with Slurm, `ada_power.sbatch`). Generative model: token error probability 0.15 (LAHAJA paper: IndicConformer-family WER 14–19 %), speaker SD 0.5 and L1 SD 0.3 on the logit; within an erroneous token each phone is wrong with probability 0.30, with token SD 0.5, word SD 0.3, speaker SD 0.3 and L1 SD 0.2 intercepts (the last three added by W2 so that every fitted variance exists); L1 slope SD 0.3 on T; an extra log-OR on target phones of lacking L1s. SCHWA_FINAL: P(y = 1 | erroneous token) = 0.10 with word SD 0.5, speaker SD 0.3, L1 SD 0.2. The P1/s1 model of the first revision is fitted (s1 without the nph × L term added in R2-2; the code was not changed for the rerun, as the rule requires) with the §5.5 order, except: nAGQ = 0 (PIRLS only; a full fit took 200 s with nAGQ = 0 and 459 s with nAGQ = 1 on one SIB_SH data set); `isSingular` (lme4 default tolerance) and lme4 convergence messages instead of `allFit`; the LRT p is kept at level 5 (the registered test uses p_perm there); the standardisation-pair exclusion is approximated (2,464 non-native tokens dropped). Power = share of simulations with one-sided LRT p < 0.05 / 6 (K₀ = 6 candidates); failed fits count as non-significant. Seeds 2026·1000 + chunk·100 + sim (OR = 2: chunks 0–19; OR = 1: chunks 50–59).

**Results** (`prereg/power.csv`; simulation code `power_p1.R` at `871fc70`; SCHWA_FINAL rerun with the same code after the Odia recoding, inputs at `67a762b`; 200 simulations at OR = 2 and 100 at OR = 1 per contrast):

| Contrast | Rows per simulation (median) | T rows of lacking L1s | Power at OR = 2 | Rejection at OR = 1 (α/6) | Rejection at OR = 1 (α = 0.05) | Fits ending at level 4 / 5 (OR = 2) | Status |
|---|---|---|---|---|---|---|---|
| CORONAL_NE | 28,546 | 681 | 0.64 | 0.01 | 0.04 | 102 / 1 of 200 | **confirmatory** (L1-confounded) |
| BREATHY | 24,236 | 172 | 0.56 | 0.01 | 0.08 | 83 / 56 | **confirmatory** |
| VLEN | 14,083 | 2,128 | 0.92 | 0.02 | 0.08 | 103 / 6 | **confirmatory** |
| SCHWA_FINAL (rerun, Odia tie) | 6,668 | 540 | 0.475 | 0.01 | 0.04 | – / 43 | exploratory (power < 0.5) |
| SIB_SH | 25,880 | 134 | 0.495 | 0.02 | 0.04 | 70 / 75 | exploratory (power < 0.5) |
| FLAP | 24,733 | 77 | 0.285 | 0.00 | 0.02 | 51 / 110 | exploratory (power < 0.5) |
| SCHWA_FINAL (round 1, Odia lack; superseded) | 7,426 | 734 | 0.56 | 0.01 | 0.05 | – / 43 | — |

Levels: "level 4" = no T slope by speaker; "level 5" = no T slope by L1 (§5.5 step 4). s1 has no word step, so for SCHWA_FINAL the simulation's fourth model is already "no T slope by L1" and is shown as level 5 (R2-4). Failed fits (2–17 %) count as non-significant. Reading:

- **K = 3** confirmatory contrasts: CORONAL_NE, BREATHY, VLEN. SIB_SH (0.495, Monte Carlo SE 0.035) and SCHWA_FINAL (0.475) miss the pre-set 0.5 by a small margin and are exploratory by the unchanged rule; FLAP has too few target rows (77).
- **Gate = 2 of 3** (⌈K/2⌉). If all three effects are OR = 2 (each conservatively tested at 0.05/6 instead of the Holm thresholds for K = 3), P(≥ 2 supported) = 0.80 under independence (0.64·0.56 + 0.64·0.92 + 0.56·0.92 − 2·0.64·0.56·0.92). Under the null, Holm bounds the probability of any support at 0.05, and the observed per-contrast rejection rates (0.01–0.02) give P(≥ 2) < 0.001. The extra condition on CORONAL_NE (specific, §5.6) lowers this power somewhat; it is not simulated.
- Weak points (stated, not "fixed" by rerunning): the cutoff is applied to Monte Carlo estimates (BREATHY 0.56 vs SIB_SH 0.495 differ by about one SE of the difference); the simulated test differs from the registered one (nAGQ, `allFit`, LRT at level 5). The screen is outcome-blind, so the Holm family keeps its family-wise error rate.
- Type I error: at α/6 the null rejection rate is 0–2 % (nominal 0.8 %; Monte Carlo SE ≈ 0.9 pp); at α = 0.05 it is 2–8 % (SE ≈ 2.2 pp; BREATHY and VLEN 8 %). The LRT with this random-effects structure may be mildly anti-conservative; this is one reason "robust" also needs p_perm < 0.05.
- In 40–80 % of simulations the fit was singular and the §5.5 order removed the T slope by speaker or by L1. Where the L1 slope is removed, the registered test is p_perm (§5.2); for BREATHY this happened in 56 of 196 fitted simulations.
- **What was seen before `871fc70`** (R2-1, R2-4). Before `871fc70` ("tune the power simulation") W2 saw: (a) the output of two timing jobs that produced no estimates (speaker ids were read as 64-bit integers, so every simulated data set had 0 rows); (b) the progress log of one timing job for CORONAL_NE, which showed a singular-fit message and no result (the job was cancelled); (c) one diagnostic fit on one simulated SIB_SH data set at OR = 2: fit time 200 s (nAGQ = 0) for the full model, a singular fit, and β3 estimates 0.72 (full model) and 0.565 (intercepts-only model). No rejection share, power estimate or p-value distribution was seen before `871fc70`. The changes in `871fc70` (phone-level word/speaker/L1 intercepts in the generative model; nAGQ = 0) follow from (c): the singular fits and the run time. The Laplace timing of the same diagnostic data set (459 s; β3 0.766) was seen after `871fc70`.

## 7. H2: distance vs family vs region

- Unit: the 18 non-native L1s. Outcome y_l = log of the L1's corpus-level error rate: (Σ `err_phone` over eligible reference tokens + insertions) / (eligible reference tokens), primary system; insertions = hypothesis insertion records (`err_phone = 1`) in utterances that pass §9 (R2-5). Weight: number of eligible tokens.
- **d = mean graded L over the 6 candidate contrasts** (CORONAL_NE, BREATHY, SIB_SH, FLAP, VLEN, SCHWA_FINAL), fixed before the power screen. Inventory ties count 0.5. A literature cell marked "none read" in `schwa_coding.csv` is missing: d is then the mean over the coded contrasts. Column `d_contrast_graded_candidates` in `prereg/distances.csv` (R2-3).
- family = Indo-Aryan / Dravidian / Sino-Tibetan; region = the zone with the most speakers of the L1 (no ties occur): North (JK, HP, PB, HR, DL, UK, UP, RJ, CH), Central (MP, CG), East (BR, JH, WB, OD), Northeast (AS, AR, MN, ML, MZ, NL, SK, TR), West (GJ, MH, GA, DNHDD), South (KA, KL, TN, AP, TS, PY). Controls in every model: read share, mean logf of the L1's reference tokens, English share.
- Models (weighted least squares on 18 points): M0: y ~ controls; M_D: + d; M_F: + family; M_R: + region.
- Primary criterion: leave-one-L1-out RMSE (18 folds; an L1 whose family or region level is absent from the training fold is predicted by M0). Secondary: AICc.
- **H2 supported** iff the slope of d is > 0 with a 95 % CI (t with the residual df) that excludes 0, **and** LOLO RMSE(M_D) < LOLO RMSE(M_F) and < LOLO RMSE(M_R). Otherwise failed.
- Robustness: without Bodo (d = 1.00, far from the next L1); Spearman ρ between d and the L1 error rate; speaker-level LMM `lmer(y_s ~ d + read_share + age_group + gender + (1 | L1), REML = FALSE)` with LRT for d; without Urdu; `d_contrast_graded_tested` (K = 3 contrasts); `d_jaccard_inventory` and `d_feature_hindi_to_l1`; mechanical d; Hindi-L1 speakers added with a `native` indicator in every model.
- Directional predictions (d, highest first): Bodo 1.00 > Assamese 0.61 > Tamil, Konkani 0.50 > Odia 0.42 > Maithili 0.40 > Kashmiri, Marathi 0.33 > Gujarati 0.30 > Nepali 0.29 > Kannada 0.25 > Bengali 0.23 > Malayalam 0.21 > Telugu 0.20 > Punjabi, Sindhi, Dogri 0.17 > Urdu 0.00. Directional claims: the d slope is positive; Tamil is predicted above Kannada, Malayalam and Telugu. The proposal's "explains the Kannada and Malayalam result" is not a test (F-m5).

## 8. H3: gender agreement (exploratory, automatic; amendment 01)

- Groups: G′ = L1s without arbitrary grammatical gender on inanimate nouns: Assamese, Bengali, Odia, Bodo (no gender) and Tamil, Telugu, Kannada, Malayalam (semantic gender only). Nepali and Maithili join G′ only if a cited grammar (page) shows no agreement for inanimate nouns; W2 read none before the tag, so they stay in the comparison group. Comparison: the other non-native L1s. Secondary: three levels (none / semantic / grammatical), ordinal (F-M10).
- Sites: words of the `verbatim` reference (tags removed, then `normalize_orthographic(·, nukta="keep", digits="words")`) in this closed list (masc. -ā / masc. obl. or pl. -e / fem. -ī): मेरा मेरे मेरी, तेरा तेरे तेरी, हमारा हमारे हमारी, तुम्हारा तुम्हारे तुम्हारी, अपना अपने अपनी, उसका उसके उसकी, इसका इसके इसकी, उनका उनके उनकी, इनका इनके इनकी, किसका किसके किसकी, का के की, था थे थी, रहा रहे रही, गया गए गई (गये गयी), हुआ हुए हुई, सकता सकते सकती, वाला वाले वाली, लगा लगे लगी. The gender counterpart of an -ā/-e form is the -ī form; of an -ī form, the -ā and -e forms.
- Sites (amendment 01): every site of every speaker; no sample and no pilot. Hindi-L1 speakers are a baseline group. Code: `salproj.analysis.h3` (`python -m salproj.analysis h3-tables`).
- No human judgement (amendment 01). Nobody labels a site as standard or non-standard.
- Sources: the `text` reference and the hypotheses of the four ASR systems. Each is normalised with `normalize_orthographic(·, nukta="keep", digits="words")` and aligned to the normalised `verbatim` words (tags removed) with `align` defaults. The word aligned to the site (op C or S) is classed as `same` (the site form), `counterpart` (its gender counterpart), `other` (another word) or `deleted` (op D or no aligned word).
- Reported (exploratory, no success criterion): the share of each class with a 95 % CI (Wilson) per source × L1 group (G′ none, G′ semantic, grammatical, Hindi-L1) and per source × L1. Exploratory model: `glmer(counterpart ~ G * system + (1 | speaker) + (1 | form), family = binomial)` with system = `whisper-large-v3` vs `indicconformer-600m-ctc`, non-native speakers; estimates with 95 % CI, no test decides anything. Also reported: the counterpart rate at non-agreement word-final aː/iː sites (acoustic baseline).
- Limitation: whether a site form is standard Hindi is not judged. The `verbatim` form is taken as what the speaker said, but LAHAJA's transcribers may have normalised non-standard agreement in `verbatim`, and more so in `text`. A counterpart in an ASR output is a change of form, not proven repair. The `text` counterpart rate measures transcriber normalisation, not speaker production.
- H3 is not in the Holm family of H1.

## 9. Exclusions (fixed now; counts reported)

- Utterances (per ASR system): empty hypothesis, or more than 3 × the reference word count.
- Reference tokens: a non-Devanagari character after normalisation; `g2p_word(w, strict=True)` raises; or its flags include `code_mixed`, `latin_lexicon`, `latin_rules`, `numeral` or `mixed_script` (with strict G2P, `malformed` cannot occur) (W3 M8).
- **Standardisation pairs (F-M11).** A `text` token is excluded if it aligns (after `normalize_orthographic(nukta="strip_all", digits="words")` on both sides, `salproj.align.align` defaults) with a `verbatim` word such that the pair is in `prereg/standardisation_pairs.csv`. W2 built that list before the tag from the pooled `text` → `verbatim` table (`prereg/text_verbatim_pairs.csv`, no L1 information): colloquial or lexical variants only. Pairs of a predicted type (nasal loss such as हैं/है, an added final vowel such as कर्नाटक/कर्नाटका, sibilant, aspiration, vowel length, flap) are not listed; those tokens stay. The list has 41 pairs covering 2,821 of 100,127 `text` tokens in the pooled table (2.8 %; all speakers; वह/वो 1,106, यह/ये 594, पर/पे 426, कर/के 189, बहुत/बहोत 103, छः/छे 102, न/ना 89). R6 uses `verbatim` as the reference.
- Tokens with `hyp_malformed` or `hyp_latin`: the token keeps its `err_phone`; it is excluded from phone-level rows (P1, O1, D1, SCHWA_FINAL). Counts per system reported pooled; per L1 only after the tag.
- Phone rows with an ambiguous co-optimal alignment, SCHWA_FINAL rows with `schwa_final_outcome = None`, D1 rows with `hyp = None`: dropped and counted.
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
| Recording quality | speaker intercepts and slopes; no SNR measure (removed, §5.1) |
| Region-specific words, named entities | R11; P1 is within-token |
| Standardised reference (5.3 % of `text` tokens differ from `verbatim`) | standardisation-pair exclusion (§9); R6 |
| Orthographic noise | `err_phone`; R7 |
| Alignment bias towards predicted pairs | unit-cost co-optimal phone status, ambiguous rows dropped; R12 |
| Filler vowels next to a split word | outcome view never reattaches single-vowel words; R14, R15 |
| G2P errors | held-out word accuracy 93.4 %; the G2P also runs on hypothesis words, so errors are not independent of L_s (P-B1); the within-token design limits the effect |
| Inventory source, variety, ties | §4 status and overrides; R4, R5; Odia SCHWA_FINAL tie for the western Odisha speakers; Dhaka/Pakistani and duplicate-source checks in `docs/phonology.md` |

## 11. Sample size caveat

- 3 (Urdu) to 12 (Telugu) speakers per L1. L_s is constant within an L1, so the effective number of independent units for the L_s effects is the number of L1s with status lack or have (16–18 for the confirmatory contrasts), not the number of speakers. Pooling all speakers whose L1 lacks c into L_s = 1 gives 12–51 speakers per lacking group.
- CORONAL_NE: 2 L1s, 12 speakers, one state. Its L1 permutation test cannot reach p < 0.0065.
- The power simulation (§6.3) assumes the effect size and variance components stated there; real power may be lower. A non-significant contrast is not evidence of no transfer; effect sizes and CIs are reported for every contrast.

## 12. Exploratory analyses (no confirmatory claims)

- SCHWA_FINAL (s1, §5.2.1), SIB_SH and FLAP (P1), with the same reporting as the confirmatory contrasts.
- Loan contrasts Z and F (English-glossed tokens excluded; targets from the un-stripped reference; scored only for systems whose pooled hypothesis nukta count is ≥ 0.5 × the pooled reference count, computed once); NASAL_LEX; SIB_S (Bengali s → ʃ); ASP (Tamil); VOICING; V_B; Assamese s → x.
- Per-L1 β3 estimates (atlas), including DENT_RETRO and AFFRIC separately.
- H3 (§8), exploratory since amendment 01.
- Automatic phone check (amendment 01; protocol `docs/acoustic_check.md`): on 300 stratified error tokens of the confirmatory contrasts plus 30 fillers, a pretrained phone recogniser (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`; Allosaurus as sensitivity) with forced alignment, and automatic acoustic measures (BREATHY: release interval and H1–H2; CORONAL_NE: F3 lowering, VOT, affricate closure; VLEN: vowel duration and F1/F2). Category shares and measure distributions per contrast and L group. Validation and robustness only; no human labels and no κ.
- O3 decomposition from `salproj.tagger` with `predicted_pairs=frozenset()` (primary for every statement about level shares and how much of an L1 group's WER gap each level explains). The default run (predicted pairs exempt from the edit cap) is sensitivity: with it, the predicted error types become "phonological" more easily, and L_s = 1 speakers are expected to make them, so a larger phonological share would partly restate H1.

## 13. Review findings → resolution

Round 1:

| ID | Resolution |
|---|---|
| F-B1 | (1 + T \| speaker) + (1 + T \| L1) in every primary model; LRT; L1 permutation with its minimum p (§4); CORONAL_NE merge; §5.5 order |
| F-B2 | primary test at phone level within erroneous tokens (P1, O1); W1 secondary with controls |
| F-B3 | SIB_SH (ʃ only), SCHWA_FINAL, VLEN non-final, NASAL exploratory (NASAL_LEX) |
| F-B4 | FLAP by phone availability (PHOIBLE allophones) plus 4 page-cited overrides; Gujarati and Marathi VLEN → lack (page-cited) |
| F-M1 | ternary status; ties excluded; both resolutions in R4/R5 |
| F-M2 | `ç` counted as ʃ (code and check); wrong statements removed from `docs/phonology.md` |
| F-M3 | Z, F exploratory |
| F-M4 | O1 omnibus for H1; gate on power-screened contrasts (§6.3) |
| F-M5 | non-native speakers only; Hindi-L1 baseline; Urdu flagged; R13 |
| F-M6 | scen in every model; R3 extempore; MMS for "robust" |
| F-M7 | belt, age, gender (W1); R11; L1 random slope and permutation; SNR removed (no implementation) |
| F-M8 | H2 on 18 L1s, L1-level outcome, LOLO primary, AICc secondary |
| F-M9 | §5.7 fixed choices; frequency counts committed; software versions |
| F-M10 | H3 rewritten (G′, (1 \| L1), (1 \| form), system contrast for H3b) |
| F-M11 | standardisation-pair exclusion; R6 |
| F-m1 … F-m5 | theory wording; page citations; Telugu, Konkani, Maithili codings; `old_rule` in R5; directional H2 predictions |

Round 2 (`reviews/prereg_review_round2.md`):

| ID | Resolution |
|---|---|
| R2-1 | Odia SCHWA_FINAL tie (Guru, Nayak & Sanyal 2025: 185–187, read by W2); SCHWA_FINAL power rerun on Ada with unchanged code: 0.475 → exploratory; K = 3, gate 2 of 3; §6.3 states what was seen before `871fc70` |
| R2-2 | outcome view `no_single_vowel` (W3 `e538e57`); op = S rows; SCHWA_FINAL y from `schwa_final_outcome` / `coopt_final_epenthesis` (W3 `ee528a6`); nph × L in s1; R14, R15 |
| R2-3 | d over the 6 candidates, "none read" missing; robustness without Bodo and Spearman ρ; directional predictions recomputed |
| R2-4 | §6.3 level labels; permutation enumeration up to 50,000; s1 skips step (2) |
| R2-5 | p_perm formula and its use in Holm at level 5; nAGQ = 1; `isSingular` tol 1e-4; null-model fitting; LRT max(0, ·); `prereg/word_freq.csv`; eng; acc on confirmatory contrasts; snr removed; H2 region and insertions; H3 normalisation and sampler; decode sha256 placeholders (W1); W3 M3–M8 |
| R2-6 | CORONAL_NE counts toward the gate only if specific; `lack_flap` ignores [ɽ̃] and the allophone asymmetry is stated; O1 drops rows of non-confirmatory candidate targets that the L1 lacks |

## 14. Deviations

Any change after `prereg-v1` is listed here with date, reason and effect.

- 2026-10-20, amendment 01 (`prereg/amendment-01.md`): zero-labelling design. Reason: no human annotation resources. Effect: H3 sites are all sites, unlabelled, and H3 is exploratory (§2, §8); the listening check becomes an automatic phone check (§12). H1, H2, the gate and the Holm family do not change. No decode or error statistic existed when it was made.

## References

Full list in `docs/phonology.md`. Core: Lado (1957); Flege (1987; 1995); Flege & Bohn (2021); Best & Tyler (2007); Ohala (1983; 1994); Moran & McCloy (2019, PHOIBLE 2.0); Ghai (1980); Grierson (1903; 1905; 1906); Guru, Nayak & Sanyal (2025); Bates et al. (2015, lme4); Barr et al. (2013); Clark (1973); Holm (1979); Javed et al. (2024, LAHAJA).
