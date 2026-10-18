# Proposed changes to the pre-registration (before `prereg-v1`)

Companion to `reviews/prereg_review.md` (finding IDs F-…; pipeline IDs P-… from `reviews/pipeline_review.md`). Each block below is replacement text for `prereg/preregistration.md` unless it names another file. Owners: W2 (L_s coding, contrasts), W3 (phone-level extraction), W4 (models, power simulation). Everything here uses inventories, references and metadata only, so all of it can be done before the tag.

Pipeline state: written against `921e26a`. It uses the pipeline changes in `f8b2123`..`921e26a`: `err_phone` as the primary e_t (§5.1), unit phone cost for outcomes (§5.1), ष → ʃ (§3), the prediction-free tagger as primary for O3 (§12b), held-out G2P accuracy 93.4 % (§10, §11).

Decisions left to the lead are listed in §13.

## 1. Replace §1 (Data and systems), last bullet

> - ASR systems (W1, greedy, no external LM): `indicconformer-600m-ctc` @ `2a77d305` (**primary for H1 and H2**), `indicconformer-600m-rnnt`, `whisper-large-v3` @ `06f233fe`, `mms-1b-all` @ `3d33597e` (replications, §6). The primary system's training data are not documented; its tokenizer is the IndicVoices tokenizer, and LAHAJA's read sentences and extempore questions come from IndicVoices (Javed et al. 2024). Therefore every model includes scenario, R3 is extempore-only, and a contrast is "robust" only if β3 > 0 also for `mms-1b-all` (§6).
> - Speakers for H1 and H2: the 122 non-native speakers (18 L1s). The 10 Hindi-L1 speakers give a native baseline (§5.7); they are not in the L_s = 0 group.

## 2. Replace §2 (Hypotheses)

> - **H1 (transfer).** When an ASR error falls inside a word, it falls on a Hindi phone that the speaker's L1 lacks (as coded in §4) more often than expected from the phone, its position and the speaker's L1. Test: the omnibus model O1 (§5.3). H1 is supported iff β_X > 0 with one-sided LRT p < 0.05 **and** profile-permutation p < 0.05.
> - **H1 per contrast (atlas and decision gate).** For each confirmatory contrast c (§3), model P1 (§5.2). Contrast c is supported iff β3 > 0 with Holm-adjusted one-sided LRT p < 0.05 over the K confirmatory contrasts. Gate: transfer-rule augmentation iff at least ⌈K/2⌉ contrasts are supported.
> - **H2 (distance).** Across the 18 non-native L1s, L1–Hindi phonological distance d predicts L1 error rate better than language family or region (§7).
> - **H3 (gender agreement).** Speakers whose L1 has no arbitrary grammatical gender on inanimate nouns produce more non-standard Hindi agreement (H3a); ASR systems with a stronger language model change a larger share of non-standard forms to their standard counterpart (H3b) (§8).

## 3. Replace §3 (Contrasts) table and confirmatory rule

> | ID | Hindi targets (T = 1) | Comparison phones (T = 0) | Predicted substitution (L_s = 1) | Status |
> |---|---|---|---|---|
> | CORONAL_NE | t̪ t̪ʰ d̪ d̪ʱ ʈ ʈʰ ɖ ɖʱ tʃ tʃʰ dʒ dʒʱ | other consonants except s z ʃ | dental and retroflex → one alveolar series; tʃ → s, dʒ → z | confirmatory (2 L1s; flagged "L1-confounded") |
> | BREATHY | bʱ d̪ʱ ɖʱ dʒʱ ɡʱ | other consonants except b d̪ ɖ dʒ ɡ | Cʱ → C; Dogri, Punjabi: C + tone, initial devoicing | confirmatory |
> | SIB_SH | ʃ (ष is ʃ in the G2P) | other consonants except s | ʃ → s (Assamese, Nepali, Odia); one category for s, ʃ (Bodo); ʃ ~ tʃ (Tamil) | confirmatory |
> | FLAP | ɽ ɽʱ | other consonants except ɖ ɖʱ r | ɽ → ɖ or r | confirmatory iff ≥ 2 L1s lack [ɽ] after recoding (§4) |
> | VLEN | ɪ iː ʊ uː ɪ̃ ĩː ʊ̃ ũː, not word-final | other vowels | ɪ, iː → i; ʊ, uː → u | confirmatory |
> | SCHWA_FINAL | word whose surface form ends in an obstruent after a deleted final schwa | vowel-final words | final vowel added, or the word is split | confirmatory (L_s from `schwa_coding.csv`) |
> | Z, F | z; f | — | z → dʒ; f → pʰ or pʰ → f | exploratory (loan contrasts, §12) |
> | NASAL_LEX | lexical nasal vowels; no है/हैं, no inflectional -ें -ों -ीं -एँ | — | Ṽ → V or VN | exploratory |
> | SIB_S | s | — | s → ʃ (Bengali) | exploratory (1 L1) |
> | ASP, VOICING, V_B | as before | — | as before | exploratory |
>
> Confirmatory rule (fixed now): after ties are removed (§4), ≥ 2 non-native L1s lack c, ≥ 3 non-native L1s have c, ≥ 10 speakers lack c, and the simulated power of P1 at OR = 2 is ≥ 0.5 (§6.3). K is the number of contrasts that pass; it is written into this section before the tag and does not change after it. A confirmatory contrast whose model cannot be fitted (§5.6) counts as not supported.
>
> Theory: contrastive analysis (Lado 1957) gives the candidate. Each L_s = 1 cell is a candidate single-category assimilation (PAM-L2, Best & Tyler 2007) inferred from the inventory. L_s is a proxy: it ignores L2 input and proficiency (SLM-r, Flege & Bohn 2021), and it ignores allophony except where §4 codes it. SLM (Flege 1987) predicts that experienced L2 users learn "new" sounds better than "similar" ones; this is one reason Z and F are exploratory.

Change `src/salproj/phonology.py` `CONTRASTS` accordingly (keep the old IDs as exploratory entries so the atlas can report them):
- `CORONAL_NE`: union of DENT_RETRO and AFFRIC targets; L_s = 1 iff the L1 lacks DENT_RETRO or AFFRIC (both are asm, brx).
- `SIB_SH`: `targets=("ʃ", "ʂ")`, `partners=("s",)`.
- `VLEN`: a `positions` rule that drops the last phone of the word.
- `SCHWA_FINAL`: `c_w` = 1 iff the surface phones end in an obstruent and `g2p_word(w, underlying=True)` has one more final ə.
- `NASAL_LEX`: target nasal vowels not in an inflectional suffix list (`-ें -ों -ीं -एँ`, हैं) and not in है.
- Add `target_positions(phones, flags, contrast_id) -> list[int]` (indices of target phones) for P1.

## 4. Replace §4 (L_s)

> - Status per L1 × contrast: **lack** iff graded L > 0.5; **have** iff graded L < 0.5; **tie** iff graded L = 0.5. Tie cells are excluded from that contrast's primary models (neither group). R4 and R5 use both tie resolutions.
> - Graded L = mean lack over the L1's inventories, after these fixes: (a) a voiceless fricative written `ç` (RA and SPA spelling of श) counts as the palatal sibilant; (b) FLAP is coded by phone availability: an inventory has FLAP if it lists ɽ as a phoneme **or** as an allophone (PHOIBLE `Allophones`), or if a cited description gives post-vocalic [ɽ] for /ɖ/ or /ʈ/.
> - Literature adjudication: every cell in `prereg/overrides.csv` has a reason and a citation **with page**. Overrides are made before the tag, blind to ASR output. R5 reports the purely mechanical coding.
> - SCHWA_FINAL: from `prereg/schwa_coding.csv`; graded 0.5 = uncertain = tie.
> - Hindi-L1 speakers are not coded; they are the native baseline (§5.7).

Rows to add to `prereg/overrides.csv` (W2 fills `value` and the page after reading the source; the expected value is given):

| lang | contrast | field | expected value | reason | citation to check |
|---|---|---|---|---|---|
| ory | FLAP | graded | 0 | /ɖ ɖʱ/ → [ɽ ɽʱ] after vowels, as in Hindi | Ray 2003 (Oriya, in Cardona & Jain), page |
| npi | FLAP | graded | 0 | /ɖ/ → [ɽ] after vowels; PHOIBLE 2204 allophones | Khatiwada 2009, JIPA 39(3), page |
| kas | FLAP | graded | 0 | PHOIBLE 174 allophones of /ɖ/ include ɽ | Kelkar & Trisal 1964, page |
| tel | FLAP | graded | 0 | PHOIBLE 8 /ɖ/ → [ɖ ɽ] | Krishnamurti 1998 or Lisker 1963, page |
| tam | FLAP | graded | 0 or 0.5 | PHOIBLE 1058 /ʈ/ → [ʈ ɖ ɽ] | Keane 2004, JIPA 34(1), page |
| kan, mal, mar, gom | FLAP | graded | check | does /ɖ/ flap after vowels? | Sridhar 1990; Asher & Kumari 1997; Pandharipande 1997; Miranda 2003 (Konkani, in Cardona & Jain) |
| guj | VLEN | graded | 1 | no vowel length contrast | Cardona & Suthar 2003; Mistry 1997, page |
| mar | VLEN | graded | 1 | length is orthographic only | Pandharipande 1997, page |
| mai | SIB | graded | check (1 if ś ṣ → s) | sibilants in speech | Yadav 1996, page |
| urd | SIB | graded | 0 | RA 1797 omits /s/; Urdu has s and ʃ | Kaye 1997, page; Schmidt 1999 |
| tam, brx | SIB | substitution | ʃ ~ tʃ (Tamil); one category s/ʃ (Bodo) | allophones in PHOIBLE 1058, 1197 | Keane 2004; Bhattacharya 1977, page |

Changes to `prereg/schwa_coding.csv`: add pages for every row; `tel` graded 0.75 (final m, n occur; check Krishnamurti & Gwynn 1985); `gom` and `mai` graded 0.5 (tie, excluded).

Changes to code and generated files:
- `phonology._sibilants` and `phonology.coarse`: treat `ç` (voiceless fricative) as ʃ.
- `phonology.load_inventories`: also parse the `Allophones` column into a per-inventory allophone set; `lack_flap` uses phonemes ∪ allophones.
- `phonology.binary` → `status()` returning `lack`/`have`/`tie`; `predictions.csv` gets a `status` column; `lacks_contrast` is 1, 0 or empty.
- `testable_contrasts` implements the §3 rule; `groups.csv` adds `n_l1_tie`, `n_speakers_tie`.
- New `prereg/substitutions.csv`: L1 × contrast → set of predicted hypothesis phones (for D1, §5.5).
- `check_phonology.py`: assert that `ç` counts as a sibilant and that Hindi has status `have` for every contrast.
- `docs/phonology.md`: delete "RA Hindi 1728 has no /ʃ/" and "RA and SPA write it s"; add the Dhaka/Pakistani-source and duplicate-source checks (no binary flip).
- Regenerate all `prereg/*.csv` and `distances.csv` (d changes).

## 5. Replace §5 (H1: variables, model, test)

### 5.1 Common definitions

> - Text: reference `text` and hypothesis, both `normalize_orthographic(·, nukta="keep", digits="words")` with the default rule set of `salproj.normalize` at the tag. Word alignment: `salproj.align.align(ref, hyp, max_span=4, cost="feature", nukta="keep")` at the tag.
> - Eligible token: a reference word that passes §9.
> - Token error e_t = `err_phone` of `align` (P-B16): 1 iff the phones of the aligned hypothesis differ from the reference phones (`nukta="keep"`, so z/dʒ and f/pʰ still differ); D is 1; SPLIT/MERGE that differ only in word boundaries are 0. Spelling-only variants are not recognition errors. Known cost: true homophones (जाति/जाती) count as correct. `err_string` (op ≠ C) is robustness R7.
> - Phone-level outcome: the reference phones (surface G2P) and the hypothesis phones of each erroneous token are aligned with **unit cost** (`cost="unit"`). y_tj = 1 iff reference phone j is substituted or deleted in **every** co-optimal unit-cost alignment; y_tj = 0 iff it is matched to an identical phone in every co-optimal alignment; otherwise the row is dropped and counted (P-B4). W3 adds `coopt_phone_status(ref, hyp) -> list[0 | 1 | None]`.
> - pos_tj: initial, medial or final phone of the word. mclass_j: stop, affricate, fricative, nasal, liquid, glide (consonant contrasts only).
> - Covariates: nph = number of surface phones of the reference word; logf = log(1 + count) of the normalised word in the frequency source fixed in `prereg/frequency_source.txt` (file name and sha256 recorded before the tag); eng = the word has an English gloss in `normalized`; scen = Read/Extempore; rate = speaking rate (G2P vowels / audio duration, pauses included); age_group, gender; belt = speaker's state is in UP, MP, BR, JH, RJ, HR, DL, CG, UK, HP or CH; snr = mean WADA-SNR of the utterance (computed from audio before the tag). Continuous covariates are z-scored over the analysed rows.

### 5.2 P1: per-contrast phone-level model (primary for the atlas and the gate)

> Rows: one per reference phone j of an eligible token t with `err_phone = 1` and op ∈ {S, SPLIT, MERGE}, said by a non-native speaker whose L1 has status lack or have for c; no hypothesis word of t is malformed or in Latin script; phone j is a target of c or a comparison phone of c (§3).
>
> ```r
> p1 <- glmer(y ~ T * L + pos * L + mclass + (1 | token) + (1 + T | speaker) + (1 + T | L1),
>             data = d, family = binomial,
>             control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
> p0 <- update(p1, . ~ . - T:L)
> ```
>
> (VLEN: no `mclass`.) β3 = coefficient of `T:L`. Test: LRT of p1 vs p0; one-sided p = p_LRT / 2 if β3 > 0, else 1 − p_LRT / 2. Holm over the K confirmatory contrasts, family-wise α = 0.05. Report exp(β3) with a 95 % profile CI, and the model-implied probabilities for the four T × L cells.
>
> L1 permutation p (required for "robust"): fit `glmer(y ~ T * L1 + pos + mclass + (1 | token) + (1 + T | speaker))`; b_l = T slope of L1 l; S = mean of b_l over lacking L1s − mean over having L1s. Recompute S for every assignment of the lack label to the same number of L1s among the L1s with status lack or have (all assignments if ≤ 10,000, else 10,000 random ones, seed 2026). p_perm = share of assignments with S ≥ S_obs (the observed one included).
>
> Within a token, word length, frequency, loan status, context and the speaker's overall error rate are constant. β3 > 0 says that, for L_s = 1 speakers, errors fall on target phones more than for L_s = 0 speakers, at matched position and manner class.

#### 5.2.3 P1 for SCHWA_FINAL

> Rows: eligible tokens with `err_phone = 1` and op ∈ {S, SPLIT}, non-native speakers, L1 status lack or have; T = 1 if the surface form ends in an obstruent after a deleted final schwa, T = 0 if it ends in a vowel. y = 1 iff the token is a SPLIT, or the unit-cost alignment has a vowel inserted after the last reference phone, or the hypothesis phones equal the reference's `underlying=True` form.
>
> ```r
> s1 <- glmer(y ~ T * L + nph + logf + scen + (1 | word) + (1 + T | speaker) + (1 + T | L1),
>             family = binomial, ...)
> ```
>
> Test of `T:L` as in §5.2; enters the Holm family.

### 5.3 O1: omnibus model for H1

> Rows: all phones (consonants and vowels) of the P1 tokens (non-native speakers). X_tj = 1 iff phone j is a target of a confirmatory contrast whose status is lack for the speaker's L1. Rows where phone j is a target of a contrast with status tie for that L1 are dropped. SCHWA_FINAL is not in O1.
>
> ```r
> o1 <- glmer(y ~ X + phone + pos + (1 | token) + (1 | speaker) + (1 | L1) + (1 | phone:L1),
>             family = binomial, ...)
> o0 <- update(o1, . ~ . - X)
> ```
>
> `(1 | phone:L1)` absorbs any phone × L1 deviation; β_X asks whether the predicted cells deviate more than the other cells. Test: LRT o1 vs o0, one-sided. Profile permutation: fit o0 once; S = mean BLUP of `phone:L1` over cells with X = 1 − mean over the other cells (cells weighted equally); permute the L1 → lack-profile mapping over the 18 L1s (10,000 permutations, seed 2026); p_perm = share with S ≥ S_obs.

### 5.4 W1: word-level model (secondary; the proposal's Eq. 1 with controls)

> Rows: eligible tokens of non-native speakers with L1 status lack or have for c. C = 1 iff the word has a target of c (SCHWA_FINAL: T of §5.2.3). acc = logit of the speaker's `err_phone` rate on tokens with no target of any contrast whose status is lack for the speaker's L1.
>
> ```r
> w1 <- glmer(e ~ C * L + nph * L + logf * L + eng * L + scen * L + C * acc
>               + rate + age_group + gender + belt + snr
>               + (1 + C + nph || speaker) + (1 + C | L1) + (1 + L | word),
>             family = binomial, ...)
> ```
>
> Report β3 (`C:L`) with a 95 % CI. W1 does not enter the success count.

### 5.5 Specificity, placebo, direction (reported for every confirmatory contrast)

> - S1 specificity matrix: for target set c and lack assignment c′ (every confirmatory c′), compute S(c, c′) from the P1 L1-slope model of c. Transfer predicts S(c, c) > median over c′ ≠ c of S(c, c′). A supported contrast is "specific" if this holds.
> - Placebo targets {k, m} (lacking in no L1): P1 with each confirmatory lack assignment; β3 is expected near 0. Reported.
> - D1 direction: among target-phone rows with a substitution, z = 1 iff the hypothesis phone is in the predicted set for the speaker's L1 (`prereg/substitutions.csv`; L_s = 0 speakers: union of the predicted sets). `glmer(z ~ L + pos + (1 | speaker) + (1 | L1))`. Report the odds ratio with 95 % CI.

### 5.6 Fitting and simplification (all models)

> bobyqa, maxfun 2e5. If the fit is singular or does not converge (max |gradient| > 0.002 after `allFit`, best log-likelihood among converged optimizers), simplify in this order and stop at the first model that fits: (1) remove random-effect correlations (`||`); (2) remove the `L | word` slope (W1); (3) remove the T (C) slope by speaker; (4) remove the T (C) slope by L1 — then β3 is tested by p_perm only. If no model fits, the contrast counts as not supported. The final structure is reported for every model. Software: R and lme4 versions recorded in `envs/` before the tag.

### 5.7 Native baseline

> The same P1 rows for the 10 Hindi-L1 speakers give the native T effect per contrast (reported with CI; not tested). For Z and F the exploratory β3 is reported against L_s = 0 non-natives and, separately, against Hindi-L1 speakers.

## 6. Replace §6 (Success, failure, robustness)

### 6.1 Outcomes

> - H1 supported / failed: §2 (O1).
> - Contrast c supported: §2 (P1, Holm). Not supported: any other result. Contrary: β3 < 0 with the two-sided 95 % CI below 0.
> - Contrast c **robust**: supported, and p_perm < 0.05, and β3 > 0 for `mms-1b-all`, and β3 > 0 in R1–R6 and in R9 for every left-out L1. Contrast c **specific**: §5.5.
> - CORONAL_NE rests on 2 L1s from one state. It is reported as "L1-confounded" whatever the result, and it is called robust only if also specific.

### 6.2 Robustness models (do not change the success count)

> | ID | Change |
> |---|---|
> | R1 | W1 (word level) |
> | R2 | Hindi-L1 speakers added to the L_s = 0 group (the original pooling) |
> | R3 | extempore utterances only |
> | R4 | graded L instead of status; ties at 0.5 included |
> | R5 | mechanical coding (no overrides): primary mean, `union`, `best_source`, `ra_only`, threshold ≥ 0.5, the old Z rule (z only) |
> | R6 | reference `verbatim` (tags removed) instead of `text` |
> | R7 | `err_string` instead of `err_phone`; `nukta="strip_loan"` and `"strip_all"` for e_t, with C_w and targets from the un-stripped reference |
> | R8 | other systems: `mms-1b-all`, `whisper-large-v3`, `indicconformer-600m-rnnt` |
> | R9 | leave out each lacking L1 in turn; report the range of β3 |
> | R10 | conditional logistic regression stratified by token (`survival::clogit`), speaker-clustered SE |
> | R11 | word types said by both L_s groups only |
> | R12 | feature-cost phone alignment instead of unit cost |

### 6.3 Power simulation (before the tag, reference-only)

> W4 commits `scripts/analysis/power_p1.R` and its output before the tag. It uses the eligible reference tokens, speakers and L1s as they are, and simulates outcomes: token error probability 0.15 (LAHAJA paper, IndicConformer-family WER 14–19 %), speaker SD 0.5 and L1 SD 0.3 on the logit; within an erroneous token each phone is wrong with probability 0.3 (token-level SD 0.5); an extra log-OR of log 2 on target phones of lacking L1s; L1 slope SD 0.3. 200 simulations per contrast, seed 2026. Power = share with one-sided LRT p < 0.05 / K₀, K₀ = number of candidate confirmatory contrasts in §3. A contrast with power < 0.5 becomes exploratory. No ASR output is used.

## 7. Replace §7 (H2)

> - Unit: the 18 non-native L1s. Outcome y_l = log of the L1's corpus-level error rate: (Σ `err_phone` over eligible reference tokens + insertions) / (eligible reference tokens), primary system. Weight: number of eligible tokens.
> - Predictors: d = `d_contrast_graded_tested` recomputed after §4 (ties count 0.5); family = Indo-Aryan / Dravidian / Sino-Tibetan; region = zone of the modal `native_state` of the L1's speakers (zones as before). Controls in every model: read share, mean logf of the L1's reference tokens, English share.
> - Models (weighted least squares on 18 points): M0: y ~ controls; M_D: + d; M_F: + family; M_R: + region.
> - Primary criterion: leave-one-L1-out RMSE (18 folds; an L1 whose family or region level is absent from the training fold is predicted by M0). Secondary: AICc.
> - **H2 supported** iff the slope of d is > 0 with a 95 % CI (t with the residual df) that excludes 0, **and** LOLO RMSE(M_D) < LOLO RMSE(M_F) and < LOLO RMSE(M_R). Otherwise failed.
> - Robustness: speaker-level LMM `lmer(y_s ~ d + read_share + age_group + gender + (1 | L1), REML = FALSE)` with LRT for d; without Urdu (3 speakers, Dakhini area); `d_jaccard_inventory` and `d_feature_hindi_to_l1` (after the `ç` fix); mechanical d (R5 coding); Hindi-L1 speakers added with a `native` indicator in every model.
> - Directional predictions: recompute from the new d and list them here before the tag.

## 8. Replace §8 (H3)

> - Groups: G′ = L1s without arbitrary grammatical gender on inanimate nouns: Assamese, Bengali, Odia, Bodo (no gender) and Tamil, Telugu, Kannada, Malayalam (semantic gender only). Nepali and Maithili are added to G′ only if a cited grammar (page) shows no agreement for inanimate nouns; else they stay in the comparison group. Comparison: the other non-native L1s. Secondary: three levels (none / semantic / grammatical), ordinal.
> - Sites: the closed list as before. Sampling: at most 25 sites per speaker, at most 5 of them के, stratified by form, seed 2026. A pilot of 100 random sites (blind, any speaker) sets one rule before the main annotation: a form with > 50 % "cannot judge" in the pilot is dropped from the list.
> - Annotation: as before (two annotators, `verbatim` sentence only, blind to L1, speaker and ASR output; κ reported).
> - **H3a:** `glmer(nonstd ~ G + (1 | speaker) + (1 | L1) + (1 | form), family = binomial)`, non-native speakers. Supported iff the G coefficient > 0, one-sided LRT p < 0.05.
> - **H3b:** non-standard sites with an aligned hypothesis word (alignment on `verbatim` tags removed vs hypothesis). r = 1 iff the hypothesis word is the gender counterpart. `glmer(r ~ system + (1 | site) + (1 | speaker), family = binomial)` with system = `whisper-large-v3` vs `indicconformer-600m-ctc`. Supported iff the Whisper coefficient > 0, one-sided LRT p < 0.05 (a decoder with a stronger language model repairs more). Reported, not tested: repair share per system with 95 % CI; the counterpart rate at standard sites; the counterpart rate at non-agreement word-final aː/iː sites (acoustic baseline).
> - **H3 supported** iff H3a and H3b are both supported. H3 is not in the Holm family of H1.

## 9. Replace §9 (Exclusions)

> - Utterances (per ASR system): empty hypothesis, or more than 3 × the reference word count.
> - Reference tokens: a non-Devanagari character after normalisation; strict `g2p_word` raises; G2P flags `code_mixed`, `latin_lexicon`, `latin_rules`, `numeral`, `mixed_script`, `malformed`.
> - Standardisation pairs: a `text` token is excluded if it aligns (after `normalize_orthographic(nukta="strip_all")` on both) with a `verbatim` word such that the pair (`text` word, `verbatim` word) is in `prereg/standardisation_pairs.csv`. W2 builds that list before the tag from the pooled `text` → `verbatim` substitution table (`reviews/prereg_review_checks.py textverb`), without L1 information: colloquial or lexical variants only (वह/वो, यह/ये, पर/पे, कर/के, लेकर/लेके, जाकर/जाके, बहुत/बहोत, छः/छे/छह, न/ना, क्योंकि/क्युंकि and similar). Pairs of a predicted type (nasal loss such as हैं/है, an added final vowel such as कर्नाटक/कर्नाटका, sibilant, aspiration, vowel length) are not listed; those tokens stay. The excluded share is reported pooled over speakers. R6 uses `verbatim` as the reference.
> - Hypothesis words that the lenient G2P repairs (`hyp_malformed`) or that are in Latin script: the token keeps its `err_phone`; it is excluded from phone-level rows (P1, O1, D1). Counts per system are reported pooled; per L1 only after the tag.
> - Phone rows with an ambiguous co-optimal alignment (§5.1): dropped and counted.
> - English-glossed tokens: kept (covariate `eng`); excluded from the exploratory Z and F analyses.
> - No speaker, frequency or duration exclusions. No outlier removal.

## 10. Replace §10 (Confounds) table

> | Confound | Handling |
> |---|---|
> | Non-nativeness vs transfer | Non-native speakers only; L_s = 0 = non-natives whose L1 has c (§1) |
> | Word length, frequency, loans, context, overall accentedness | Within-token phone design (P1, O1); W1 interactions; `acc × C` in W1 |
> | L1 = state = recording campaign | `(1 + T | L1)`; L1 permutation; specificity matrix and placebo (§5.5) |
> | Read vs extempore; IndicVoices prompt overlap | scen in every model; R3; MMS replication for "robust" |
> | Hindi exposure, age, gender | belt, age_group, gender in W1 and H2; education not available (limitation) |
> | Recording quality | snr in W1 |
> | Region-specific words, named entities | R11 (words said by both groups); P1 is within-token |
> | Standardised reference (5.3 % of `text` tokens differ from `verbatim`) | standardisation-pair exclusion (§9); R6 |
> | Orthographic noise | `err_phone`; R7 |
> | Alignment bias towards predicted pairs | unit-cost phone alignment, ambiguous rows dropped; R12 |
> | G2P errors | held-out word accuracy 93.4 % (P-R1); G2P runs on hypothesis words too, so errors are not independent of L_s (P-B1); the within-token design limits the effect |
> | Inventory source, variety, ties | §4 status and overrides; R4, R5; Dhaka/Pakistani and duplicate-source checks in `docs/phonology.md` |

## 11. Fixed analysis choices (add as a new list at the end of §5)

> | Choice | Value |
> |---|---|
> | Primary system | `indicconformer-600m-ctc` @ `2a77d305` |
> | Reference | `text`, with §9 eligibility; `verbatim` for H3 and R6 |
> | Normalisation | `normalize_orthographic(nukta="keep", digits="words")`, default rules, code at the tag |
> | Token error | `err_phone` |
> | Word alignment | `align(max_span=4, cost="feature", nukta="keep")` (feature cost only orders equal-error paths) |
> | Phone alignment for outcomes | unit cost; co-optimal ambiguity dropped |
> | L_s | `status` in `prereg/predictions.csv` at the tag |
> | Speakers | non-native for H1 and H2 |
> | Frequency | file and sha256 in `prereg/frequency_source.txt` |
> | Inference | LRT (one-sided by sign); Holm over K; p_perm with seed 2026 |
> | Simplification | §5.6 order |
> | Seeds | 2026 for permutations, sampling and simulation |
> | Tagger (O3, not the gate) | `TaggerConfig(predicted_pairs=frozenset())` (prediction-free) is primary for O3 and every level-share claim; the default run with `PREDICTED_PAIRS` is sensitivity; δ = 0.75, rate = 0.5 and the lists as in `salproj.tagger` at the tag; the δ sweep is descriptive |
> | ष | the G2P writes ʃ (flag `ssa`); SIB targets are ʃ |
> | G2P accuracy (§10) | held-out word accuracy 93.4 % (`docs/pipeline.md`), not 96–97 % |

## 12. Replace §12 (Exploratory) first bullet

> - Loan contrasts Z and F (after recoding Bengali, Kashmiri, Nepali, Bodo F as ties; English-glossed tokens excluded; C_w from the un-stripped reference; scored only for systems whose pooled hypothesis nukta count is ≥ 0.5 × the pooled reference count, computed once); NASAL_LEX; SIB_S (Bengali s → ʃ); ASP (Tamil); VOICING; V_B (Bengali/Assamese/Odia ʋ → b, with a citation); Assamese s → x; FLAP if fewer than 2 L1s lack it after recoding.

## 12b. Add to §12: O3 decomposition (descriptive, not confirmatory)

> - Error levels come from `salproj.tagger` with `predicted_pairs=frozenset()`: the phonological test then uses the same feature bound and edit cap for every phone pair, whatever the predictions say. This run is primary for every statement about level shares and about how much of an L1 group's WER gap each level explains.
> - The default run (`PREDICTED_PAIRS` exempt from the edit cap) is a sensitivity run. Reason: the exemption makes the predicted error types "phonological" more easily, and L_s = 1 speakers are expected to make those types; with it, a larger phonological share for L_s = 1 groups would partly restate H1 instead of testing it.
> - The decision gate uses only the P1 count (§2). Tag shares, k, δ and the δ sweep do not enter the gate.
> - In `prereg/contrasts.csv`, delete the note "the G2P writes ष as ʂ, which counts as ʃ here" (the G2P writes ʃ).

## 13. Decisions for the lead

1. Z and F: exploratory (recommended) or confirmatory with the §12 conditions.
2. NASAL: exploratory (recommended) or NASAL_LEX confirmatory if it passes power.
3. CORONAL_NE: one confirmatory unit (recommended) or DENT_RETRO and AFFRIC separate with both counted once in the gate.
4. Overrides: W2 reads the sources in §4 and records page numbers; no override without a page.
5. Primary H1 test at phone level (recommended) or word level (W1). If W1 stays primary, it needs the full random-effects structure and the interactions of §5.4, and the gate should still use P1.
6. Tagger: prediction-free definition primary for O3 (recommended, §12b). If the predicted-pairs definition stays primary, O3 must not be used as evidence for H1, and both runs must be reported side by side.
