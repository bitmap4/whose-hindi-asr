# Pre-registration: L1 phonological transfer in Hindi ASR errors (LAHAJA)

- Status: draft for adversarial review. Frozen by the git tag `prereg-v1` (set by the lead). Changes after the tag go to §11 (deviations) with date and reason.
- Written: 2026-10-17, by W2. Code and data: `src/salproj/phonology.py`, `scripts/phonology/`, `prereg/*.csv`, `docs/phonology.md`.
- Blindness: the predictions come only from phoneme inventories (PHOIBLE 2.0 plus Ghai 1980 for Dogri) and the literature. W2 did not open any decode, per-utterance score or error statistic. No error statistic by phone, contrast or L1 exists at the time of writing. Speaker counts per L1 (`results/speakers.csv`, metadata only) were used.

## 1. Data and systems

- LAHAJA, Hugging Face release `ai4bharat/Lahaja` @ `d4ffd2ec` (see `docs/data.md`): 6152 utterances, 132 speakers, 19 values of `native_language` (self-reported L1). Hindi L1 (10 speakers) is the native control group.
- Reference transcript: field `text` (primary). H3 uses `verbatim` (see §8).
- ASR systems (W1, greedy, no external LM): `indicconformer-600m-ctc` (**primary for H1 and H2**: CTC output has no autoregressive language model, so it is closest to the acoustics), `indicconformer-600m-rnnt`, `whisper-large-v3`, `mms-1b-all` (replications, §6).

## 2. Hypotheses

- **H1 (transfer).** For a Hindi contrast c, tokens of words that contain c are more often misrecognised when the speaker's L1 lacks c. Test: β3 > 0 in the GLMM of §5, one per confirmatory contrast. H1 is supported iff β3 > 0 with Holm-adjusted one-sided p < 0.05 for **at least 5 of the 10** confirmatory contrasts.
- **H2 (distance).** L1–Hindi phonological distance predicts speaker WER better than language family or region (§7).
- **H3 (gender agreement).** Speakers whose L1 has no grammatical gender (Bengali, Assamese, Odia) produce more non-standard gender agreement, and ASR changes part of it towards standard Hindi (§8).

## 3. Contrasts

Definitions: `prereg/contrasts.csv`, `docs/phonology.md` §4. Targets are `salproj.hindi_phones` symbols (the G2P alphabet).

| ID | Hindi targets (C_w = 1 if the word has one) | Predicted substitution when L_s = 1 | Status |
|---|---|---|---|
| DENT_RETRO | t̪ t̪ʰ d̪ d̪ʱ ʈ ʈʰ ɖ ɖʱ | both series → one alveolar series | confirmatory |
| BREATHY | bʱ d̪ʱ ɖʱ dʒʱ ɡʱ | Cʱ → C; Dogri, Punjabi: C + tone, initial devoicing | confirmatory |
| SIB | s ʃ ʂ | ʃ → s (all 5 lacking L1s are s-only) | confirmatory |
| AFFRIC | tʃ tʃʰ dʒ dʒʱ | tʃ → s, dʒ → z | confirmatory |
| Z | z | z → dʒ | confirmatory |
| F | f | f → pʰ (Tamil: f → p) | confirmatory |
| FLAP | ɽ ɽʱ | ɽ → ɖ (Assamese, Bodo: ɽ → r) | confirmatory |
| VLEN | ɪ iː ʊ uː ɪ̃ ĩː ʊ̃ ũː | iː/ɪ → i, uː/ʊ → u | confirmatory |
| NASAL | native nasal vowels (ə̃ ãː ĩː ɪ̃ ũː ʊ̃ ẽː ɛ̃ː õː ɔ̃ː) | Ṽ → V or VN | confirmatory |
| SCHWA | words where the G2P deletes ≥ 1 inherent schwa (flag `schwa_deleted`) | schwa kept or final vowel added | confirmatory (L_s from literature) |
| ASP | pʰ t̪ʰ ʈʰ tʃʰ kʰ | Cʰ → C | exploratory (1 L1 lacks it) |
| VOICING | b d̪ ɖ dʒ ɡ | initial devoicing | exploratory (0 L1s) |
| V_B | ʋ | ʋ → b | exploratory (0 L1s) |

Theory basis, for each contrast: contrastive analysis (Lado 1957) gives the candidate; under SLM (Flege 1995) an L2 sound close to an L1 category is classified as that category and no new category forms; under PAM-L2 (Best & Tyler 2007) two L2 categories that map onto one L1 category (single-category assimilation) merge most. Each L_s = 1 cell is such a two-to-one mapping.

Confirmatory rule (fixed now): a contrast is confirmatory iff ≥ 2 non-Hindi L1s have L_s = 1 and ≥ 2 have L_s = 0. K = 10. K does not change after the tag: a confirmatory contrast whose model cannot be fitted counts as not supported.

## 4. L_s (does the speaker's L1 lack contrast c?)

- From `prereg/predictions.csv`, column `lacks_contrast`, by the speaker's `native_language` (Konkani = `gom`). Hindi-L1 speakers have L_s = 0 for every contrast.
- Derivation (`docs/phonology.md` §5): lack score per inventory (0 present, 0.5 only marginal, 1 absent); graded L = mean over the L1's inventories; **L_s = 1 iff graded L > 0.5**. SCHWA: literature coding, L_s = 1 iff native L1 words cannot end in an obstruent. No hand overrides.
- Speakers with L_s = 1 (from `prereg/groups.csv`):

| Contrast | L1s with L_s = 1 | Speakers L_s = 1 | Non-native speakers L_s = 0 |
|---|---|---|---|
| DENT_RETRO | Assamese, Bodo | 12 | 110 |
| BREATHY | Bodo, Dogri, Kashmiri, Punjabi, Tamil | 31 | 91 |
| SIB | Assamese, Bodo, Nepali, Odia, Tamil | 30 | 92 |
| AFFRIC | Assamese, Bodo | 12 | 110 |
| Z | Bengali, Dogri, Gujarati, Maithili, Malayalam, Nepali, Odia, Tamil, Telugu | 67 | 55 |
| F | Assamese, Bengali, Bodo, Dogri, Kashmiri, Konkani, Maithili, Nepali, Odia, Tamil | 66 | 56 |
| FLAP | Assamese, Bodo, Kannada, Kashmiri, Konkani, Malayalam, Marathi, Nepali, Odia, Tamil, Telugu | 81 | 41 |
| VLEN | Assamese, Bengali, Bodo, Maithili, Nepali, Odia | 41 | 81 |
| NASAL | Bodo, Kannada, Malayalam, Marathi, Tamil, Telugu | 48 | 74 |
| SCHWA | Kannada, Malayalam, Odia, Sindhi, Tamil, Telugu | 49 | 73 |

Plus 10 Hindi-L1 speakers with L_s = 0 in every row.

## 5. H1: variables, model, test

**Text processing.** Reference and hypothesis: `salproj.normalize.normalize_orthographic(text, nukta="keep", digits="words")`. Word alignment: `salproj.align.align(ref, hyp)` with default parameters.

**Unit.** One token t = one reference word in an eligible utterance (§9), said by speaker s.

**e_t.** e_t = 0 iff the reference word's alignment operation is `C` (match); e_t = 1 for `S`, `D`, `SPLIT`, `MERGE`. Insertions have no reference token and are not modelled.

**C_w.** `g2p_word(w)` (`salproj.g2p` at the tag) on the normalised reference word, then `salproj.phonology.c_w(result.phones, result.flags, c)`: 1 iff the phones contain a target of c; for SCHWA, 1 iff the flag `schwa_deleted` is set. C_w is a property of the reference word only.

**Covariates.**
- log f_w: log(1 + count of the normalised word form in a Hindi Wikipedia dump), tokenised with the same normaliser; dump date recorded by W4; z-scored.
- rate_s: G2P vowel phones in all of speaker s's references divided by the speaker's total audio duration (s); z-scored.

**Model (one per contrast c, primary system).**

logit P(e_t = 1) = β0 + β1 C_w + β2 L_s + β3 C_w L_s + β4 log f_w + β5 rate_s + u_s + v_w

u_s ~ N(0, σ_s²) speaker intercept, v_w ~ N(0, σ_w²) word intercept. lme4: `glmer(e ~ C * L + logf + rate + (1 | speaker) + (1 | word), family = binomial, control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))`. If the fit does not converge: (1) Nelder–Mead; (2) `allFit` and take the optimizer with the highest log-likelihood; report which.

**Test.** H0: β3 ≤ 0 vs H1: β3 > 0. One-sided Wald z p-value. Holm correction over the K = 10 confirmatory contrasts, family-wise α = 0.05. Report exp(β3) (odds ratio) with a 95% profile-likelihood CI (Wald CI if profiling fails), β1, β2, and the model-implied error probabilities for the four C_w × L_s cells at mean covariates.

**Pooling.** All speakers whose L1 lacks c are pooled into L_s = 1; all other speakers (other non-native L1s and Hindi L1) form L_s = 0. β3 is identified by the within-speaker contrast between C_w = 1 and C_w = 0 words.

## 6. Success, failure, robustness

- **Supported prediction (contrast c):** β3 > 0 and Holm-adjusted one-sided p < 0.05.
- **Failed prediction:** any other result (including β3 > 0 that does not survive Holm, and a model that cannot be fitted).
- **Contrary result:** β3 < 0 with the two-sided 95% CI wholly below 0. Reported separately; it is evidence against transfer for c.
- **H1 supported** iff ≥ 5 of the 10 contrasts are supported. **H1 failed** iff ≤ 4 are. This is the decision-gate criterion "at least half of the phonological predictions hold".

Pre-specified robustness models (reported for every confirmatory contrast; they do not change the success count):

| ID | Change | Purpose |
|---|---|---|
| R1 | add (1 \| L1) and a random slope for C_w by speaker | few L1 clusters; speaker heterogeneity |
| R2 | non-native speakers only (drop Hindi L1) | separate transfer from general non-nativeness |
| R3 | add scenario (Read/Extempore) and scenario × C_w | read vs extempore speech |
| R4 | graded L instead of binary L_s | partial/marginal contrasts |
| R5 | L_s from the `union`, `best_source`, `ra_only` rules | inventory-selection rule |
| R6 | add word length (phones), length × L_s, log f_w × L_s | difficulty of long or rare words for non-natives |
| R7 | add D_s,−c × C_w, where D_s,−c = mean graded L of the speaker's L1 over the other 9 contrasts | specificity: effect is tied to c, not to overall distance |
| R8 | `nukta="strip_loan"` normalisation | orthographic noise (affects Z, F) |
| R9 | other ASR systems (§1) | system dependence |
| R10 | refit leaving out each L1 with L_s = 1 in turn; report the range of β3 | one L1 driving the result (DENT_RETRO and AFFRIC rest on Assamese + Bodo) |

A supported contrast is called **robust** if β3 > 0 (point estimate) in R1–R8 and in R10 for every left-out L1.

## 7. H2: distance vs family vs region

- Unit: speaker (all 132). Outcome y_s = log(max(WER_s, 0.005)), WER_s = corpus-level WER of the speaker's utterances, primary system, normalisation and reference as in §5. Weight: number of reference words.
- Predictors: d = `d_contrast_graded_tested` from `prereg/distances.csv` (primary); family = Indo-Aryan / Dravidian / Sino-Tibetan (Hindi counted as Indo-Aryan); region = zone of `native_state`: North (JK, HP, PB, HR, DL, UK, UP, RJ, CH), Central (MP, CG), East (BR, JH, WB, OD), Northeast (AS, AR, MN, ML, MZ, NL, SK, TR), West (GJ, MH, GA, DNHDD), South (KA, KL, TN, AP, TS, PY) (ISO 3166-2:IN codes; the 18 states in `results/speakers.csv` fall in all six zones). r_s = share of the speaker's reference words that are Read.
- Models (weighted least squares): M0: y ~ r; M_D: y ~ d + r; M_F: y ~ family + r; M_R: y ~ region + r.
- Criteria: AIC (ML); leave-one-L1-out RMSE (19 folds; in a fold where the held-out L1's family or region level is absent from training, that L1 is predicted by M0 fitted on the training fold).
- **H2 supported** iff the slope of d is > 0 and M_D has AIC at least 2 lower than both M_F and M_R and a lower leave-one-L1-out RMSE than both. Otherwise H2 failed.
- Robustness: `d_jaccard_inventory` and `d_feature_hindi_to_l1` in place of d; non-native speakers only; linear mixed model with (1 | L1). Descriptive: Spearman ρ between L1 mean WER and d over the 19 L1s.
- Directional predictions from d (primary): highest WER for Bodo (0.75), Odia (0.60), Tamil (0.58), Assamese (0.57); lowest for Urdu (0.05), Sindhi (0.18), Punjabi and Marathi (0.20). Kannada (0.35) and Malayalam (0.48) are predicted below Tamil (0.58).

## 8. H3: gender agreement

- Group G = speakers with L1 Bengali, Assamese or Odia (no grammatical gender). Comparison: the other non-native speakers. Bodo (also no grammatical gender) is reported separately (exploratory).
- Agreement sites: tokens of the `verbatim` reference (tags removed, `normalize_minimal`) from this closed list of gender-inflecting forms (masc. -ā / masc. obl. or pl. -e / fem. -ī): मेरा मेरे मेरी, तेरा तेरे तेरी, हमारा हमारे हमारी, तुम्हारा तुम्हारे तुम्हारी, अपना अपने अपनी, उसका उसके उसकी, इसका इसके इसकी, उनका उनके उनकी, इनका इनके इनकी, किसका किसके किसकी, का के की, था थे थी, रहा रहे रही, गया गए गई (गये गयी), हुआ हुए हुई, सकता सकते सकती, वाला वाले वाली, लगा लगे लगी. The gender counterpart of an -ā/-e form is the -ī form, and of an -ī form the -ā and -e forms.
- Annotation: both team members label each site standard / non-standard / cannot judge from the verbatim sentence only, blind to L1, speaker and ASR output. All sites if there are ≤ 2000; otherwise a random sample of ≤ 25 sites per speaker (seed 2026). Cohen's κ reported; disagreements resolved by discussion; "cannot judge" sites dropped.
- **H3a:** logit P(non-standard) = γ0 + γ1 G_s + u_s, non-native speakers. Supported iff γ1 > 0, one-sided p < 0.05.
- **H3b:** for each site with an aligned hypothesis word (§5 alignment on `verbatim` vs hypothesis): r = 1 iff the hypothesis word is the gender counterpart of the reference word. logit P(r = 1) = δ0 + δ1 N_t + u_s, N_t = 1 for a non-standard site. Supported iff δ1 > 0, one-sided p < 0.05 (ASR changes non-standard forms to their counterpart more often than it changes standard forms). Report the repair share P(r = 1 | N = 1) with a 95% CI, overall and for G.
- **H3 supported** iff H3a and H3b are both supported. H3 is not in the Holm family of H1.

## 9. Exclusions (fixed now; counts reported)

- Utterances (per ASR system): empty hypothesis, or hypothesis with more than 3 × the reference word count (hallucination).
- Tokens: reference words with a non-Devanagari character after normalisation; words for which `g2p_word` raises `G2PError`; words with any of the G2P flags `code_mixed`, `latin_lexicon`, `latin_rules`, `numeral`, `mixed_script`.
- No speaker, word-frequency or duration exclusions. Speakers with few tokens stay in (the speaker intercept handles them).
- No outlier removal.

## 10. Confounds and how they are handled

| Confound | Handling |
|---|---|
| Hindi proficiency / exposure | Not in the metadata. R2 removes native speakers; R7 removes general distance effects; R1 adds L1 intercepts. Residual risk stated. |
| Education, occupation | Not in the HF release (W1). Not controllable; stated as a limitation. |
| Read vs extempore | R3; r_s in H2. |
| Word frequency | β4; R6 adds log f × L_s. |
| Word length, named entities | v_w (word intercept) absorbs word difficulty; R6 adds length × L_s. |
| Speech rate | β5. |
| Orthographic noise (nukta, nasal spelling) | orthographic normalisation; R8. Z and F depend on the nukta in `text`. |
| G2P errors | G2P word accuracy 96–97% (`docs/pipeline.md`). It sees only reference text, so errors are independent of L_s and bias β3 towards 0. |
| Recording conditions, district | u_s; R1. |
| Inventory source choice | R4, R5. |
| Dialect of the inventory source (Dhaka Bengali, Pakistani Sindhi) | R5 (`best_source`, `ra_only`); stated limitation. |

## 11. Sample size caveat

- 3 (Urdu) to 12 (Telugu) speakers per L1. L_s is constant within an L1, so the effective number of independent units for β2 is the number of L1s (19), not speakers.
- DENT_RETRO and AFFRIC have the same L_s = 1 group (Assamese + Bodo, 12 speakers). Their tests are not independent; an Assamese/Bodo-specific factor would affect both. R10 reports each with one L1 left out.
- No formal power analysis. Small groups make failures to reach significance uninformative on their own; we report effect sizes and CIs for every contrast and do not read a non-significant β3 as evidence of no transfer.

## 12. Exploratory analyses (no confirmatory claims)

- ASP (Tamil), VOICING, V_B (Bengali/Assamese/Odia ʋ → b from the literature), Assamese s → x.
- Direction of substitutions in phone confusions (e.g. ʃ → s more often than s → ʃ for s-only L1s).
- Per-L1 β3 estimates (atlas).

## 13. Deviations

None yet. Any change after `prereg-v1` is listed here with date, reason and effect.

## References

Full list in `docs/phonology.md`. Core: Lado (1957); Flege (1995); Best & Tyler (2007); Ohala (1983); Moran & McCloy (2019, PHOIBLE 2.0); Ghai (1980); Bates et al. (2015, lme4); Holm (1979); Javed et al. (2024, LAHAJA).
