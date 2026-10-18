# Adversarial review, round 2: revised pre-registration

- Object: `prereg/preregistration.md` and `prereg/*` at `240dd42` (W2 commits `8a34935`..`240dd42`, `9db1bf7`), `docs/phonology.md`, `scripts/phonology/{power_p1.R,build_power_table.py,ada_power.sbatch}`, `prereg/power.csv`; the P1 outcome API of W3 (`628b9d3`..`45eb037`: `src/salproj/outcomes.py`, `align.coopt_phone_status`, `align.coopt_final_vowel_insertion`, `docs/pipeline.md` §4a).
- Blindness: I did not open `results/decodes/` and computed nothing on ASR output.
- Checks run on the Mac (all light): `derive_predictions.py` at `240dd42` in a clean copy reproduces `predictions.csv`, `contrasts.csv`, `groups.csv`, `distances.csv`, `inventories_selected.csv`, `substitutions.csv` (data rows identical); `check_phonology.py` passes; the §4 status matrix equals `predictions.csv`; the standardisation list has 41 pairs and 2,821 pooled tokens; the minimum permutation p values match C(n, k); the gate probabilities reproduce (P(≥ 2 of 4) = 0.906). Not rerun: the power simulation and the `text`/`verbatim` table (heavy; Ada only). I read their code against the prereg instead.

## Verdict: DO NOT TAG yet

The design is now sound. The first-round blockers are resolved in text, CSVs and code. But three things must change before the tag, and one of them can change K:

1. Odia is coded as lacking SCHWA_FINAL from the standard (coastal) variety, but 5 of the 8 Odia speakers live in western Odisha, whose variety has consonant-final words (R2-1). This changes a confirmatory L_s group, needs a SCHWA_FINAL power rerun on Ada, and may move SCHWA_FINAL out of the family (K = 3, gate 2 of 3).
2. The SCHWA_FINAL outcome text cannot be implemented as written (W3 M1, M2). The `fuzzy_split` view needs one restriction, or it reopens the P-B1 filler bias for SCHWA_FINAL (R2-2).
3. The H2 distance d now depends on the power screen and counts "no page read" as half a lack (R2-3).

The other fixes are text precision items (R2-4 … R2-6). After R2-1 … R2-6, the lead can tag without a third review if the checklist at the end passes.

## 1. First-round findings: is the resolution real?

| ID | Status | Evidence / remaining gap |
|---|---|---|
| F-B1 | resolved | P1, s1, O1 have `(1 + T \| speaker) + (1 + T \| L1)` (O1: `(1 \| phone:L1)`); LRT; L1 permutation with its minimum p in §4; CORONAL_NE merge; §5.5 order. Gap: which p enters Holm at level 5 is implicit (R2-5) |
| F-B2 | resolved | Phone-level P1/O1 primary; W1 secondary with the controls |
| F-B3 | resolved | `contrasts.csv` and `phonology.CONTRASTS`: SIB_SH targets ʃ ʂ, partner s; VLEN `non_final`; SCHWA_FINAL `token_role` (obstruent after a deleted final ə); NASAL exploratory |
| F-B4 | resolved for the confirmatory family | FLAP by phoneme or PHOIBLE allophone plus 4 page-cited overrides; Gujarati, Marathi VLEN lack with pages. FLAP is now exploratory. Latent issues in R2-6 |
| F-M1 | resolved | `status` lack/have/tie; ties excluded; `status_threshold_ge` and other rules in `predictions.csv` for R4/R5 |
| F-M2 | resolved | `NONANT_SIBILANTS` includes `ç`; `coarse()` maps it (ʃ no longer "missing" for Marathi, Konkani, Punjabi in `distances.csv`); false docs statements corrected |
| F-M3 | resolved | Z, F exploratory |
| F-M4 | resolved, with a caveat | O1 omnibus; power screen; gate. See §2 |
| F-M5 | resolved | non-native speakers only; Hindi-L1 baseline; Urdu flagged; R13 |
| F-M6 | resolved | scen in every model; R3; MMS required for "robust" |
| F-M7 | partly | belt, age, gender in W1. `snr` has no implementation or values yet (R2-5) |
| F-M8 | partly | L1-level H2 with LOLO primary. New problem with d (R2-3) |
| F-M9 | partly | §5.7 list. Remaining under-specified items in R2-5 |
| F-M10 | resolved | G′, `(1 \| L1) + (1 \| form)`, H3b as a system contrast that can fail. Small gaps in R2-5 |
| F-M11 | resolved | 41 colloquial/lexical pairs; I read all 41: none is of a predicted type (बहुत/बहोत is ʊ → oː, not the predicted ʊ → u; इलाके/अलाके, सिलेंडर/सिलिंडर are loan-word vowel variants) |
| F-m1 … F-m5 | resolved | theory wording; pages for every non-tie literature cell (uncited cells are ties); Telugu coded 1 from Bhaskararao & Ray 2017: 234 (accepted: final /m/ is [ʋ̃]); `old_rule` in R5; directional H2 predictions |

## 2. K = 4, gate 2 of 4, and the power screen

- Is the screen a forking path? Not in the inferential sense. The rule (≥ 2 lack, ≥ 3 have, ≥ 10 lacking speakers, power ≥ 0.5 at OR = 2) was fixed in the review before the simulation existed. The simulation uses reference composition, metadata and assumed effect sizes only. The selection cannot follow the observed effects, so Holm over the selected family keeps its family-wise error rate.
- Weak points (state them; do not "fix" them by rerunning, which would make the family depend on simulation tuning):
  - The cutoff is applied to Monte Carlo estimates. BREATHY 0.56 and SIB_SH 0.495 differ by 0.065; the SE of that difference is about 0.05.
  - The simulated test is not the registered test: nAGQ = 0, `isSingular` and lme4 messages instead of `allFit`, and the LRT is kept at level 5, where the prereg uses p_perm. Level 5 occurs in 56 of 196 BREATHY and 75 of 194 SIB_SH fits.
  - So BREATHY in, SIB_SH out is close to a coin flip. It is outcome-blind, so it is acceptable as a stated limitation.
  - `871fc70` ("tune the power simulation") changed the generative model 28 minutes after `1fa175e`. §6.3 must say whether any simulation output was looked at before `871fc70` (R2-5).
- Gate 2 of 4 is the proposal's "at least half". Under independence P(≥ 2 supported | all OR = 2) = 0.906 (reproduced). Under the global null, Holm bounds P(≥ 1) at 0.05. Justified.
- One concern: CORONAL_NE is "L1-confounded" by the prereg's own label. With CORONAL_NE plus one other contrast, the gate selects augmentation partly on a result the prereg does not trust. Recommended (not required): CORONAL_NE counts toward the gate only if it is also "specific" (§5.6).
- If R2-1 removes SCHWA_FINAL: K = 3, gate = ⌈3/2⌉ = 2 of 3, P(≥ 2 | all OR = 2) = 0.803.

## 3. New problems

### R2-1 (major, required). Odia SCHWA_FINAL is coded from the wrong variety

- Coding: `schwa_coding.csv` `ory,1` from Grierson 1903: 378–379, "in pure Oriya the final a is always pronounced". That is the standard (coastal, Katki) variety.
- Speakers (`results/speakers.csv`, metadata): Odia districts Bargarh 3, Sundergarh 2, Angul 1, Puri 1, Khordha 1. Bargarh and Sundergarh are in western Odisha (Sambalpuri / Sundargadi Odia).
- Guru, Nayak & Sanyal (2025, *Proceedings of FASAL-15*: 184–187), primary data: Sambalpuri cognates of Katki CVCɔ words end in the consonant (Katki corɔ, ɡoɽɔ, koɭɔ vs Sambalpuri cor, ɡoɽ, kol, p. 185); "As Katki does not allow phonological strings to end in consonants, an epenthetic vowel /ɔ/ is inserted" (p. 186); "Sambalpuri, which can have C-final words" (p. 187).
- So the SCHWA_FINAL prediction holds for at most 3 of the 8 Odia speakers. Odia is 8 of the 41 lacking speakers.
- The same paper supports the other Odia codings: no vowel length in Eastern Indo-Aryan (p. 185), and Sambalpuri has [ɽ] (ɡoɽ, p. 185).
- Fix: code Odia SCHWA_FINAL as a tie (the variety of the sample is mixed). Then rerun the SCHWA_FINAL power simulation on Ada (100 sims at OR = 1, 200 at OR = 2, same seeds rule; `ada_power.sbatch`) and apply the §3 rule unchanged. Exact text in §5.

### R2-2 (major, required). SCHWA_FINAL and P1 outcomes after the exact-only SPLIT fix (W3 M1, M2)

Facts (W3, confirmed in `align.py` and `outcomes.py`):
- Exact SPLIT and MERGE have `err_phone = 0`, so they never pass `p1_eligible`. "op ∈ {S, SPLIT, MERGE}" in §5.2 is in effect "op = S"; "y = 1 iff the token is a SPLIT" in §5.2.1 never fires.
- A phone-changing split (मेघालय → मेघा लाय; किताब → किता बु) is an S token plus insertions, marked `fuzzy = ("split", …)`. In the exact view the epenthetic vowel sits in the inserted word, so SCHWA_FINAL misses the predicted case.
- `fuzzy_split=True` reattaches the inserted words of that window to the S token for phone outcomes only. Word-level e_t and WER stay exact.

Does `fuzzy_split=True` reopen the P-B1 bias?
- For eligibility and e_t: no. Only tokens that are already S get a view; no correct (C) token becomes an error.
- For P1 (segmental contrasts): no material bias. Reattachment adds hypothesis phones next to the token. Reference phones that were "deleted" in the exact view can become matched or substituted; an added filler vowel becomes an insertion. The main effect is fewer spurious word-final deletions and a few more ambiguous rows, which are dropped. Under the null this does not depend on T × L: the window uses one feature cost for every speaker, and it can only turn reference phones of a token that is already an error from "deleted" into matched or substituted.
- For SCHWA_FINAL: yes. A filler vowel (अ, ए, उ) or a short inserted word next to an S token is reattached when the window passes `split_tau = 0.25`, and then counts as "a vowel inserted after the last reference phone", which is the predicted outcome. Fillers and short insertions are more frequent in L2 speech (the P-B1 argument). The window passes more easily for long words: 1 inserted phone needs about 4 reference phones. T tokens (obstruent-final) are longer on average than C tokens (vowel-final; many are है का की के को से). So filler reattachment raises y more for T than for C, and more for speakers who use more fillers. That is a T × L leak.
- Fix: one outcome view for P1, O1, D1 and SCHWA_FINAL, `fuzzy_split` with one restriction: an inserted word whose surface phones are a single vowel is not reattached. For SCHWA_FINAL, the predicted outcome is exactly one inserted phone after the last reference phone, which is a vowel. Add nph × L to s1. Exact-only view and unrestricted `fuzzy_split=True` are robustness models. Exact text in §5.
- Cost: an epenthetic vowel written as a separate word after a correct word (बस उ) stays invisible. In that case the reference token is C, so it is not a SCHWA_FINAL row in either view. The test is conservative there.

### R2-3 (major for H2, required). d depends on the power screen and on reading effort

- d = mean graded L over the K = 4 confirmatory contrasts, and a SCHWA_FINAL tie counts 0.5. Seven SCHWA ties are "none read" (Bodo, Gujarati, Kashmiri, Konkani, Maithili, Urdu) or a disagreement (Kannada).
- Effects (`distances.csv`): Konkani d = 0.375 comes from three ties and no lack. Kannada and Urdu get 0.125 only because no page was read. FLAP and SIB_SH dropped out of d because they had few target tokens, which is not a phonological reason. Bodo (0.875) is far from the next L1 (0.5). d has 8 distinct values over 18 L1s.
- Fix: d = mean graded L over the 6 candidate contrasts, fixed before the power screen. A literature cell marked "none read" is missing (mean over the coded contrasts). Inventory ties stay 0.5. Robustness: without Bodo; Spearman ρ between d and the L1 error rate. Recompute the directional predictions.

### R2-4 (minor, required). Text that no longer matches the code or the CSVs

- §6.3 table: for SCHWA_FINAL, s1 has no word step, so the simulation's level 4 is "no T slope by L1" (the p_perm case), not "no T slope by speaker". "43 / –" should read "– / 43", with a note.
- §4 minimum p for VLEN: 1/24,310 assumes full enumeration, but §5.2 samples 10,000 assignments when there are more than 10,000.
- §5.5 step (2) is undefined for s1 (no `(1 | word)` removal there; the simulation skipped it).

### R2-6 (minor, recommended). Latent coding issues outside the family

- `lack_flap` counts a nasalised flap allophone [ɽ̃] (an allophone of /n/ in Hindi 2190 and of /ŋ/ in Nepali 2204) as FLAP. No status changes now (Nepali also has /ɖ/ → [ɽ]). Exclude nasalised rhotics.
- Allophone asymmetry: only 12 of 53 inventories have allophone data, and an inventory without it counts as lacking. Kashmiri stays FLAP-lack although its only allophone-bearing source (174) lists [ɽ]. FLAP is exploratory; state it in `docs/phonology.md`.
- O1 reference rows: ʃ for SIB_SH-lacking L1s and ɽ for FLAP-lacking L1s are predicted at-risk (exploratory) but sit in X = 0. That biases β_X towards 0 (conservative). Recommended: drop those rows.

## 4. Precision audit: would two analysts get the same numbers?

Fixed well: data revision, systems and revisions, normalisation, e_t, alignment parameters, unit-cost co-optimal outcome (now implemented and tested by W3), status, overrides with pages, model formulas, seeds, R and lme4 versions, Holm, standardisation list.

Not yet precise (all go into R2-5):

| Item | Problem |
|---|---|
| Decode files | The hypothesis files are not pinned. W1 should record the sha256 of each `results/decodes/<system>.jsonl.gz` in §1 (a checksum does not reveal content) |
| Holm at level 5 | "tested by p_perm only": say that the one-sided p_perm replaces the LRT p in the Holm family |
| p_perm | For random sampling, "observed included" is ambiguous: give the formula |
| Fitting | nAGQ (default 1) not stated; the null model's fitting procedure; LRT when ℓ0 > ℓ1 numerically; `isSingular` tolerance |
| logf | `frequency_source.txt` names the dump, not the text extractor; logf enters the confirmatory s1. Commit a count table |
| eng | No rule maps `normalized` glosses to `text` words |
| acc (W1) | "any contrast": confirmatory or candidate? |
| snr (W1) | No implementation named and no values computed |
| H2 region | "modal native_state": Urdu has three states with one speaker each (all South). Use the zone with most speakers |
| H2 outcome | Which insertions count |
| H3b | Normalisation of `verbatim` and hypothesis before alignment |
| H3 sampling | "stratified by form" has no algorithm; the script must exist before annotation |
| D1 (W3 M3) | "the hypothesis phone" when co-optimal fates differ |
| W3 M4–M8 | see §5 |

## 5. Fix list with exact text

### R2-1 Odia SCHWA_FINAL

`prereg/schwa_coding.csv`, replace the `ory` row:

```
ory,0.5,,"Guru, Nayak & Sanyal 2025 (Proc. FASAL-15): 185-187; Grierson 1903 (LSI V(2)): 378-379","tie: standard (Katki) Odia adds a final vowel to C-final words (p. 186), but Sambalpuri has C-final words (cor, ɡoɽ, kol; pp. 185, 187); 5 of the 8 LAHAJA Odia speakers live in Bargarh and Sundergarh (western Odisha)"
```

Then regenerate `prereg/*.csv`, rerun the SCHWA_FINAL power simulation on Ada (100 at OR = 1, 200 at OR = 2, unchanged code and seeds rule), and update §3 (K), §4 (matrix and counts: SCHWA_FINAL lack = Malayalam, Sindhi, Tamil, Telugu; 33 speakers), §6.3 (row and gate), §7 (d, directional predictions). If power < 0.5, SCHWA_FINAL is exploratory, K = 3 and the gate is 2 of 3 (P(≥ 2 | all OR = 2) = 0.803 with the current powers).

Add to §6.3: "No simulation output was inspected before `871fc70`." Or, if that is not true, state what was seen.

### R2-2 Outcome view, P1 rows, SCHWA_FINAL (W3 M1, M2)

§5.1, add after the phone-level outcome bullet:

> - **Outcome view.** Word-level e_t, WER and token eligibility use the exact alignment (SPLIT/MERGE only on an exact string or phone match; they have `err_phone = 0`). For phone-level outcomes (P1, O1, D1, SCHWA_FINAL) an S token marked `fuzzy = ("split", …)` takes the hypothesis words of its fuzzy window (`salproj.outcomes`, `fuzzy_split=True`), except that an inserted word whose surface phones are a single vowel is never added. The window is found with `align` defaults (`cost="feature"`, `split_tau=0.25`). Robustness R14: exact view (no reattachment); R15: `fuzzy_split=True` without the single-vowel restriction.

W3 implements the single-vowel restriction (for example `fuzzy_split="no_single_vowel"`) and a function `coopt_final_epenthesis(ref, hyp)` → 1 / 0 / None.

§5.2, replace "op ∈ {S, SPLIT, MERGE}" by:

> op = S (exact SPLIT and MERGE have `err_phone = 0` by construction and are never rows)

§5.2.1, replace the rows/outcome paragraph and the model by:

> Rows: eligible tokens with `err_phone = 1` and op = S, non-native speakers, L1 status lack or have; T from `token_role` (T = surface form ends in an obstruent after a deleted final schwa; C = vowel-final). Hypothesis phones from the outcome view (§5.1). y = 1 iff (a) the hypothesis phones equal the reference's `underlying=True` form, or (b) in every co-optimal unit-cost alignment exactly one phone is inserted after the last reference phone and that phone is a vowel (`coopt_final_epenthesis` = 1). y = 0 iff no co-optimal alignment inserts a vowel after the last reference phone. Otherwise (some do, some do not; W3 M2) the row is dropped and counted.
>
> ```r
> s1 <- glmer(y ~ T * L + nph * L + logf + scen + (1 | word) + (1 + T | speaker) + (1 + T | L1),
>             family = binomial, ...)
> ```

§5.5, add: "For s1, step (2) is skipped (no word term is removed)."

### R2-3 H2 distance

§7, replace the d definition with:

> d = mean graded L over the 6 candidate contrasts (CORONAL_NE, BREATHY, SIB_SH, FLAP, VLEN, SCHWA_FINAL), fixed before the power screen. Inventory ties count 0.5. A literature cell marked "none read" in `schwa_coding.csv` is missing: d is then the mean over the coded contrasts. Column `d_contrast_graded_candidates` in `prereg/distances.csv`.

Add to the H2 robustness list: "without Bodo; Spearman ρ between d and the L1 error rate". Recompute the directional predictions.

### R2-4 Text and CSV consistency

- §6.3 table, SCHWA_FINAL "Fits ending at level 4 / 5": "– / 43 (s1 has no word step; the simulation's level 4 is 'no T slope by L1')".
- §5.2: "all assignments if ≤ 50,000, else 50,000 random" (VLEN then enumerates 24,310, matching §4).

### R2-5 Precision items

- §1, add: "Hypothesis files (sha256, recorded by W1 before the tag): `results/decodes/<system>.jsonl.gz` for the four systems."
- §5.2, add: "When the model reaches level 5 (no T slope by L1), the one-sided p_perm replaces the LRT p for this contrast in the Holm family. p_perm = #{assignments with S ≥ S_obs} / N when all N assignments are enumerated (the observed one included); with random sampling, (1 + #{S* ≥ S_obs}) / (1 + N)."
- §5.5, add: "Laplace approximation (nAGQ = 1). `isSingular(tol = 1e-4)`. `allFit` uses the lme4 default optimizer set; p0 is fitted with the same procedure as p1; the LRT statistic is max(0, 2(ℓ1 − ℓ0))."
- §5.1 logf: "Counts for every normalised LAHAJA reference type are committed as `prereg/word_freq.csv` before the tag (extractor and version in its header)."
- §5.1 eng: "eng = 1 iff, in `normalized`, the word is directly followed by a bracket token whose content starts with an upper-case Latin letter (`[Film]`); `normalized` words are split at hyphens; in an utterance whose `normalized` word count (brackets removed) differs from `text`, eng = 0 for all its words (the rule of `reviews/prereg_review_checks.py`, `english_flags`)."
- §5.4 acc: "… no target of any **confirmatory** contrast whose status is lack …".
- §5.1 snr: name the implementation and version, and commit the per-utterance values before the tag; otherwise remove snr from W1.
- §7 region: "zone with the most speakers of the L1 (no ties occur)".
- §7 outcome: "insertions = hypothesis insertion records (`err_phone = 1`) in utterances that pass §9".
- §8 H3b: "`verbatim` (tags removed) and hypothesis, both `normalize_orthographic(·, nukta="keep", digits="words")`, aligned with `align` defaults".
- §8 sampling: "`scripts/h3/sample_sites.py` (seed 2026) is committed before annotation: per speaker, shuffle the sites, take at most 5 के, then fill to 25 in shuffled order".
- §5.6 D1 (W3 M3): "The hypothesis phone is `PhoneStatus.hyp` (the substituting phone when every co-optimal alignment agrees). Rows with y = 1 where it is undefined (deletion, or several substituting phones) are dropped and counted."
- W3 M4 (`phone_pairs`), add to §5.7: "`TokenAlignment.phone_pairs` (feature cost) feed only the tagger (O3); no pre-registered outcome uses them. R12 uses them instead of the co-optimal unit-cost status."
- W3 M5 (fuzzy window cost), add to §5.7: "The fuzzy window uses feature cost and `split_tau = 0.25`. Robustness R16: `cost="unit"` for the window."
- W3 M6 (Latin), §5.2: replace "in Latin script" with "flagged `hyp_latin` (the G2P flag `code_mixed`: the word contains Latin letters)".
- W3 M7 (MERGE), covered by "op = S" above. Add to §5.2: "A fuzzy merge (an S token with deleted neighbours) is an S row; its deleted neighbours are D tokens and are not rows."
- W3 M8 (strict flags), §9: replace the reference-token bullet with "Reference tokens: `g2p_word(w, strict=True)` raises, or its flags include `code_mixed`, `latin_lexicon`, `latin_rules`, `numeral` or `mixed_script` (with strict G2P, `malformed` cannot occur)".
- The coordinator listed four topics for W3's M4–M8. I split "feature cost also sets phone_pairs and the fuzzy diagnostic" into M4 and M5. If W3's own M8 is a different item, it is not covered here.

### R2-6 Recommended (not required)

- Gate: CORONAL_NE counts toward the gate only if it is also "specific".
- `lack_flap`: ignore nasalised rhotics; note the allophone asymmetry in `docs/phonology.md` §5.
- O1: drop rows whose phone is a target of a non-confirmatory candidate contrast with status lack for the speaker's L1.

## 6. Checklist for the lead before `git tag prereg-v1`

1. `schwa_coding.csv` Odia row is a tie; CSVs regenerated; `check_phonology.py` passes.
2. SCHWA_FINAL power rerun committed in `prereg/power.csv`; K and gate in §2, §3, §6.3 follow the unchanged rule.
3. §5.1, §5.2, §5.2.1, §5.5 contain the R2-2 text; W3's restricted view and `coopt_final_epenthesis` are committed with tests.
4. `distances.csv` has `d_contrast_graded_candidates`; §7 uses it; directional predictions recomputed.
5. The R2-4 and R2-5 sentences are in the text; `prereg/word_freq.csv` and the decode checksums exist; snr is either computed or removed.
6. §6.3 states what simulation output, if any, was seen before `871fc70`.

## Sources added in this round

- Guru, Pratikshya, Nayak, Anusuya & Sanyal, Paroma. 2025 (published 2026-04-09). Prosodic licensing of /o/ in Katki and Sambalpuri: a nonce-based study. In S. Deshpande et al. (eds.), *Proceedings of FASAL-15*, 184–. ojs.ub.uni-konstanz.de/jsal/index.php/fasal/article/view/354. Pages 184–187 read.
- Wikipedia, "Sambalpuri language" (apocope of word-final schwa) and "Sundargadi Odia" (lokara → lokar): pointers only.
