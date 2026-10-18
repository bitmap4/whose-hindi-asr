# Adversarial review: pre-registration before `prereg-v1`

- Object: `prereg/preregistration.md` (commit `c7d1844`), `prereg/*.csv`, `docs/phonology.md`, `src/salproj/phonology.py`, `scripts/phonology/`, read with the pipeline at `e2a2fd3` (`docs/pipeline.md`, `src/salproj/{hindi_phones,g2p,align,tagger}.py`; these sources are unchanged at `921e26a`) and `reviews/pipeline_review.md`.
- Blindness: I did not open `results/decodes/`. I computed nothing on ASR output and no error statistic. Inputs: PHOIBLE 2.0 (`data/phoible/`), the LAHAJA reference columns `text`, `normalized`, `verbatim` (no audio), `results/speakers.csv`. The only L1-split number is the count of target tokens per L_s group (reference composition).
- Script: `reviews/prereg_review_checks.py` (`refstats`, `sensitivity`, `h3sites`, `textverb`). Every number below comes from it, from `prereg/*.csv`, or from a cited source.
- Reproduction: `scripts/phonology/derive_predictions.py` at HEAD, in a clean copy, gives the same data rows for `predictions.csv`, `contrasts.csv`, `groups.csv`, `distances.csv`, `inventories_selected.csv`.
- The exact replacement text is in `reviews/prereg_proposed_changes.md`.
- Pipeline findings already in `reviews/pipeline_review.md` (IDs P-B1 … P-R3 here) are cited, not repeated. Several are fixed in `f8b2123`..`921e26a` (`err_string`/`err_phone`, unit phone cost, lenient G2P, ष → ʃ, tagger predicted pairs, held-out G2P accuracy 93.4 % in the docs). The prereg text does not use these yet (F-M9).

## Ranked list

| ID | Severity | Area | Finding |
|---|---|---|---|
| F-B1 | blocker | statistics | β3 inference has no random slopes for C_w (speaker, L1) or L_s (word); Wald z on tokens is anti-conservative; DENT_RETRO and AFFRIC rest on 2 L1s in one state |
| F-B2 | blocker | statistics | Word-level C_w is a proxy for long, rare, loan words (r(C_w, phones) up to +0.39); general accentedness leaks into β3; the phone-level question is not asked |
| F-B3 | blocker | measurement | Target sets do not match the predicted substitution: 80.7 % of SIB target tokens have only /s/; SCHWA counts medial deletion and standardised वह/यह; NASAL is 5 function words |
| F-B4 | blocker | phonology | FLAP L_s = 1 for 5 L1s whose descriptions (and PHOIBLE allophone data) have [ɽ] where Hindi has it; VLEN = 0 for Gujarati and Marathi, which have no length contrast |
| F-M1 | major | phonology | The ≥ 0.5 → > 0.5 change flipped 17 cells in 7 of 10 confirmatory contrasts, not the 4 cited; ties are coin flips |
| F-M2 | major | phonology / code | The parser ignores `ç`, the RA/SPA symbol for श, in 15 inventories; docs claims built on it are false |
| F-M3 | major | phonology | Z and F test loan-word orthography and English: 71.9 % of F and 36.8 % of Z target tokens are English; natives vary; SLM predicts "new" sounds are learnable |
| F-M4 | major | statistics | "≥ 5 of 10 after Holm" mixes dependent, unequally powered tests; no power analysis; one confounder can make many "supports" |
| F-M5 | major | confounds | Hindi-L1 speakers in the L_s = 0 group mix nativeness with transfer; Urdu (3) speakers live in the Dakhini area |
| F-M6 | major | confounds | Primary system: training data undocumented; LAHAJA read sentences and extempore questions come from IndicVoices |
| F-M7 | major | confounds | L1 = state = recording campaign; age, gender, read share, SNR, exposure (state of residence), shared words not controlled |
| F-M8 | major | H2 | Hindi included (leverage for d); speaker-level WLS + AIC for an L1-level predictor (18 L1 units); region ≈ L1 |
| F-M9 | major | forking paths | Open choices: e_t (`err_string` vs `err_phone`), phone-alignment cost, tagger predicted pairs, hypothesis repair, frequency source, convergence, ties, R-list; prereg cites pipeline behaviour that changed in `f8b2123`..`921e26a` |
| F-M10 | major | H3 | H3b null is trivial for any decoder with a language model; the comparison group contains L1s with only semantic gender; 10,579 sites, half are के/की/का |
| F-M11 | major | measurement | `text` is standardised: 5.3 % of `text` tokens differ from `verbatim` (वह/वो 1,106, यह/ये 594); a faithful hypothesis is an error |
| F-m1 | minor | theory | "Each L_s = 1 cell is a two-to-one mapping" overstates what an inventory shows |
| F-m2 | minor | citations | Codings that decide L_s cite no page (all of `schwa_coding.csv` except Ghai; Ohala 1983); Dasgupta 2003 (Bengali /f/) and a Goan Konkani source are missing |
| F-m3 | minor | phonology | SCHWA graded values: Telugu has final nasals (0.75, not 1); Konkani and Maithili are "uncertain", coded 0 |
| F-m4 | minor | phonology | Z predicate change (dz beside dʒ) and duplicate sources are inventory-only and acceptable, but must be declared robustness variants |
| F-m5 | minor | H2 text | "This would explain the Kannada and Malayalam result" is not a test; d puts Malayalam (0.48) above Telugu (0.39) and Kannada (0.35) |

## Blockers

### F-B1. Inference for β3 ignores the units that carry L_s

Problem.
- L_s is constant within an L1. β3 is the difference between the C_w slopes of two groups of L1s. The model has only random intercepts `(1|speaker) + (1|word)`. A slope that varies by speaker or L1 goes into the residual, and the Wald z treats each token as a new replicate of the slope difference. Type I error is inflated (Barr et al. 2013, JML 68: 255–278). C_w is a word property, so the L_s effect also varies by word; without `(1 + L | word)` this is the language-as-fixed-effect problem (Clark 1973, JVLVB 12: 335–359).
- R1 has `(1|L1)` and `(C_w|speaker)`, but it is robustness only and does not enter the success count.

Evidence.
- `results/speakers.csv`: each L1 comes from one or two states. The DENT_RETRO and AFFRIC L_s = 1 group is Assamese 6 + Bodo 6 speakers, all in Assam. "Lacks the contrast" is the same variable as "recorded in Assam".
- With 2 of 18 non-native L1s lacking, an exact L1-level permutation test has C(18, 2) = 153 assignments; the smallest p is 1/153 = 0.0065. Holm's first threshold for K = 10 is 0.005. An honest L1-level test of DENT_RETRO or AFFRIC cannot be first in the Holm order.
- prereg §5 says "β3 is identified by the within-speaker contrast between C_w = 1 and C_w = 0 words". The slope is within-speaker; its difference between L_s groups is between L1s.

Change.
- Primary random-effects structure for every H1 model: `(1 + T | speaker) + (1 + T | L1)` and, for word-level models, `(1 + L | word)`. Likelihood-ratio test of the interaction (one-sided by sign), not Wald z.
- Report an L1-level permutation p for each contrast (L1 slopes refit once; L_s assignment permuted over the non-native L1s, seed 2026). "Robust" requires permutation p < 0.05.
- Fix the simplification order now (proposed changes §5.6).
- Merge DENT_RETRO and AFFRIC into one confirmatory unit (CORONAL_NE). Report the two parts in the atlas.

### F-B2. Word-level C_w confounds the contrast with word length, frequency and loan status

Problem. C_w = 1 marks words that are longer, rarer and more often English. The L_s = 1 groups are the L1s with the most lacks, and LAHAJA reports the worst WER for Assamese and for North-East and South India (Javed et al. 2024). A plain "less proficient speakers fail more on long, rare and loan words" effect gives β3 > 0 for every high-prevalence contrast. One confounder can then "support" several contrasts at once (F-M4).

Evidence (100,115 eligible reference tokens, 9,965 types; `refstats`):

| Contrast | share C_w = 1 | phones, C_w = 1 / 0 | r(C_w, phones) | r(C_w, log corpus freq) | English share, C_w = 1 / 0 |
|---|---|---|---|---|---|
| DENT_RETRO | 0.269 | 4.97 / 3.36 | +0.39 | −0.34 | 0.21 / 0.10 |
| SCHWA | 0.462 | 4.50 / 3.19 | +0.36 | −0.35 | 0.22 / 0.05 |
| VLEN | 0.366 | 4.55 / 3.36 | +0.31 | −0.31 | 0.20 / 0.09 |
| SIB | 0.177 | 4.88 / 3.56 | +0.27 | −0.28 | 0.23 / 0.11 |
| AFFRIC | 0.112 | 4.36 / 3.73 | +0.11 | −0.12 | 0.10 / 0.13 |
| Z | 0.016 | 5.28 / 3.77 | +0.10 | −0.08 | 0.37 / 0.13 |
| F | 0.011 | 4.66 / 3.79 | +0.05 | −0.09 | 0.72 / 0.12 |
| NASAL | 0.112 | 3.39 / 3.85 | −0.08 | +0.12 | 0.03 / 0.14 |

- "English" = the word carries an English gloss in `normalized` (`फ़िल्म [Film]`).
- Lacks per L1 among the 10 confirmatory contrasts (`distances.csv`, `d_contrast_binary_tested` × 10): Bodo 8, Tamil 7, Assamese 6, Odia 6. The same speakers fill most L_s = 1 groups.
- R6 (length × L_s) and R7 (distance × C_w) address this but do not count.
- `v_w` absorbs the mean difficulty of a word, not a word × non-nativeness interaction.

Change.
- Primary H1 test at phone level, inside erroneous tokens: does the error fall on the target phone more often for L_s = 1 speakers than for L_s = 0 speakers, at matched position and manner class? Word length, frequency, loan status, language-model context and overall accentedness are constant within a token, so they cancel. Exact spec: proposed changes §5.2 (P1).
- One omnibus phone × L1 model for H1 as a whole (§5.3, O1): are the predicted (phone, L1) cells worse than the other cells, beyond phone and L1 main effects?
- Keep the proposal's Eq. 1 as a secondary word-level model (§5.4, W1) with phones × L, log f × L, English × L, scenario × L, a speaker "neutral-word" error rate × C_w, and speaker slopes for C_w and length.
- Specificity matrix and placebo phones (§5.5): each target set crossed with every L_s assignment. Transfer predicts the matched cell to be largest.
- The phone-level outcome must use unit-cost alignment (P-B4: feature costs pull substitutions onto predicted pairs, which would make P1 circular).

### F-B3. Target sets do not match the predicted substitution

SIB.
- Targets are s ʃ ʂ. All 5 L_s = 1 L1s are predicted ʃ → s (`predictions.csv`). /s/ is native for them.
- 80.7 % of SIB target tokens contain /s/ and no ʃ/ʂ (से, इस, उस, सब …). These tokens carry no prediction for the L_s = 1 group and add the frequency confound above.
- Change: SIB_SH, targets {ʃ} (ष is ʃ at `e2a2fd3`). The Bengali-type direction (s → ʃ) is a separate exploratory contrast SIB_S.

SCHWA.
- C_w = 1 if the G2P deletes any schwa, final or medial. The L1 coding (`schwa_coding.csv`) is about word-final obstruents. The test and the coding measure different things.
- C_w = 1 for 46 % of tokens; it is close to "the word ends in a consonant letter". Top types: और 2310, एक 1237, वह 1160, बहुत 1000, पर 951, यह 735. वह and यह are standardised spellings of spoken वो/ये (`docs/data.md`); their final consonant is not what the speaker said (F-M11).
- The predicted error is a final vowel or a split, not any word error. `e_t` does not look for it.
- Change: SCHWA_FINAL. Target = word whose surface form ends in an obstruent after a deleted final schwa. Outcome = within erroneous target tokens, the error is a final vowel insertion or a SPLIT (proposed changes §5.2.3). Tokens in a listed standardisation pair (वह/वो, यह/ये …; F-M11) are excluded.

NASAL.
- 5 types (में 2588, हैं 1787, नहीं 807, मैं 711, हूं 558) are 57 % of the 11,261 NASAL target tokens; the top 10 types are 67 %. हैं/है is number agreement, -ों/-ें are inflection, मैं/में is decided by the language model. The test is about a few closed-class words.
- Change: NASAL exploratory. If the team keeps it, use NASAL_LEX: lexical nasal vowels only, no inflectional ending, no है/हैं (§3).

F.
- The target is f only; the partner is pʰ. Where /pʰ/ or /f/ has [f]~[ɸ]~[pʰ] variants, the merger can go pʰ → f, which C_w(F) never counts. Bengali: "/f/ is variously realized [f ɸ pʰ]" (Dasgupta 2003: 360, cited in Khan 2010, JIPA 40: 221–225); PHOIBLE 177 (SPA Bengali) /pʰ/ → [ɸ]; 174 (Kashmiri) /pʰ/ → [f]; 2204 (Nepali) /pʰ/ → [ɸ]; 1197 (Bodo) /pʰ/ → [pɸʰ]. Four of the 10 F-lacking L1s.
- Change: see F-M3 (F exploratory).

VLEN.
- At `e2a2fd3` the G2P lengthens word-final ɪ ʊ to iː uː. Word-final high vowels then carry no length contrast in C_w, but ि/ी spelling choices still make `err_string` errors (P-B16).
- Change: VLEN targets exclude word-final high vowels.

### F-B4. L_s codings contradicted by allophone data and standard descriptions

FLAP.
- Hindi [ɽ] is close to an allophone of /ɖ/ (Ohala 1983; PHOIBLE 176, Hindi SPA, lists ɽ among the allophones of /ɖ/). The relevant question is whether the L1 has the phone [ɽ] after vowels, not whether a description lists /ɽ/.
- PHOIBLE's own `Allophones` column has [ɽ] for 4 inventories that the predicate scores as lacking: 174 Kashmiri (/ɖ/ → [ɽ …]), 2204 Nepali (/ɖ/ → [ɖ ɽ]), 1058 Tamil (/ʈ/ → [ʈ ɖ ɽ]), 8 Telugu (/ɖ/ → [ɖ ɽ]).
- Odia: "/ɖ ɖʱ/ have the near-allophonic intervocalic flaps [ɽ ɽʱ] in intervocalic position and in final position" (Wikipedia "Odia language", note 57; check against Ray 2003 and give the page). Nepali: Khatiwada 2009 (JIPA 39(3)) describes /ɖ/ as a flap after vowels (page to check; Wikipedia cites pp. 374, 377).
- So 5 of the 11 FLAP-lacking L1s (Odia, Nepali, Kashmiri, Telugu, Tamil) have [ɽ] where Hindi has it. Speakers of these L1s are not predicted to merge.
- Change: code FLAP by phone availability after vowels (PHOIBLE allophones plus a cited description). Odia, Nepali, Kashmiri, Telugu, Tamil → 0 or "uncertain" (excluded). Adjudicate Kannada, Malayalam, Marathi, Konkani with a cited page. If fewer than 2 L1s stay at 1, FLAP becomes exploratory.

VLEN.
- Gujarati: graded 0.5 (1725 lists i ɪ u ʊ; 2452 lists i u) → 0 under the tie rule. Cardona & Suthar (2003, in Cardona & Jain) and Mistry (1997) give no vowel length contrast; Wikipedia "Gujarati phonology" lists 8 vowels and says Sanskrit length is lost.
- Marathi: one inventory (RA 1766) lists iː uː əː → 0. Marathi has "almost no phonemic length distinction, even though it is indicated in the script" (Wikipedia "Marathi phonology"); check Pandharipande 1997 (in the reference list) for the page.
- Change: adjudicate both with page citations; expected value 1 for both.

SIB (direction, not L_s).
- Tamil 1058 (Keane 2004) lists [ʃ] as an allophone of /t̠ʃ/. Bodo 1197 lists /s/ → [ɕ ʃ s] and /z/ → [s̰ ʒ d̠ʒ z]. Both still have one category for Hindi s and ʃ (Bodo) or ʃ and tʃ (Tamil), so L_s = 1 can stay, but the predicted substitution "ʃ → s" is not justified for them. Fix the substitution text; the directional analysis (§5.5) must use L1-specific partners.

Why blocker: L_s cannot be changed after the tag. A test whose L_s = 1 group is half miscoded is invalid whatever the result.

## Major

### F-M1. The threshold change and ties

- Problem: 17 non-Hindi cells have graded L exactly 0.5. Changing "≥ 0.5" to "> 0.5" flipped all 17 (`sensitivity`): Bengali SIB; Gujarati F, FLAP, VLEN; Kannada Z; Konkani BREATHY, SIB, Z, VLEN, NASAL; Maithili SIB, FLAP, NASAL; Malayalam BREATHY, F; Sindhi NASAL; Urdu SIB. The L_s groups of 7 of 10 confirmatory contrasts changed. `docs/phonology.md` §5 justifies the change with 4 cells.
- The change was blind to ASR data, so it is not p-hacking. But a tie means the sources disagree evenly. Either resolution is a guess, and the guess was made with the resulting matrix in view.
- Change: ternary coding. graded > 0.5 → lack; graded < 0.5 → have; graded = 0.5 → tie, excluded from that contrast's primary model. Both tie resolutions go to robustness. Cells that the literature settles (Gujarati VLEN, Maithili SIB, Urdu SIB) go to `overrides.csv` with page citations before the tag.
- Not a problem (checked): dropping the Dhaka Bengali (2162, 2624) and Pakistani Sindhi (1148, 2437, 2508) inventories changes no binary cell once `ç` is fixed (F-M2). Merging inventories that share a source (Bhat 1968 in 263 and 1714; Ferguson & Chowdhury 1960 in 177 and 250; Nihalani 1995 in 1148 and 2437; Kaye 1997 for both Hindi 2542 and Urdu 2466) changes no binary cell. State both checks in `docs/phonology.md`.

### F-M2. `ç` (RA/SPA spelling of श) is not read as a sibilant

- Problem: `_sibilants()` counts ʃ ɕ ʂ only. `coarse()` keeps `ç` as its own glyph.
- Evidence: `ç` occurs in 15 selected inventories (`sensitivity`): Hindi 1728, Bengali 177 and 1711, Gujarati 1725, Kannada 1734, Kashmiri 1738, Konkani 1747, Maithili 1761, Malayalam 1762, Marathi 1766, Nepali 1772, Punjabi 1780, Sindhi 1786, Telugu 1791, Urdu 1797. It is absent from the RA inventories of the two L1s without /ʃ/ (Odia 1775, Assamese 1706). It is the palatal sibilant.
- Effect: no binary cell flips. Graded SIB changes: Hindi 0.3 → 0.1, Bengali 0.5 → 0.1, Kashmiri 0.33 → 0, Punjabi 0.33 → 0, Sindhi 0.25 → 0. Two statements in `docs/phonology.md` are false: "RA Hindi 1728 has no /ʃ/" (§2) and "Bengali … RA and SPA write it s" (§5). Consensus inventories lose ʃ for Marathi, Konkani, Punjabi, so `d_jaccard_*` (H2 robustness) are wrong.
- Change: treat a voiceless `ç` fricative as the palatal sibilant in `_sibilants()` and in `coarse()` (map to ʃ); regenerate; correct the two docs statements; add a check in `check_phonology.py`.

### F-M3. Z and F measure loan-word orthography more than L1 phonology

Problem.
- C_w comes from the nukta in `text`; e_t (string or phone) counts ज/ज़ and फ/फ़ as different. Whether an ASR writes the nukta is a property of its training transcripts.
- Target tokens are mostly English loans: F 71.9 % (फ़ोन, फ़ाइव, ऑफ़, फ़ोर, फ़्री …; फ़ाइव and फ़ोर are English number words from the named-entity task), Z 36.8 % (यूज़, ज़ीरो, बिज़नेस, इज़). So the Z and F tests mostly ask how an L1 group says English words and how each ASR spells them.
- Native Hindi speakers also vary: f and z are loan phonemes, often realised [pʰ] and [dʒ] (Ohala 1983; give the page). β3 then compares L_s = 1 speakers with a mixed group that also varies.
- SLM (Flege 1987, J. Phonetics 15: 47–65; Flege 1995) predicts that experienced L2 users learn "new" sounds (no L1 counterpart) better than "similar" ones. f and z are "new" for most lacking L1s; adult LAHAJA speakers use Hindi as their 2nd–4th language (Javed et al. 2024). The inventory gap is a weak predictor here.
- Bengali, Kashmiri, Nepali, Bodo have [f]/[ɸ] phones (F-B3).
- R8 (`strip_loan`) runs before the G2P in the prereg, so C_w(Z) = C_w(F) = 0 for every token; the robustness model cannot be fitted.
- Small groups: L_s = 1 target tokens Z 732 (195 types), F 601 (160 types).

Change.
- Z and F become exploratory "loan contrasts". Report them with the Hindi-L1 baseline: β3 against L_s = 0 non-natives and, separately, against Hindi-L1 speakers.
- If the team keeps them confirmatory: exclude English-glossed tokens; compute C_w on the un-stripped reference and strip nukta only on the e_t side in R8; add a precondition that the system writes nukta (overall count of hypothesis nukta characters ≥ 0.5 × overall reference count, pooled over all speakers, computed once); recode Bengali, Kashmiri, Nepali, Bodo F as ties.

### F-M4. The decision rule "≥ 5 of 10 after Holm"

- Holm controls the family-wise error under any dependence (Holm 1979). The problem is the count. DENT_RETRO and AFFRIC have the same L_s = 1 group. Z, F, FLAP, SIB, VLEN share Odia, Nepali, Tamil, Bodo, Assamese. One L1-level confounder can produce several "supported" contrasts; the count then overstates the evidence. Unequal power (2 L1s vs 11 L1s; 601 vs 12,747 target tokens) makes "half" depend on which contrasts the rule ≥ 2/≥ 2 admitted.
- No power analysis. §11 says non-significance is uninformative; then "H1 failed iff ≤ 4" is uninformative too.
- Change:
  - H1 as a scientific claim = one omnibus test (O1). No multiplicity.
  - Per-contrast tests (P1) with Holm = atlas and decision gate.
  - Confirmatory rule: after ties are removed, ≥ 2 lacking and ≥ 3 having non-native L1s, ≥ 10 lacking speakers, and simulated power ≥ 0.5 at OR = 2 (reference-only simulation before the tag, proposed changes §6.3). Contrasts below this are exploratory. K is fixed at the tag. A 2-L1 contrast (CORONAL_NE) stays confirmatory but carries an "L1-confounded" flag.
  - Gate: at least ⌈K/2⌉ contrasts supported.

### F-M5. Native speakers in the comparison group; Urdu controls

- "Native Hindi speakers also merge z/dʒ; the Hindi control group absorbs this in β1" (`contrasts.csv`, Z note) is wrong. β1 is the C_w effect for all L_s = 0 speakers: 10 Hindi-L1 speakers plus 9–17 non-native L1s.
- With natives inside L_s = 0, β3 mixes "L1 lacks c" with "non-native". The transfer claim needs L_s = 1 non-natives against L_s = 0 non-natives. R2 is that model, but it is robustness only.
- The 10 Hindi-L1 speakers live in 7 states, including Karnataka, Gujarat, Maharashtra, Punjab (`speakers.csv`). The 3 Urdu speakers live in Karnataka, Tamil Nadu and Telangana, where the local variety is Dakhini. Standard Urdu inventories (Hasan 1980, Kaye 1997) may not describe them, and Urdu (d = 0.05) has high leverage in H2.
- Change: primary H1 models use non-native speakers only. Hindi-L1 speakers give a reported native baseline per contrast. State the Dakhini caveat; H2 robustness without Urdu.

### F-M6. Primary system and training-data overlap

- The IndicConformer model card names no training data; its tokenizer is the IndicVoices tokenizer. LAHAJA read sentences are "as released by" IndicVoices and the extempore questions come from IndicVoices (Javed et al. 2024). The read text may be in the primary system's training data.
- Read share per L1 ranges 0.15 (Kashmiri) to 0.43 (Sindhi) (`speakers.csv`). A read-text advantage then differs by L1.
- "CTC output … is closest to the acoustics" is a claim: a CTC model trained on transcripts learns an implicit language model.
- Change: keep `indicconformer-600m-ctc` as primary (fixed now). Add scenario to every model and an extempore-only robustness model. A supported contrast is "robust" only if β3 > 0 also with `mms-1b-all`, whose training data do not include IndicVoices.

### F-M7. Confounds not controlled

| Confound | Evidence | Change |
|---|---|---|
| L1 = state = recording campaign | Each L1 is from 1–3 states; Assamese and Bodo all from Assam | `(1 + T | L1)`; L1 permutation; within-token design |
| Hindi exposure | Maithili speakers live in Bihar (Hindi belt); Sindhi in Gujarat/Rajasthan; no proficiency data | Speaker covariate `hindi_belt` (state in UP, MP, BR, JH, RJ, HR, DL, CG, UK, HP, CH) in W1; report |
| Age, gender | In metadata, unused | Covariates in W1 and H2 |
| Read vs extempore | Read share 0.15–0.43 by L1; prompts from IndicVoices | Scenario × L in W1; extempore-only robustness |
| Recording quality | Different devices and places by state | Per-utterance SNR from audio (WADA-SNR), computed before the tag, covariate in W1 |
| Region-specific words | Icebreakers ask about the speaker's state and district; named-entity task asks for places. DENT_RETRO: 944 L_s = 1 target types, 679 of them also said by L_s = 0 speakers | Robustness on word types said by both L_s groups |
| Education | Not in the HF release; the paper reports 12th grade to postgraduate | Limitation |

### F-M8. H2 design

- Hindi is in the H2 sample with d = 0.08. Native speakers have the lowest WER for reasons unrelated to inventories. d separates them; family (Hindi in Indo-Aryan) and region (Hindi speakers spread over 7 states) cannot. This favours M_D.
- d is constant within an L1. A speaker-level weighted regression with AIC treats 132 speakers as independent; AIC differences grow with within-L1 correlation. The informative n is 18 non-native L1s.
- Region from `native_state` is almost a relabelling of L1 (each L1 in 1–3 states). Family has one Sino-Tibetan L1 (Bodo), which LOLO cannot predict.
- d must be recomputed after the coding changes (F-B4, F-M1, F-M2).
- Change: non-native speakers only; L1-level outcome; leave-one-L1-out RMSE as the primary criterion, AICc of L1-level models secondary; d slope with a 95 % CI that excludes 0; content controls (speaker mean log frequency, English share, read share). Exact text in proposed changes §7.

### F-M9. Open researcher degrees of freedom

Fixed in the prereg: primary system, reference field, `nukta="keep"`, `digits="words"`, exclusions, Holm, seeds for H3 sampling.

Open or out of date:

| Choice | Status | Change |
|---|---|---|
| e_t | prereg: "op is C"; `align` now gives `err_string` and `err_phone` (P-B16) | Primary `err_phone`: spelling-only variants are not recognition errors, and z/dʒ, f/pʰ still differ under `nukta="keep"`. Cost: homophones (जाति/जाती) count as correct. `err_string` is robustness R7 |
| Tagger phonological level | `predicted_pairs` (union of all predicted pairs) do not count against the edit cap; δ = 0.75 was set so that every predicted pair passes | The prediction-free run (`predicted_pairs=frozenset()`) is primary for O3 and for any claim about level shares; the predicted-pairs run is sensitivity. Otherwise the "phonological" share grows by construction for the predicted error types, which L_s = 1 speakers are expected to make: the decomposition would partly restate H1. The gate does not use tags |
| Phone alignment cost | feature (default) or unit (P-B4) | Unit for every phone-level outcome; feature as robustness |
| SPLIT/MERGE | prereg uses `split_tau` default; fuzzy SPLIT no longer an op | Name the `align` version and parameters (`max_span=4`) |
| Hypothesis tokens the G2P repairs | prereg has no rule (P-B2) | Keep; e_t from `err_phone`; exclude from phone-level rows; report counts per system (pooled) |
| Latin-script hypothesis words | rough letter rules (P-B10) | Exclude tokens with a Latin hypothesis word from phone-level rows; robustness without |
| Word frequency | "Wikipedia dump, date recorded by W4" | Download before the tag; record file name and sha256 in `prereg/` |
| Speech rate | includes pauses | Keep; name it speaking rate |
| Convergence | fallback to Nelder–Mead, then `allFit` | Fixed simplification order (§5.6) |
| Ties in L_s | resolved as "have" | Ternary (F-M1) |
| Gate | count of supported contrasts | P1 count only; tagger thresholds k, δ do not enter the gate |
| Software | not named | R and lme4 versions recorded in `envs/` before the tag |
| G2P accuracy cited in §10 | "96–97 %" | Held-out 93.4 % (P-R1; now in `docs/pipeline.md`) |
| ष | the G2P writes ʃ since `0ee7455`; ORTH_SSA folds ष → श | SIB targets are ʃ only; the ʂ note in `contrasts.csv` is obsolete |

### F-M10. H3

- Group G (Bengali, Assamese, Odia) vs all other non-natives. The Dravidian L1s mark gender only in 3rd-person pronouns and verb agreement for human referents (Malayalam has no verb agreement); they have no arbitrary gender on inanimate nouns and no agreement on genitives or adjectives. Their speakers face the same task as G. Nepali and Maithili have reduced gender agreement (check with a cited source). The contrast G vs rest is blurred.
- H3b: r = 1 if the hypothesis is the gender counterpart. For a non-standard site the counterpart is the standard form, which a language model prefers; for a standard site the counterpart is non-standard. Any decoder with an implicit language model gives δ1 > 0 without a "repair" beyond its prior. The test cannot fail for an interesting reason.
- H3a: G is an L1-level variable (3 L1s, 24 speakers) in a model with only `(1|speaker)`.
- Feasibility (`h3sites`): 10,579 closed-list sites in `verbatim`; capped at 25 per speaker gives 3,184 sites for each of two annotators. के 2,625, की 1,481, का 1,174: half of all sites. के is often invariant (के लिए, के साथ, कर के), so many sites are "cannot judge" or trivially standard.
- Change: G' = L1s without arbitrary gender on inanimate nouns (as, bn, or, brx, ta, te, kn, ml; ne, mai after a cited check) vs the rest; `(1|L1) + (1|form)`; H3b as a system contrast (repair share higher for Whisper than for IndicConformer-CTC) and against a matched control (aː/iː substitutions at non-agreement sites); stratified sampling by form, at most 5 के sites per speaker. Exact text in proposed changes §8.

### F-M11. The `text` reference is standardised

- `text` = `normalized` with brackets removed; `normalized` standardises spoken forms (वो → वह, ये → यह, `docs/data.md`). A hypothesis that writes what the speaker said is an error. P-R2 asks for a `verbatim` robustness model.
- Evidence: scoring a perfect `text` hypothesis against `verbatim` gives 5.6 % WER (`docs/data.md`). `textverb` (100,127 `text` tokens, nukta ignored, pooled over all speakers): 94.72 % C, 3.78 % S, 1.37 % MERGE, 0.10 % D, 0.03 % SPLIT. Top substitutions `text` → `verbatim`: वह → वो 1,106; यह → ये 594; पर → पे 426; कर → के 189; बहुत → बहोत 103; छः → छे 102; न → ना 89; हैं → है 63. वह and यह are top SCHWA target types (1,160 and 735 tokens).
- Colloquial forms depend on region, so this error source can differ by L1.
- `verbatim` also records some productions of the predicted kind: हैं → है 63 (nasal loss), कर्नाटक → कर्नाटका 9, महाराश्ट्र → महाराश्ट्रा 8, केरल → केरला 7 (final vowel). Excluding every token that differs from `verbatim` would remove transfer events.
- Change: exclude only tokens whose `text`/`verbatim` pair is in a fixed list of colloquial or lexical standardisation pairs (`prereg/standardisation_pairs.csv`), made by W2 before the tag from the pooled table above, without L1 information. Pairs of a predicted type (nasal loss, final vowel, sibilant, aspiration, vowel length) are not in the list. Report the excluded count (pooled). H1 on `verbatim` is robustness R6. After the tag, `verbatim` deviations at target phones by L_s give a model-free, human-perception check of the speaker side (O4).

## Minor

### F-m1. Theory wording

- prereg §3: "Each L_s = 1 cell is such a two-to-one mapping." An inventory shows the absence of a category, not how listeners assimilate the Hindi sounds. PAM-L2 (Best & Tyler 2007) needs assimilation data to separate single-category from category-goodness assimilation. SLM-r (Flege & Bohn 2021, in R. Wayland (ed.), *Second Language Speech Learning*, CUP, 3–83) makes L2 input the main factor; input is unknown here.
- Change: "Each L_s = 1 cell is a candidate single-category assimilation, inferred from the inventory. L_s is a proxy; it ignores allophony (except where coded), L2 input and proficiency."

### F-m2. Citations without pages that decide a coding

- `schwa_coding.csv`: every row except Dogri lacks a page (`docs/phonology.md` §9 says so). Six L_s = 1 cells rest on them.
- Ohala 1983: ष = [ʃ] (SIB), ɽ allophony (FLAP), f/z variation among natives (Z, F). No pages.
- Missing sources: Dasgupta 2003 (Bangla, in Cardona & Jain, p. 360) for Bengali /f/; a synchronic Goan Konkani description (Katre 1966 is a historical work); Ray 2003 page for Odia flapping and final vowels; Khatiwada 2009 page for Nepali flapping.
- "ʋ → b for Bengali, Assamese, Odia (literature)" (prereg §12, `docs/phonology.md` §10) has no citation.
- Change: add pages before the tag, or mark the cell as a tie.

### F-m3. SCHWA graded values

- Telugu: native nouns can end in -m/-n (e.g. -am stems); final consonants are sonorants only. Graded 0.75, not 1 (binary unchanged). Check Krishnamurti & Gwynn 1985 for the page.
- Konkani and Maithili are flagged "uncertain" but coded 0 (have). Code them as ties (excluded).

### F-m4. Rule changes that are acceptable but must be declared

- Z predicate (dz beside dʒ keeps the contrast): moves Kashmiri, Konkani, Marathi from lack to have. It is inventory-only and follows PAM-L2 two-category assimilation. Add the old rule as a robustness variant.
- Tone rule: changes substitution text only, not L_s. No action.
- Bodo reassignment of PHOIBLE 1197 and 1714 from `boro1277`: correct and documented.

### F-m5. H2 wording

- "This would explain the Kannada and Malayalam result" (plan, proposal) is a narrative, not a test. d gives Malayalam 0.48, above Telugu 0.39 and Kannada 0.35. Keep the directional predictions of prereg §7; drop the "explains" sentence or make it one of the directional predictions.

## Checked, no change needed

- The derive script reproduces the committed CSVs from PHOIBLE at the pinned commit and checksum.
- Holm is valid under dependence; one-sided tests fit the directional predictions.
- Dogri coding from Ghai (1980) has page numbers for every segment and tone.
- The Bodo inventories reassigned from the Ethiopian Glottocode are Bodo of Assam (sources Bhat 1968, Bhattacharya 1977; tones, no ejectives).
- MMS-1b-all's Hindi vocabulary contains the combining nukta (U+093C), so Z/F can be scored for MMS.

## Sources consulted on the web (2026-10-18)

- Javed et al. 2024, arXiv 2408.11440 (LAHAJA): recruitment, IndicVoices prompts, models.
- huggingface.co/ai4bharat/indic-conformer-600m-multilingual: no training data listed.
- Wikipedia "Odia language" (phonology), "Marathi phonology", "Gujarati phonology", "Bengali phonology"; Khan 2010 (JIPA) via Cambridge Core for Dasgupta 2003: 360; Khatiwada 2009 (JIPA) via Cambridge Core and Wikipedia citations.
- Secondary pages are pointers. Each coding change needs the primary page before the tag.
