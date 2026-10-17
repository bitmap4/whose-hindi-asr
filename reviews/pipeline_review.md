# Adversarial review: W3 measurement pipeline

- Reviewed: `src/salproj/{hindi_phones,normalize,g2p,align,tagger}.py` (unchanged since `252232f`), `tests/`, `docs/pipeline.md`, and how `prereg/preregistration.md` (draft at `b394713`, §5, §8–§10) uses them.
- Inputs: synthetic word pairs and the G2P gold set only. No LAHAJA ASR output and no error statistic were used.
- Tests: `tests/test_redteam_pipeline.py`. 61 cases are `xfail(strict=True)`. Each reason starts with the finding ID below. `uv run pytest tests/test_redteam_pipeline.py -rx` lists them; add `--runxfail` to see the failures. When a bug is fixed, its case XPASSes and the suite fails: remove the marker then.

## Where the pipeline enters the analysis

- H1 (prereg §5): `e_t = 1` iff the reference token's op from `align()` is not `C`, after `normalize_orthographic(nukta="keep", digits="words")` on both sides. `C_w = c_w(g2p_word(normalised ref word))`. Exclusions: prereg §9.
- H3b: the same alignment on `verbatim`. H3a uses hand labels.
- The tagger feeds O3 (level shares) and the decision gate. Phone pairs feed the exploratory confusion analysis (prereg §12).

So a finding that changes `e_t`, `C_w` or the exclusions biases confirmatory H1/H3. A tagger finding biases O3, the gate and §12, not the H1 GLMM.

## Ranked list

| ID | Severity | Kind | Affects | Finding |
|---|---|---|---|---|
| B1 | blocker | bug | H1 `e_t`, H3b, prosody | Fuzzy SPLIT/MERGE wins a cost tie; a correct word next to an inserted or deleted short word becomes an error |
| B2 | blocker | bug | H1/H3 exclusions | One malformed or foreign hypothesis token makes `align()` raise; no pre-registered rule for it |
| B16 | major | bug | H1 `e_t` | `e_t` uses string equality; spellings with identical G2P phones count as errors |
| B5 | major | bug | H1 `C_w` (NASAL) | Anusvara convention depends on vowel length; gold disagrees on 9/34 NASAL words; ORTH rules change G2P output |
| B12 | major | bug | H3, H2 vs H1 | Two "minimal" normalisers disagree; `[uhh]` becomes a reference token |
| B3 | major | bug | O3, gate | Morph test absorbs word-final denasalisation, final epenthetic vowels and postposition swaps |
| B8 | major | bug | O3, gate | Predicted SCHWA errors (C# → Cu, Cɔ) can never be tagged phonological |
| B6 | major | bug | O3, gate | δ = 0.6 excludes predicted tʃʰ→s, dʒʱ→z, ɽʱ→r; ʋ→b is exactly at δ |
| B7 | major | bug | O3, gate | Edit cap depends on word length; L1s with several lacks are pushed to "lexical" |
| B10 | major | bug | R9 (Whisper), tagger | Latin-script loans: 13/47 lexicon entries disagree with the Devanagari G2P; ee/oo rules never fire |
| B4 | major | risk, reproduced | §12 confusions | Feature-weighted DP gives the substitution to the predicted pair when alignment is ambiguous |
| R1 | major | risk | G2P validity, prereg §10 | Gold is mostly Wiktionary module output; Z/F phones unvalidated; prereg cites 96–97 %, held-out is 93.4 % |
| B9 | minor | bug | H1 `C_w` (SCHWA) | Exception words have no `schwa_deleted` flag |
| B11 | minor | bug | tagger, §12 | ष/श spelling is a SIB "phonological" error |
| B13 | minor | bug | H1 `e_t` | Number words: years, nukta in हज़ार/करोड़, `²` crash, `digits="ascii"` default |
| B14 | minor | bug | NE tag | `-आबाद` ending never matches city names |
| B15 | minor | bug | tagger, `e_t` | व-glide and candra-o variants not normalised; homophones tagged orthographic |
| R2 | major | risk | NASAL, SCHWA, H3 | Reference field `text` standardises the speaker's forms |
| R3 | minor | risk | Z, F, FLAP | Nukta-dependent `C_w`; robustness R8 does not cover ड़/ढ़ |

## Confirmed bugs

### B1 (blocker). Fuzzy SPLIT/MERGE swallows correctly recognised words

Repro (`test_filler_insertion_keeps_neighbour_correct`, `test_ergative_deletion_after_long_word_is_deletion`):

```
align("घर गया", "घर अ गया")                    -> SPLIT(घर → घर अ, fuzzy), C
align("मैं दिल्ली गया", "मैं दिल्ली ए गया")       -> C, SPLIT, C
align("प्रधानमंत्री ने कहा", "प्रधानमंत्री कहा")  -> MERGE, MERGE, C
align("महाराष्ट्र में रहता", "महाराष्ट्र रहता")    -> MERGE, MERGE, C
```

- Expected: C + I (and C, D, C). jiwer counts 1 error. `align` marks one extra reference token wrong.
- Cause: the C+I path and a fuzzy SPLIT both cost 1. `rank` compares only the last move (I = 4, SPLIT = 1), so SPLIT wins. A word of m phones next to a word of n phones is absorbed when m/(n+m) ≤ `split_tau` = 0.25, so n ≥ 3m: a 1-phone filler (अ ए उ) next to any word of ≥ 3 phones; a 2-phone function word (है में ने को का की से भी) next to a word of ≥ 6 phones.
- Bias: `e_t = 1` for a correct word each time the ASR writes a filler or drops/adds a function word next to it. These events are more frequent for L2 speech, so the spurious rate differs by speaker group. Exposure depends on length, and length correlates with `C_w` (gold words with ≥ 6 phones, `C_w=1` vs `C_w=0`): DENT_RETRO 0.41 vs 0.20, BREATHY 0.43 vs 0.28, SIB 0.41 vs 0.26, AFFRIC 0.41 vs 0.28; but NASAL 0.12 vs 0.31, FLAP 0.15 vs 0.30, F 0.11 vs 0.30. This is a `C_w × L_s` term that `u_s` and `v_w` do not remove (R6 only partly). β3 is biased up for long-word contrasts and down for NASAL, FLAP, F. H3b: a deleted agreement site (का after a long noun) gets an "aligned" hypothesis word. The prosody split/merge rate is inflated.
- prereg §10 says G2P errors are independent of `L_s` because the G2P "sees only reference text". This is false: `align()` runs the G2P on hypothesis words for `concat_match` and the S tie-break.
- Fix: give fuzzy SPLIT/MERGE cost 1 + ε (for example 1.01), so C+I (cost 1) wins and S+I (cost 2) still loses; keep cost 1 for `string`/`phones` matches. Or forbid SPLIT (MERGE) when one hypothesis (reference) word equals the other side. Pre-register `split_tau`; add `split_tau=0` as a robustness model.

### B2 (blocker). A bad hypothesis token stops the utterance

Repro (`test_bad_hyp_token_does_not_crash_utterance`, `test_prereg_alignment_survives_bad_hyp_token`):

| Hypothesis token | Error |
|---|---|
| `कोी` (two vowel signs), `ा` (bare sign), `ं` | `G2PError` |
| `राम़` (nukta on म), `café`, `আমি` (Bengali script) | `G2PError` |
| `x²` | `ValueError` (`'²'.isdigit()` is true, `int('²')` fails) |
| `2.5` under `tag_pair` default `digits="ascii"` | `G2PError` on `.` |

- Under the prereg path (`digits="words"`), `कोी`, `ा`, `x²` still raise.
- Expected: the utterance aligns; the bad token becomes S or I with a flag.
- Bias: prereg §9 excludes reference words that raise `G2PError`. It has no rule for hypothesis words, and §9 freezes at the tag. Dropping the utterance removes the most garbled hypotheses. Garbled output is more likely for poorly recognised (L2) speech and for character-level CTC output (the primary system). This is selection on the outcome: β2 and β3 shrink towards 0, by a different amount per system (R9).
- Fix: in `align`, catch `G2PError`/`ValueError` per hypothesis word; use empty phones, cost 1 for S/I, flag `unscorable`. Pre-register in §9 that such tokens give `e_t = 1` and report their count per system × L1. Use `ch in "0123456789"` instead of `str.isdigit()` in `_script_runs` and `_NUM_RE`.

### B16 (major). `e_t` counts pure spelling variants as errors

Repro (`test_g2p_identical_variants_are_correct_under_prereg`): with prereg normalisation, `align` gives S for गुरु/गुरू, दुःख/दुख, ज्ञान/ग्यान, कृपा/क्रिपा, and स्कूल/`school`. `phones_of` is identical within each pair.

- Expected: C (orthographic noise must not enter `e_t`; plan.md "separate orthographic noise from real errors").
- Bias: no ORTH rule covers word-final ि/ी, ु/ू (neutralised by the G2P), visarga, ृ/रि, ज्ञ/ग्य, or script. Word-final ि/ी and ु/ू are VLEN targets, so an ASR spelling choice in a neutralised position becomes a VLEN error. Mostly noise in β1; differential if the spelling choice follows the speaker's vowel duration.
- Fix: pass `word_equal=lambda a, b: a == b or phones_of(a) == phones_of(b)` in the H1 alignment, or add ORTH rules for these cases. Phone identity also merges true homophones (जाति/जाती, a real error), so pre-register the choice and report the other as robustness.

### B5 (major). NASAL `C_w` follows a vowel-length convention, and ORTH rules change G2P output

Repro (`test_orth_equivalent_spellings_have_same_c_w_nasal`):

```
g2p दांत  = d̪ ãː t̪       gold /d̪aːnt̪/
g2p हिंदी = ɦ ɪ n d̪ iː    (VN after a short vowel)
g2p गान्धी = ɡ aː n d̪ʱ iː   normalize_orthographic → गांधी = ɡ ãː d̪ʱ iː
also शान्ति, आन्दोलन, पाण्डे (ORTH_NASAL_CLUSTER), अँधेरा → अंधेरा (ORTH_CHANDRABINDU)
```

- Expected: one convention. docs say the cluster rule gives "the same nasal consonant"; `test_orthographic_rules_preserve_g2p_where_claimed` tests only short-vowel words.
- Actual: anusvara gives Ṽ (`C_w(NASAL) = 1`) after a long vowel (दांत, गांधी, पांच, सांस) or before a fricative (संसार, हंस, अंश), and VN (`C_w = 0`) after a short vowel before a stop. Against the gold, `C_w` disagrees for 9 of 34 NASAL-positive words; every other contrast has 0 disagreements.
- Bias: misclassified `C_w` for a confirmatory contrast, not related to L1, so NASAL β3 shrinks towards 0. The prereg runs G2P after orthographic normalisation, so `C_w` is at least consistent across spellings; `tag_pair` uses minimal normalisation, so the tagger sees other phones than H1.
- Fix: choose before the tag. A: anusvara before a stop/affricate → homorganic nasal after any vowel (Wiktionary convention; removes 10 of the 13 gold errors). B: keep Ṽ, but count NASAL `C_w` only for Ṽ that is word-final or before a fricative/sonorant/vowel. Add a property test: every ORTH rule except NUKTA and YA_GLIDE keeps `phones_of` on a word list.

### B12 (major). Two minimal normalisers disagree

Repro (`test_minimal_drops_bracket_tags`, `test_wer_and_tagger_normalisers_agree`):

| Input | `data.normalize_min` (WER) | `normalize.normalize_minimal` (tagger) |
|---|---|---|
| `[uhh] ठीक है` | `ठीक है` | `uhh ठीक है` |
| `क्` + ZWJ + `ष` | `क् ष` (2 tokens) | 1 token |
| `2.5 किलो` | `2 5 किलो` | `2.5 किलो` |
| `३.५` | `३ ५` | `3.5` |

- Bias: prereg §8 aligns `verbatim` "tags removed, `normalize_minimal`", but `normalize_minimal` does not remove tags. Each `[uhh]` becomes a reference token that every system "deletes" (1464 `[uhh]` in `verbatim`); fillers are more frequent in L2 speech. Also H2 WER (`decode score`) and H1 `e_t` count different tokens.
- Fix: one normaliser used by `decode score`, `tag_pair` and the prereg. It removes `[...]` and deletes zero-width characters (no space).

### B3 (major). The morphosyntactic test absorbs phonological errors

Repro (`test_final_denasalisation_is_not_morph`, `test_short_postpositions_are_not_morph`, `test_final_o_epenthesis_is_not_morph`): `is_morphosyntactic` is true for

- final anusvara: नहीं/नही, में/मे, कहाँ/कहा, मैं/मै, हूँ/हू, क्यों/क्यो, हाँ/हा;
- one-consonant stem + vowel suffix: को/की, से/सा, तो/ता, थे/था, जो/जा (docs/pipeline.md says को/की is lexical);
- added final vowel: बस/बसो, नाम/नामा, दिन/दिना.

- Bias: precedence puts morphosyntactic above phonological. Word-final Ṽ are 16 of 34 NASAL gold words and include the most frequent ones (में हैं नहीं मैं). The predicted NASAL errors of Bodo, Kannada, Malayalam, Marathi, Tamil, Telugu go to "morphosyntax". Odia (in H3 group G) keeps the final vowel (SCHWA, C# → Cɔ, written ो): also "morphosyntax". O3 shares and the gate move away from phonology. H3a/H3b use hand labels, so they are not hit directly.
- Fix: apply the final-anusvara rule only to a list (है/हैं; open-class stem + ें/ों/ीं). Exclude closed-class words (में नहीं मैं हूँ कहाँ यहाँ वहाँ क्यों हाँ का की के को से तो जो ही भी) from the suffix test, or require a stem of ≥ 2 consonants. Report primary and any-tag shares.

### B8 (major). The SCHWA prediction is never tagged phonological

Repro (`test_final_u_epenthesis_is_phonological`, `test_epenthesis_is_one_phone_edit`):

```
बस → बसु      lexical   (hyp G2P b ə s uː: final ʊ lengthened; uː not in indel_ok)
किताब → किताबु lexical
बस → बसो      morphosyntactic (B3)
सड़क → सड़कु   2 edits   (hyp G2P re-deletes the medial schwa: s ə ɽ k uː vs s ə ɽ ə k)
```

- Bias: SCHWA is confirmatory; 6 L1s are predicted to add a final vowel. The predicted error is always lexical or morphosyntactic, so O3 and the gate undercount it. H1 `e_t` is not affected.
- Fix: a SCHWA detector: hypothesis = reference + one final vowel, or reference with an inherent schwa restored → add `phonological`. When aligning a hypothesis word, do not apply final lengthening or schwa deletion to it (or align against the underlying form with zero-cost optional ə).

### B6 (major). δ excludes some predicted substitutions and the δ sweep is not neutral

Repro (`test_predicted_substitutions_are_feature_small`, `test_aspirated_affricate_to_fricative_is_phonological`): छत → सत (tʃʰ → s, one edit) is lexical.

| Predicted pair | cost | δ=0.4 | 0.5 | 0.55 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|
| ʈ→t̪, ʃ→s | 0.25 | yes | yes | yes | yes | yes |
| pʰ→p, bʱ→b, Ṽ→V | 0.15 | yes | yes | yes | yes | yes |
| ɽ→ɖ | 0.50 | no | yes | yes | yes | yes |
| tʃ→s, z→dʒ, f→pʰ, ɽ→r | 0.55 | no | no | yes | yes | yes |
| ʋ→b | 0.60 | no | no | no | yes | yes |
| tʃʰ→s, dʒʱ→z, ɽʱ→r | 0.70 | no | no | no | no | yes |

- Bias: Assamese/Bodo AFFRIC errors on छ झ and FLAP errors on ढ़ are lexical. A δ sweep down to 0.5 removes AFFRIC, Z, F, FLAP, V_B and keeps DENT_RETRO, ASP, BREATHY, SIB, VLEN, NASAL. The tagger docstring says δ = 0.6 admits affricate/fricative manner changes; not for aspirated or breathy affricates.
- Fix: tag a substitution phonological if `sub_cost ≤ δ` or the pair is a (target, partner) pair in `prereg/contrasts.csv`. Report the δ sweep per contrast. Keep no predicted pair at exactly δ.

### B7 (major). The edit cap depends on word length

Repro (`test_phonological_tag_does_not_depend_on_word_length`): चाट → सात lexical, चटनी → सतनी phonological (same two predicted edits). भाग → पाक lexical, भागना → पाकना phonological.

- Cause: `n ≤ min(k, max(1, ⌊n_ref/2⌋))` allows 1 edit for words of ≤ 3 phones and 2 for longer words.
- Bias: gold words with ≤ 3 phones: NASAL 0.47, ASP 0.28, all words 0.15. L1s that lack several contrasts (Assamese, Bodo, Tamil) make two predicted substitutions in one short word, which then becomes lexical. The phonological share drops most for the L1s with the most predicted transfer.
- Fix: use a rate (`n / n_ref ≤ 0.5`) without the absolute k, and do not count predicted pairs against the cap. Add word length to any model of tag shares.

### B10 (major for Whisper and the tagger). Latin-script loan words

Repro (`test_english_lexicon_matches_devanagari`, `test_latin_long_vowel_digraphs`):

| Latin | Devanagari | Latin phones | Devanagari phones | Tag |
|---|---|---|---|---|
| bank | बैंक | b ɛː ŋ k | b ɛ̃ː k | lexical |
| internet | इंटरनेट | ɪ n ʈ … | ɪ ɳ ʈ … | phonological |
| friend | फ्रेंड | f r eː n ɖ | pʰ r ẽː ɖ | lexical |
| family | फैमिली | f … | pʰ … | phonological (F) |
| please | प्लीज | … z | … dʒ | phonological (Z) |

- 13 of 47 lexicon entries checked differ from their usual Devanagari spelling. Letter rules collapse double letters before the `ee`/`oo` rules: zoom → z ɔ m, fees → f eː s, need → n eː ɖ, coffee → k ɔ f.
- Bias: under prereg `e_t`, स्कूल/`school` is an error anyway (B16). In the tagger and §12, a script choice becomes an F, Z, NASAL or n/ɳ confusion. Whisper (R9) writes some English words in Latin; if its choice depends on accent, the effect is differential.
- Fix: transliterate Latin hypothesis tokens to Devanagari before scoring; store the lexicon as Devanagari spellings and run the same G2P; apply digraph rules before collapsing doubles. Report the Latin-token share per system × L1.

### B9 (minor). SCHWA `C_w` misses exception words

Repro (`test_schwa_c_w_for_exception_and_numeral`): `c_w(..., "SCHWA") = 0` for सिंह, दोपहर, राजमहल, धनवान, जनमत (the exception path sets only `exception`) and for `25`. Numerals are excluded by prereg §9; सिंह is frequent in names. Fix: store flags with exceptions, or define SCHWA `C_w` from the phones against the underlying form.

### B11 (minor). ष/श spelling counts as a sibilant error

Repro (`test_ssa_sha_spelling_is_orthographic`): भाषा → भाशा, विशेष → विशेश, वर्ष → वर्श are phonological in every nukta mode (ʂ↔ʃ = 0.25) and `e_t = 1`. `prereg/contrasts.csv` says "ʂ counts as ʃ". Fix: ʂ↔ʃ cost 0 and orthographic in the tagger, or G2P ष → ʃ with a `ssa` flag.

### B13 (minor). Numbers

Repro: `normalize_orthographic("1947", digits="words")` = एक हज़ार नौ सौ सैंतालीस; spoken years are उन्नीस सौ सैंतालीस (1 S + 2 I). Generated words carry nukta: reference "एक हजार" vs hypothesis "1000" gives S on हजार (z vs dʒ: `e_t = 1` on an AFFRIC/VOICING word). `x²` raises (B2). `tag_pair` default `digits="ascii"`: "1,00,000" → 3 tokens (`test_grouped_number_is_one_token`), "2.5" raises. Fix: write number words in the reference's nukta convention or compare number-derived tokens with nukta stripped; accept the year reading for 1100–2099; make `tag_pair` default `digits="words"`.

### B14 (minor). NE heuristic

Repro (`test_abad_cities_are_named_entities`): `ne_source("अहमदाबाद")` is None (also इलाहाबाद, मुरादाबाद). The ending `आबाद` uses the independent vowel; the names end in the sign form `ाबाद`. Fix: add `ाबाद`.

### B15 (minor). Unnormalised variants and homophones

हुआ → हुवा and जाओ → जावो are lexical (ʋ insertion); डॉक्टर → डोक्टर is phonological (ɔ↔oː 0.31); जाति → जाती is orthographic (same phones after final lengthening, but different words). Fix: ORTH rule for the व glide; optional ॉ → ो rule as sensitivity; a separate `homophone` tag.

## Risks

### B4 (major, reproduced). The alignment cost chooses which contrast gets the substitution

Repro (`test_contrast_pairs_do_not_depend_on_cost_function`): ट्रक → तक. Weighted DP: ʈ→t̪ + r deleted (a DENT_RETRO pair). Unit cost: r→t̪ + ʈ deleted. Synthetic /s tʃ aː/ → /ʃ aː/: weighted s→ʃ (SIB), unit tʃ→ʃ (AFFRIC).

- Bias: when a word has a deletion and a substitution, the DP pairs the most similar phones; the predicted pairs are the cheapest (0.15–0.25). §12 (direction of substitutions) and any phone-level extension of H1 then count more predicted pairs than the data support. The word-level S tie-break and fuzzy SPLIT/MERGE use the same costs. H1 `e_t` is not affected.
- Fix: also count confusions under unit cost, or enumerate co-optimal unit-cost alignments and give each pair weight 1/k. Report the share of tokens whose pairing changes with the cost function. Or fit the costs on Hindi-L1 control speakers only.

### R1 (major). Gold-set validity

- 402 of 446 Wiktionary entries use a bare `{{hi-IPA}}` (no respelling), so their IPA is Module:hi-pron's rule output from the same spelling. Agreement is rule against rule, with shared failure modes (schwa at morpheme boundaries).
- All 16 Z and 9 F gold items accept both variants (z|dʒ, f|pʰ), and `evaluate` scores the closest variant. The contrast phones of Z and F are not validated; ASP and AFFRIC are ambiguous in 15 and 16 items for the same reason.
- 3 `EXCEPTIONS` keys are gold items (सिंह, दोपहर in dev; मुँह in test).
- The list is hand-picked and type-level, not token-weighted.
- prereg §10 cites "G2P word accuracy 96–97 %". The held-out estimate is 93.36 % (docs/pipeline.md); 96–97 % includes changes made after test inspection.
- Fix: two annotators label a token-weighted sample of reference words (reference text only, allowed before the tag); report per-contrast `C_w` accuracy; cite 93.4 % in §10.

### R2 (major). Reference field

`text` standardises spellings (`वो`→`वह`, `चलाए`→`चलाएँ`, docs/data.md). It adds nasalisation and standard forms that the speaker may not have said. NASAL `C_w`, SCHWA and `e_t` are then measured against a repaired reference, and a faithful hypothesis is an error. Fix: pre-register H1 on `verbatim` (tags removed, B12) as a robustness model for NASAL and SCHWA.

### R3 (minor). Nukta-dependent `C_w`

Z, F and FLAP `C_w` depend on the nukta in `text`. R8 (`strip_loan`) keeps ड़/ढ़, so it does not test FLAP; add `strip_all`. Phone pairs of orthographic tokens still contain z→dʒ, so §12 confusions must exclude tokens tagged orthographic or use normalised text.

## Checked, no problem found

- Precomposed nukta letters (U+0958–U+095F): NFC handling is consistent in `normalize`, `g2p` and `tagger`.
- `ORTH_YA_GLIDE` does not fire on word-initial ये, समय, राय. `LOAN_VARIANTS` pairs have identical phones.
- Type-level `C_w` agrees with the gold for DENT_RETRO, BREATHY, SIB, FLAP, VLEN and V_B.
- `align_phones` tie-breaking is deterministic.
