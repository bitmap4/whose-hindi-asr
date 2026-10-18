# Pipeline (W3): normalisation, G2P, alignment, error tagging

Owner: W3. Code: `src/salproj/{hindi_phones,normalize,g2p,align,tagger}.py`. Tests: `tests/`.
All tests use synthetic examples. No LAHAJA ASR output was used to build or tune any part.

## Usage

```python
from salproj.tagger import tag_pair, TaggerConfig

al, tags = tag_pair("मेरा नाम राम है", "मेरी नाम राम हैं", TaggerConfig(nukta="keep"))
for t in tags:
    print(t.ref_word, t.hyp_words, t.op, t.primary, sorted(t.tags))
```

`tag_pair` applies minimal normalisation (`digits="words"` by default), aligns words and phones, and tags each token.
Use `align.align` and `tagger.tag_alignment` to set other options.

Flow: text → `normalize_minimal` → `align` (word DP, exact SPLIT/MERGE, phone DP on G2P output) → `tag_alignment`.

No text makes `align` or `tag_pair` raise. The G2P runs in lenient mode there. Words it had to repair are flagged (`ref_malformed`, `hyp_malformed`); the reference token still gets an op. `g2p_word` itself stays strict by default.

### Single minimal normaliser (note for W1)

`normalize.normalize_minimal` is the single minimal normaliser of the project. `data.normalize_min` (owned by W1) should import it, so that WER (`decode score`), `tag_pair` and the pre-registered H1 path count the same tokens. Until then, `data.normalize_min` differs in three ways (3 red-team cases stay xfail with this reason):

| Input | `data.normalize_min` | `normalize_minimal` |
|---|---|---|
| zero-width character | → space (splits a word) | deleted |
| decimal `2.5` | `2 5` | `2.5` |
| Devanagari digits | kept | → ASCII |

## 1. Phone inventory (`hindi_phones.py`)

| Class | Symbols |
|---|---|
| Stops | p pʰ b bʱ · t̪ t̪ʰ d̪ d̪ʱ · ʈ ʈʰ ɖ ɖʱ · k kʰ ɡ ɡʱ · q (loan) |
| Affricates | tʃ tʃʰ dʒ dʒʱ |
| Fricatives | f z x ɣ ʒ (loan) · s ʃ ʂ ɦ |
| Nasals | m n ɳ ɲ ŋ |
| Liquids, glides | r ɽ ɽʱ l ʋ j |
| Oral vowels | ə aː ɪ iː ʊ uː eː ɛː oː ɔː · ɛ ɔ (loan, ॅ ॉ) |
| Nasal vowels | each oral vowel + U+0303 (ə̃ ãː ĩː ẽː …) |

- `ʂ` stays in the inventory for PHOIBLE comparison, but the G2P writes ष as `ʃ` (see §3).
- Symbols are stored in NFD, as in PHOIBLE. `canon()` converts input. `features()` and `is_phone()` accept NFC input too.
- Project choices: aspiration `ʰ`, breathy voice `ʱ`, affricates `tʃ dʒ`. `to_phoible()` gives the PHOIBLE 2.0 spelling (`bʱ→b̤`, `tʃ→t̠ʃ`, `dʒʱ→d̠ʒ̤`, `n→n̪`).
- `र` is `r` (PHOIBLE SPA, UPSID and EA inventories). The tap [ɾ] in Wiktionary is mapped to `r`.
- `feature_tags(sym)` returns a flat tag set: place, manner, voiced or voiceless, aspirated, breathy, retroflex, sibilant, obstruent or sonorant, loan. For vowels: height, backness, rounded, long or short, nasal or oral.

## 2. Normalisation (`normalize.py`)

`normalize_minimal(text, digits="ascii")` applies these steps in order:

1. NFC. Nukta letters come out decomposed (base + U+093C), because U+0958..U+095F are composition exclusions.
2. Bracket tags (`[uhh]`, `[noise]`) are removed. Each removal is counted as `MIN_BRACKET_TAG`.
3. Zero-width characters (ZWJ, ZWNJ, ZWSP, WJ, BOM, soft hyphen) are deleted without a space. Each word affected is counted as `MIN_ZERO_WIDTH`.
4. Devanagari digits → ASCII (`digits="keep"` turns this off). Commas between digits are deleted, so `1,00,000` is one token.
5. `digits="words"` spells ASCII numbers in Hindi words with Indian grouping: `1,00,000` → एक लाख; `2.5` → दो दशमलव पाँच; `50%` → पचास प्रतिशत. 1100–1999 are read as hundreds (1947 → उन्नीस सौ सैंतालीस, 1500 → पंद्रह सौ). हजार is written without nukta. Numbers with more than 9 digits or a leading zero are read digit by digit. Only ASCII digits count as digits; `²` and other scripts' digits do not.
6. Each Unicode P\* or S\* character becomes a space, including । and ॥. Hyphens split words (धीरे-धीरे → धीरे धीरे). A decimal point between two ASCII digits is kept.
7. Latin script is lower-cased. Whitespace is collapsed.

`normalize_orthographic(text, nukta="keep", digits="ascii", rules=None)` applies the minimal level, then the rules below in order. `rules=None` means `DEFAULT_RULE_IDS`, which is every rule except the opt-in ORTH_CANDRA_O. The function returns `NormResult(text, fired=[RuleFiring(rule, before, after)])`, including the minimal-level firings. `NormResult.counts()` gives the firings per rule, which is the measure of orthographic noise. `orth_word(word, nukta, rules)` applies the rules to one word.

| Rule | Change | Examples |
|---|---|---|
| ORTH_NUKTA | `keep` (default): no change. `strip_loan`: delete the nukta on क ख ग ज फ झ य, keep it on ड़ ढ़. `strip_all`: delete every nukta | ज़्यादा → ज्यादा; फ़ोन → फोन |
| ORTH_CHANDRABINDU | ँ → ं | माँ → मां; गाँव → गांव |
| ORTH_NASAL_CLUSTER | homorganic nasal + virama + stop or affricate without nukta → anusvara. No change for geminates (न्न, म्म) or nasal + sonorant (न्ह, न्य) | हिन्दी → हिंदी; सम्बन्ध → संबंध; ठण्डा → ठंडा |
| ORTH_FINAL_VIRAMA | delete a word-final virama | जगत् → जगत |
| ORTH_YA_GLIDE | after a vowel, final यी/ये (± nasal sign) → ई/ए. ये before गा/गी/गे → ए. A word-initial ये does not change | गयी → गई; लिये → लिए; जायेगा → जाएगा |
| ORTH_LOAN_VARIANT | curated variant table (`LOAN_VARIANTS`) | मारकेट → मार्केट; प्रोगराम → प्रोग्राम |
| ORTH_VA_GLIDE | ु/ू + वा → ु/ू + आ; word-final ा + वो → ाओ. दावा and रावण do not change | हुवा → हुआ; जावो → जाओ |
| ORTH_NUMBER_VARIANT | हज़ार → हजार (the form `number_to_hindi` writes) | एक हज़ार = 1000 |
| ORTH_SSA | ष → श. Standard Hindi says [ʃ] for both (prereg contrasts.csv: "ʂ counts as ʃ") | भाषा → भाशा |
| ORTH_CANDRA_O | opt-in, sensitivity only (it changes pronunciation): ॉ/ऑ → ो/ओ | डॉक्टर → डोक्टर |

No default orthographic rule changes G2P output.

- `tests/test_normalize_g2p.py` checks `phones_of(orth(x)) == phones_of(x)` for every example of every default rule.
- The G2P applies the convention rules (YA_GLIDE, VA_GLIDE, NUMBER_VARIANT, SSA, and the others in `G2P_CANONICAL_RULE_IDS`) to the spelling before conversion.
- For CHANDRABINDU, NASAL_CLUSTER, FINAL_VIRAMA, LOAN_VARIANT and SSA, the test also checks that the phones are the same with that canonicalisation turned off. These rules are pronunciation-neutral without help from the G2P.

Nukta is a phonological question (z/dʒ is a predicted Assamese contrast), so the default is `keep`. W4 must run both `keep` and `strip_loan` and report how sensitive the results are.

## 3. G2P (`g2p.py`)

`g2p_word(word, use_exceptions=True, strict=True, underlying=False, canonicalize=True) -> G2PResult(word, phones, flags)`. The output is a phonemic citation form made of inventory symbols.

Rules, in order:

0. Spelling canonicalisation with the orthographic rules in `G2P_CANONICAL_RULE_IDS` (see §2).
1. Exception lexicon (`EXCEPTIONS`, 9 entries; flag `exception`). It covers compounds whose schwa is lost across a morpheme boundary (राजमहल, जनमत, धनवान, दोपहर) and lexicalised forms (सिंह /sɪŋɡʱ/, मुँह /mũːɦ/). An exception also gets `schwa_deleted` when its listed form has fewer ə than its underlying form (review B9).
2. Segmentation. A bare consonant gets an inherent schwa. Nukta consonants map to q x ɣ z f ʒ ɽ ɽʱ. ज्ञ → ɡj. ृ/ऋ → rɪ. ॐ → oːm. ष → ʃ (flag `ssa`).
3. Nasal signs. There is one convention for anusvara and chandrabindu, with no dependence on vowel length (review B5, option A):
   - Before a stop or affricate, the sign is the homorganic nasal consonant (m n ɳ ɲ ŋ), and the vowel stays oral: दांत /d̪aːnt̪/, चाँद /tʃaːnd̪/, हिंदी /ɦɪnd̪iː/.
   - Everywhere else (before a fricative, sonorant or vowel, or at word end), the sign nasalises the vowel: हंस /ɦə̃s/, में /mẽː/, माँ /mãː/.
   - Consequence: NASAL `C_w` is 1 only for nasal vowels in these other positions.
4. Schwa deletion, after Ohala (1983) and Narasimhan, Sproat & Kiraz (2004, *Int. J. Speech Technology* 7:319–333). The morphological analyser of that paper is not implemented.
   - (a) The word-final inherent schwa is deleted. It is kept in monosyllables, and after a consonant cluster that ends in j, r or l (सत्य /sət̪jə/).
   - (b) Scanning right to left, an inherent oral schwa is deleted in the context V C _ C V. A deletion protects the schwa to its left: समझना /səmədʒʱnaː/, कमला /kəmlaː/.
5. Visarga: word-final → ɦ. Word-medial visarga is dropped (दुःख /d̪ʊkʰ/).
6. Word-final ɪ ʊ → iː uː in words with more than one vowel (व्यक्ति /ʋjəkt̪iː/). कि keeps /kɪ/.

Modes:

- `strict=False`, also available as `safe_g2p` / `safe_phones_of`, never raises. It repairs or skips what it cannot read:
  - a stray vowel sign becomes an independent vowel;
  - a stray nasal sign or virama is skipped;
  - an unsupported nukta gives the base consonant;
  - accented Latin becomes ASCII;
  - other scripts and non-ASCII digits are skipped, and a skipped character ends a run (`2.5` → दो, पाँच).

  It sets the flag `malformed`. The phones may be empty.
- `underlying=True` returns the form before schwa deletion and final lengthening, without exceptions: बस /bəsə/, बसु /bəsʊ/.

Flags: `schwa_deleted`, `final_schwa_kept`, `nukta`, `ssa`, `visarga`, `final_vowel_lengthened`, `exception`, `code_mixed`, `latin_lexicon`, `latin_rules`, `numeral`, `mixed_script`, `malformed`. Numerals carry the flags of their number words.

- Latin tokens (code-mixed English): `ENGLISH_LEXICON` maps 59 common words to their usual Devanagari spelling, written without nukta as in most Hindi text (bank → बैंक, friend → फ्रेंड, please → प्लीज). The Devanagari G2P then gives the phones, so a Latin token and its Devanagari spelling always agree (review B10).
- Other Latin words use ordered letter rules (`sh→ʃ`, `th→t̪ʰ`, `ee→iː`, `oo→uː`, `t→ʈ`, `d→ɖ`, `a→ɛ`; a doubled consonant letter is one phone; silent final e). The output is an approximation and is marked `code_mixed`. Latin tokens are not transliterated to Devanagari before scoring.
- Digit strings are spelled with `number_to_hindi` (flag `numeral`).

### Gold set and accuracy

- File: `tests/fixtures/g2p_gold.tsv`. It has 426 words in 12 categories: schwa contexts, final clusters, conjuncts, nukta, nasal, visarga, ऋ, loans, compounds, inflected forms, place names, common words.
- The word list (`g2p_gold_candidates.tsv`) was written by hand from general knowledge, not from LAHAJA.
- Source: English Wiktionary, Hindi section, phonemic `/…/` form, fetched 2026-10-17. Each item has a revision URL (`oldid`). The raw templates and expansions are in `g2p_gold_raw.jsonl`. Builder: `tests/fixtures/build_g2p_gold.py`.
- Mapping from Wiktionary to project symbols:
  - NFD; delete `. ˈ ˌ` and the tie bar
  - `ɑ→a`, `ɾ→r`, `æ→ɛː`
  - geminate affricate written `t̪.t͡ʃ` → `tʃ tʃ`
  - `ʂ → ʃ` (ष; Wiktionary's phonetic form is [ʃ])
  - ज्ञ written `/d͡ʒɲ/` → `ɡj` (Wiktionary's own phonetic form is [ɡj])
  - optional `ᵊ` or `(x)` → two accepted variants
  - If an entry lists several phonemic forms, the closest one is scored.
  - 1 item (ज़्यादा) was dropped because its hand-written IPA is outside the inventory.
- Split: fixed by SHA-1 of the word, dev 200 and test 226. Rules were developed on dev only.
- Metric: PER = Σ unit-cost edit distance / Σ gold phones. Word accuracy = exact match with any variant.
- Command: `uv run python -m salproj.g2p [--split dev|test] [--failures]`.

**Primary figure (held out): word accuracy 93.36 %, PER 1.89 % (test split, n = 226, first run on test before any test-informed change).** Only this row is an unbiased estimate. Cite it, not the later rows. prereg §10 currently cites 96–97 %, which includes changes made after test inspection.

| Evaluation | n | PER | Word acc. |
|---|---|---|---|
| **Test, held out (first run on test, before any test-informed change)** | 226 | **1.89 %** | **93.36 %** |
| Test, after 2 test-informed changes (final ɪ/ʊ lengthening, मुँह) | 226 | 1.17 % | 96.46 % |
| Dev, current code (after the review fixes) | 200 | 0.99 % | 97.50 % |
| Test, current code (no longer held out) | 226 | 1.44 % | 96.02 % |
| All, current code | 426 | 1.23 % | 96.71 % |

The review fixes changed accuracy on test: the single nasal convention (B5) and ष → ʃ (B11) took test word accuracy from 96.46 % to 96.02 %.

Current per-category word accuracy (all 426 items):

| Category | Result |
|---|---|
| schwa | 80/80 |
| cluster_final | 34/34 |
| nukta | 35/35 |
| conjunct | 70/71 |
| common | 70/71 |
| loan | 27/27 |
| inflection | 31/32 |
| place | 14/15 |
| nasal | 30/38 |
| compound | 10/12 |
| ऋ | 8/8 |
| visarga | 3/3 |

The 14 remaining errors:

- 11 are a nasal-sign convention difference. Wiktionary writes chandrabindu as a nasal vowel even before stops (आँख /ãːkʰ/, पाँच /pãːtʃ/). It writes anusvara as a nasal consonant even before fricatives (संसार /sənsaːr/, हंस /ɦəns/). It is not consistent (गेंद /ɡẽːd̪/, क्योंकि /kjõːkiː/). Wiktionary therefore depends on which sign is written, and it is not consistent within one sign. Our convention cannot depend on the sign, because ORTH_CHANDRABINDU would then change G2P output.
- 3 are schwa errors at a morpheme boundary (राष्ट्रपति, जन्मदिन, अहमदाबाद). पहुँचना also keeps a schwa after the inserted ɲ.

What the gold set does not validate:

- All 16 Z gold items and all 9 F gold items list both variants (z | dʒ, f | pʰ), and the scorer takes the closest variant. **The Z and F gold items therefore do not validate the z/f phones.** The same holds for the ASP and AFFRIC items that list two variants.
- 402 of 446 Wiktionary entries use a bare `{{hi-IPA}}`, so their IPA is the output of a rule module applied to the same spelling.
- सिंह, दोपहर and मुँह are both gold items and exception keys.

### Hand check against a non-Wiktionary source (review R1)

- Sample: 6 gold words per confirmatory contrast with `C_w = 1` (DENT_RETRO, BREATHY, SIB, AFFRIC, Z, F, FLAP, VLEN, NASAL, SCHWA), drawn in random order (seed 20261018). Words that are not dictionary headwords (mostly inflected forms) were skipped. F had only 5 headwords, so n = 59.
- Source: McGregor, *The Oxford Hindi-English Dictionary* (1993), DSAL web edition, accessed 2026-10-18. Its romanisation omits silent inherent vowels (samajhnā) and marks ṭ ḍ ṛ ś ṣ z f ā ī ū and nasalisation.
- W3 judged by hand whether the G2P agrees with the source on the contrast of each row.
- Files: `tests/fixtures/g2p_contrast_check.tsv` (judgements) and `tests/fixtures/sample_contrast_check.py` (sampling).

| Contrast | Agree | Contrast | Agree |
|---|---|---|---|
| DENT_RETRO | 6/6 | FLAP | 6/6 |
| BREATHY | 6/6 | VLEN | 5/6 |
| SIB | 6/6 | NASAL | 6/6 |
| AFFRIC | 6/6 | SCHWA | 5/6 |
| Z | 6/6 | F | 5/5 |

Total: 57/59 (96.6 %).

Disagreements:

- मृत्यु: McGregor has a short final u; the G2P lengthens it (rule 6). The same rule-6 difference appears in व्यक्ति and स्थिति, but final vowel length is not the contrast of those rows.
- बहन: McGregor bahn; G2P and Wiktionary bəɦən.

Limits of the check:

- Z and F agree only in the sense that the spelling ज़/फ़ is z/f in the dictionary. This is not evidence about what speakers say.
- McGregor's ṃ does not separate a nasal vowel from a nasal consonant, so NASAL agreement means only that nasalisation is present.
- SIB agreement for ष counts ṣ as ʃ.
- One rater, no κ.

Caveat: Wiktionary's Hindi IPA is generated by a rule module (Module:hi-pron) from respellings that editors often adjust by hand. Agreement therefore measures agreement with a curated reference. It is not a measure against independent narrow transcription.

## 4. Alignment (`align.py`)

`align(ref, hyp, g2p=safe_g2p, max_span=4, split_tau=0.25, word_equal=None, cost="feature", nukta="keep")`.

Word level: dynamic programming with these moves and tuple costs:

| Move | Cost tuple |
|---|---|
| C | (0, 0, 0) |
| S | (1, 1, d) |
| D | (1, 1, 0) |
| I | (1, 0, 0) |
| SPLIT (1 ref ↔ 2..4 hyp) | (1, 1, 0) |
| MERGE (k = 2..4 ref ↔ 1 hyp) | (1, k, 0) |

- Costs are summed along the path and compared lexicographically over the whole path (review B1):
  1. edit moves;
  2. reference tokens that are not C;
  3. Σ d over substitutions, where d is the normalised phone distance, so equal-error paths pair phonetically close words.

  Remaining exact ties are broken by the last move in the order C, SPLIT/MERGE, S, D, I.
- SPLIT and MERGE need an exact concatenation match: equal strings without spaces (`string`) or equal G2P phones (`phones`).
- A fuzzy match (phone distance / longer length ≤ `split_tau`) is never an op. It is a diagnostic `TokenAlignment.fuzzy = ("split", hyp indices)` or `("merge", ref indices)` on S tokens whose neighbours are insertions or deletions. A filler or a dropped function word next to a correct word therefore stays C + I or C + D.
- Two error definitions per reference token (review B16). The pre-registration chooses one; W3 does not.
  - `err_string` = 1 iff op ≠ C (string equality after the caller's normalisation).
  - `err_phone` = 1 iff the phones of the aligned hypothesis differ from the reference phones after orthographic normalisation (`nukta` mode). SPLIT and MERGE compare concatenated phones (per-word phones joined, or the G2P of the joined string), so हिंदुस्तान / हिंदु स्तान is 0. D is 1.
  - Under `err_phone`, true homophones (जाति/जाती) count as correct.
- `cost="unit"` gives every phone substitution cost 1 (review B4). The feature cost below is the default. When a word has a deletion and a substitution, the two costs can pair different phones (ट्रक→तक: feature ʈ→t̪, unit r→t̪). W4 reports confusions under both.

Phone level: weighted Levenshtein. Insertion and deletion cost 1. The substitution cost `sub_cost` is a feature distance, capped at 1.

| Feature difference | Cost |
|---|---|
| Place: within coronal (dental, alveolar, retroflex, postalveolar, palatal) or within dorsal | 0.25 |
| Place: bilabial ↔ labiodental | 0.10 |
| Place: other | 0.40 |
| Manner: same class (obstruent / nasal / liquid) | 0.30 |
| Manner: other | 0.50 |
| Voicing | 0.20 |
| Aspiration | 0.15 |
| Breathy voice | 0.15 |
| Vowel height (per step on a 6-step scale) | 0.08 |
| Vowel backness (per step) | 0.15 |
| Rounding | 0.10 |
| Length | 0.15 |
| Nasality | 0.15 |
| j ↔ i-vowels, ʋ ↔ u-vowels | 0.50 |
| Other consonant ↔ vowel | 1.00 |

Examples: ʈ↔t̪ 0.25, bʱ↔p 0.35, s↔x 0.40, tʃ↔s 0.55, ʋ↔b 0.60, p↔m 0.70, ʈ↔m 1.00.

Output (`Alignment`):

- `tokens` has one `TokenAlignment` per reference token, with `op`, `correct`, `err_string`, `err_phone`, `hyp_words`, `phone_pairs` (`PhonePair(ref, hyp, cost)`), `concat_match`, `fuzzy`, `ref_malformed` and `hyp_malformed`.
- `insertions` lists the inserted hyp words.
- `ops` holds all of them in order.
- For MERGE, the phone pairs of the concatenated reference go back to each reference token by phone position. Insertions go to the preceding token.

## 4a. Phone-level outcomes for the pre-registration (`align.py`, `outcomes.py`)

The pre-registration (§5.1–§5.2.1, round-2 review R2-2) uses a unit-cost phone outcome. Word-level e_t, WER and token eligibility use the exact alignment. Phone-level outcomes (P1, O1, D1, SCHWA_FINAL) use an *outcome view*.

**Outcome view** (`outcomes.VIEWS`; the `view=` argument). It decides the hypothesis words of an S token marked `fuzzy = ("split", …)`. The fuzzy window is found with the `align` defaults: feature cost and `split_tau = 0.25`. `align(fuzzy_cost="unit")` changes only the window (R16).

| View | Hypothesis words of the S token | Use |
|---|---|---|
| `"no_single_vowel"` (`VIEW_DEFAULT`) | its own word plus the other words of the fuzzy window, except words whose surface phones are a single vowel (fillers अ, ए, उ are never reattached) | primary |
| `"exact"` | its own word only | R14 |
| `"fuzzy"` | every word of the window | R15 |

A fuzzy merge (an S token with deleted neighbours) is not changed by the view. The S token is a row; its deleted neighbours are D tokens and never rows.

| Function | Returns |
|---|---|
| `align.coopt_phone_status(ref, hyp)` | one `PhoneStatus(index, ref, y, outcomes)` per reference phone, over all co-optimal unit-cost alignments. `y = 1`: substituted or deleted in every one. `y = 0`: matched to an identical phone in every one. `y = None`: ambiguous. `outcomes` is the set of hypothesis phones it became (`None` = deleted). `.hyp` is the substituting phone when every co-optimal alignment agrees, else `None`; D1 drops `y = 1` rows with `hyp = None`. |
| `align.coopt_final_epenthesis(ref, hyp)` | 1 iff every co-optimal unit-cost alignment inserts exactly one phone after the last reference phone and that phone is a vowel; 0 iff none inserts a vowel there; `None` otherwise |
| `align.coopt_final_vowel_insertion(ref, hyp)` | 1 / 0 / `None`: at least one vowel is inserted after the last reference phone in every / no / some co-optimal alignment |
| `outcomes.hyp_words_for_outcome(al, tok, view)` | the hypothesis words of a token under a view |
| `outcomes.token_phone_status(al, tok, view=…)` | `coopt_phone_status` for one reference token against the concatenated surface phones of its view's hypothesis words. MERGE aligns the group once and slices the result per token. C gives all 0; D gives all 1 (deleted). |
| `outcomes.p1_eligible(tok)` | `err_phone == 1`, op = S, no `hyp_malformed`, no `hyp_latin` (exact alignment, not the view) |
| `outcomes.phone_rows(al, contrast, view=…)` | `PhoneRow`s for the T and C phones (`phonology.phone_roles`) of P1-eligible tokens. Each row has `pos`, `mclass`, `y`, `outcomes` and `hyp`. Ambiguous rows are kept with `y = None`, so the caller can drop and count them. |
| `outcomes.schwa_final_outcome(al, tok, view=…)` | for an S token: 1 iff the view's hypothesis phones equal the reference's `underlying=True` form, or `coopt_final_epenthesis` = 1; 0 iff `coopt_final_vowel_insertion` = 0; `None` otherwise. Raises for other ops. |

How the functions are computed:

- `coopt_phone_status`: an edit-graph edge lies on some optimal path iff prefix cost + edge cost + suffix cost equals the optimum.
- Final insertions: a path's insertions after the last reference phone are fixed by the column where it enters the last row, so optimal paths are counted per entry column.
- Tests compare `coopt_phone_status`, `coopt_final_epenthesis` and `coopt_final_vowel_insertion` with brute-force enumeration of all optimal alignments on random pairs.

Other fields:

- `TokenAlignment.hyp_latin` is true when a hypothesis word carries the G2P flag `code_mixed`, i.e. it contains Latin letters.
- Insertion records carry `err_string = err_phone = 1`.
- `TokenAlignment.phone_pairs` (feature cost) feed only the tagger (O3).
- Exact SPLIT and MERGE always have `err_phone = 0`.

## 5. Error tagging (`tagger.py`)

Each erroneous token gets `tags` (all that apply) and `primary`, the first tag in this precedence:

**segmentation > orthographic > homophone > morphosyntactic > phonological > named_entity > lexical > deletion / insertion**

| Tag | Definition |
|---|---|
| segmentation | The token is in an exact SPLIT or MERGE. A fuzzy near-split is shown only in `details["fuzzy"]`. |
| orthographic | S, and the two words are equal after `normalize_orthographic` (configured nukta mode). |
| homophone | S, the words differ after orthographic normalisation, and their G2P phones are identical. This covers spelling variants without a rule (गुरु/गुरू) and true homophones (जाति/जाती). |
| morphosyntactic | (a) S where ref and hyp are one stem with two different endings of one closed alternation class (`ALTERNATIONS`): ा/ी/े/ीं; या/ई/ए/ईं; verb forms ता/ती/ते, ना/नी/ने, future ेगा/ेगी/ेंगे…; nouns ∅/ें/ों, ा/े/ों, ी/ियां/ियों, ∅/एं/ओं. Or the same lemma when a lemmatiser is given. A single-consonant stem counts only inside `SHORT_PARADIGMS` (का/की/के, था/थी/थे/थीं). Words in `CLOSED_CLASS` (में नहीं मैं हूं है हैं को से तो …) never match. (b) D of ref ने, or I of hyp ने. |
| phonological | S where the phone alignment has n ≥ 1 non-identical pairs and two conditions hold. (1) Each pair is feature-small: `sub_cost` ≤ δ, or an insertion or deletion of ə ɪ ʊ. (2) At most max(1, ⌊rate × n_ref⌋) of the pairs are not predicted transfer pairs, where n_ref is the number of surface reference phones. The test runs on surface phones and on underlying phones (`g2p_word(underlying=True)`); either can pass. Defaults: δ = 0.75, rate = 0.5. |
| named_entity | The ref word is in `ne_list` (`ne_source="list"`). Otherwise, with `ne_heuristic=True`, it is in a small gazetteer, or it ends in -पुर, -नगर, -गढ़, -आबाद/-ाबाद, -गंज, -स्तान, -प्रदेश, -सिंह or -कुमार (`ne_source="heuristic"`). |
| lexical | Any other S. If `freq` is given, `details["delta_logfreq"]` = log(f_hyp+1) − log(f_ref+1). |
| deletion / insertion | D or I with no other tag. |

Notes:

- **Nasal-only and added-vowel differences are not morphosyntactic** (review B3). है/हैं, में/मे, नहीं/नही go to the phonological test, even though है/हैं is also number agreement. बस/बसो and नाम/नामा are not morphosyntactic either.
- **Predicted pairs** (review B6, B7). `PREDICTED_SUBSTITUTIONS` maps every distinct `predicted_substitution` text in `prereg/predictions.csv` to project phone pairs; a test fails if a new text appears. The SCHWA texts map to (ə, V): an underlying final schwa said as a full vowel. The most expensive predicted pair costs 0.70 (tʃʰ→s, dʒʱ→z, ɽʱ→r). δ = 0.75 leaves a 0.05 margin, and a test checks that margin. Predicted pairs do not count against the cap, so चाट→सात and चटनी→सतनी get the same tag. With `predicted_pairs=frozenset()` the definition does not use the predictions; use it as a sensitivity run.
- **SCHWA** (review B8). बस→बसु, किताब→किताबु and सड़क→सड़कु are one predicted edit (ə→ʊ) on underlying phones, so they are tagged phonological.
- `details` always carries `err_string`, `err_phone`, `ref_malformed` and `hyp_malformed`. It carries `phone_edits` for S tokens and `fuzzy` when that diagnostic is set.
- Precedence rationale: segmentation and orthography are not recognition errors of the word. Morphosyntax is more specific than phonology: मेरा→मेरी is one vowel change, but it is agreement. NE errors that are phonologically close stay phonological, but `named_entity` is always kept in `tags`.
- `TaggerConfig` fields: `nukta`, `digits`, `delta`, `rate`, `indel_ok`, `predicted_pairs`, `ne_list`, `ne_heuristic`, `lemmatizer`, `freq`, `g2p`, `cost`.

## Known weaknesses

- Schwa deletion has no morphological analysis. Compounds and prefixed forms can fail (राष्ट्रपति, अहमदाबाद, जन्मदिन, पहुँचना). The exception lexicon is small.
- The nasal convention is one rule (VN before stops, Ṽ elsewhere). Wiktionary, the gold source, depends on which sign is written, and it is not consistent.
- Allophony is not modelled: ə→[ɛ] near ɦ, final devoicing, gemination detail, vowel nasalisation before nasals.
- Latin tokens outside the 59-word lexicon get a rough letter-rule approximation. Latin hypothesis tokens are not transliterated to Devanagari before scoring.
- The morphosyntactic test is string-based on closed lists. Without a lemmatiser it misses irregular forms (गया/जाता).
- The phonological definition uses the predicted pairs. The feature weights, δ and rate were set by hand before any data analysis and are not fitted. W4 should report the δ sweep per contrast and the run with `predicted_pairs=frozenset()`.
- The `homophone` tag cannot separate spelling variants from different words without a lexicon.
- The NE heuristic is crude. Use a real list (districts, schemes, names) for entity analysis.
- The gold set is single-source (Wiktionary) and small for some categories (visarga 3, ऋ 8, compound 12). The hand check has one rater.
