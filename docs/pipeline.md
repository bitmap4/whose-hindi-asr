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

`tag_pair` applies minimal normalisation, aligns words and phones, and tags each token.
Use `align.align` and `tagger.tag_alignment` to set other options.

Flow: text → `normalize_minimal` → `align` (word DP, SPLIT/MERGE, phone DP on G2P output) → `tag_alignment`.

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

- Symbols are stored in NFD, as in PHOIBLE. `canon()` converts input. `features()` and `is_phone()` accept NFC input too.
- Project choices: aspiration `ʰ`, breathy voice `ʱ`, affricates `tʃ dʒ`. `to_phoible()` gives the PHOIBLE 2.0 spelling (`bʱ→b̤`, `tʃ→t̠ʃ`, `dʒʱ→d̠ʒ̤`, `n→n̪`).
- `र` is `r` (PHOIBLE SPA, UPSID and EA inventories). The tap [ɾ] in Wiktionary is mapped to `r`.
- `feature_tags(sym)` returns a flat tag set: place, manner, voiced or voiceless, aspirated, breathy, retroflex, sibilant, obstruent or sonorant, loan. For vowels: height, backness, rounded, long or short, nasal or oral.

## 2. Normalisation (`normalize.py`)

`normalize_minimal(text, digits="ascii")` applies these steps in order:

1. NFC. Nukta letters come out decomposed (base + U+093C), because U+0958..U+095F are composition exclusions.
2. Devanagari digits → ASCII. `digits="keep"` turns this off. `digits="words"` spells numbers with Indian grouping (`1,00,000` → एक लाख; `2.5` → दो दशमलव पाँच; `50%` → पचास प्रतिशत). Numbers with more than 9 digits or a leading zero are read digit by digit.
3. Each Unicode P\* or S\* character becomes a space, including । and ॥. Hyphens split words (धीरे-धीरे → धीरे धीरे). A decimal point between digits is kept.
4. Latin script is lower-cased. Whitespace is collapsed.

`normalize_orthographic(text, nukta="keep", digits="ascii", rules=None)` applies the minimal level, then the rules below in order. It returns `NormResult(text, fired=[RuleFiring(rule, before, after)])`. `NormResult.counts()` gives the firings per rule, which is the measure of orthographic noise.

| Rule | Change | Examples |
|---|---|---|
| ORTH_ZERO_WIDTH | delete ZWJ, ZWNJ, ZWSP, WJ, BOM, soft hyphen | क्‍ष → क्ष |
| ORTH_NUKTA | `keep` (default): no change. `strip_loan`: delete the nukta on क ख ग ज फ झ य, keep it on ड़ ढ़. `strip_all`: delete every nukta | ज़्यादा → ज्यादा; फ़ोन → फोन |
| ORTH_CHANDRABINDU | ँ → ं | माँ → मां; गाँव → गांव |
| ORTH_NASAL_CLUSTER | homorganic nasal + virama + stop or affricate without nukta → anusvara. No change for geminates (न्न, म्म) or nasal + sonorant (न्ह, न्य) | हिन्दी → हिंदी; सम्बन्ध → संबंध; ठण्डा → ठंडा |
| ORTH_FINAL_VIRAMA | delete a word-final virama | जगत् → जगत |
| ORTH_YA_GLIDE | after a vowel, final यी/ये (± nasal sign) → ई/ए. ये before गा/गी/गे → ए. A word-initial ये does not change | गयी → गई; लिये → लिए; जायेगा → जाएगा |
| ORTH_LOAN_VARIANT | curated variant table (`LOAN_VARIANTS`). A test checks that each pair has the same G2P phones | मारकेट → मार्केट; प्रोगराम → प्रोग्राम |

Nukta is a phonological question (z/dʒ is a predicted Assamese contrast), so the default is `keep`. W4 must run both `keep` and `strip_loan` and report how sensitive the results are.

## 3. G2P (`g2p.py`)

`g2p_word(word) -> G2PResult(word, phones, flags)`. The output is a phonemic citation form made of inventory symbols.

Rules, in order:

1. Exception lexicon (`EXCEPTIONS`, 9 entries; flag `exception`). It covers compounds whose schwa is lost across a morpheme boundary (राजमहल, जनमत, धनवान, दोपहर) and lexicalised forms (सिंह /sɪŋɡʱ/, मुँह /mũːɦ/).
2. Segmentation. A bare consonant gets an inherent schwa. Nukta consonants map to q x ɣ z f ʒ ɽ ɽʱ. ज्ञ → ɡj. ृ/ऋ → rɪ. ॐ → oːm.
3. Nasal signs. Chandrabindu nasalises its vowel. Anusvara after a short vowel and before a stop or affricate becomes the homorganic nasal (m n ɳ ɲ ŋ). In all other places anusvara nasalises the vowel.
4. Schwa deletion, after Ohala (1983) and Narasimhan, Sproat & Kiraz (2004, *Int. J. Speech Technology* 7:319–333). The morphological analyser of that paper is not implemented.
   - (a) The word-final inherent schwa is deleted. It is kept in monosyllables, and after a consonant cluster that ends in j, r or l (सत्य /sət̪jə/).
   - (b) Scanning right to left, an inherent oral schwa is deleted in the context V C _ C V. A deletion protects the schwa to its left: समझना /səmədʒʱnaː/, कमला /kəmlaː/.
5. Visarga: word-final → ɦ. Word-medial visarga is dropped (दुःख /d̪ʊkʰ/).
6. Word-final ɪ ʊ → iː uː in words with more than one vowel (व्यक्ति /ʋjəkt̪iː/). कि keeps /kɪ/.

Flags: `schwa_deleted`, `final_schwa_kept`, `nukta`, `visarga`, `final_vowel_lengthened`, `exception`, `code_mixed`, `latin_lexicon`, `latin_rules`, `numeral`, `mixed_script`.

- Latin tokens (code-mixed English) use `ENGLISH_LEXICON` (59 words) first, then ordered letter rules (`sh→ʃ`, `th→t̪ʰ`, `t→ʈ`, `d→ɖ`, `a→ɛ`, `ee→iː`, double letters collapsed, silent final e). The output is an approximation and is marked `code_mixed`.
- Digit strings are spelled with `number_to_hindi` (flag `numeral`).
- An unsupported character raises `G2PError`.

### Gold set and accuracy

- File: `tests/fixtures/g2p_gold.tsv`. It has 426 words in 12 categories: schwa contexts, final clusters, conjuncts, nukta, nasal, visarga, ऋ, loans, compounds, inflected forms, place names, common words.
- The word list (`g2p_gold_candidates.tsv`) was written by hand from general knowledge, not from LAHAJA.
- Source: English Wiktionary, Hindi section, phonemic `/…/` form, fetched 2026-10-17. Each item has a revision URL (`oldid`). The raw templates and expansions are in `g2p_gold_raw.jsonl`. Builder: `tests/fixtures/build_g2p_gold.py`.
- Mapping from Wiktionary to project symbols:
  - NFD; delete `. ˈ ˌ` and the tie bar
  - `ɑ→a`, `ɾ→r`, `æ→ɛː`
  - geminate affricate written `t̪.t͡ʃ` → `tʃ tʃ`
  - ज्ञ written `/d͡ʒɲ/` → `ɡj` (Wiktionary's own phonetic form is [ɡj])
  - optional `ᵊ` or `(x)` → two accepted variants
  - If an entry lists several phonemic forms, the closest one is scored.
  - 1 item (ज़्यादा) was dropped because its hand-written IPA is outside the inventory.
- Split: fixed by SHA-1 of the word, dev 200 and test 226. Rules were developed on dev only.
- Metric: PER = Σ unit-cost edit distance / Σ gold phones. Word accuracy = exact match with any variant.
- Command: `uv run python -m salproj.g2p [--split dev|test] [--failures]`.

| Evaluation | n | PER | Word acc. |
|---|---|---|---|
| Test, held out (first run on test, before any test-informed change) | 226 | 1.89 % | 93.36 % |
| Dev, final | 200 | 0.99 % | 97.50 % |
| Test, final (after 2 changes made from looking at test errors; no longer held out) | 226 | 1.17 % | 96.46 % |
| All, final | 426 | 1.09 % | 96.95 % |

The two changes made after the test inspection were the word-final ɪ/ʊ lengthening rule and the मुँह exception. The held-out row is the unbiased estimate.

Final per-category word accuracy (all 426 items):

| Category | Result |
|---|---|
| schwa | 80/80 |
| cluster_final | 34/34 |
| nukta | 35/35 |
| conjunct | 70/71 |
| common | 71/71 |
| loan | 26/27 |
| inflection | 30/32 |
| place | 14/15 |
| nasal | 32/38 |
| compound | 10/12 |
| ऋ | 8/8 |
| visarga | 3/3 |

The 13 remaining errors:

- 10 are an anusvara convention difference. Wiktionary writes anusvara before a consonant as a nasal consonant even after long vowels and before fricatives (दांत /d̪aːnt̪/, संसार /sənsaːr/, चाँद /tʃaːnd̪/). This G2P writes a nasal vowel there (/d̪ãːt̪/, /sə̃saːr/). Wiktionary is not consistent: गेंद /ɡẽːd̪/.
- 3 are schwa errors at a morpheme boundary (राष्ट्रपति, जन्मदिन, अहमदाबाद).

Caveat: Wiktionary's Hindi IPA is generated by a rule module (Module:hi-pron) from respellings that editors often adjust by hand. Agreement therefore measures agreement with a curated reference. It is not a measure against independent narrow transcription.

## 4. Alignment (`align.py`)

Word level: dynamic programming with the moves C (0), S, D, I (1 each), SPLIT (1 ref ↔ 2..4 hyp, cost 1) and MERGE (2..4 ref ↔ 1 hyp, cost 1).

- SPLIT and MERGE are allowed only when the concatenations match. `concat_match` returns:
  - `string` when the strings without spaces are equal;
  - `phones` when the G2P phone strings are equal;
  - `fuzzy` when phone distance / longer length ≤ `split_tau` (default 0.25; 0 disables it).
- A substitution costs 1 + 10⁻⁴ × (normalised phone distance). With an equal number of errors, the alignment that pairs phonetically closer words wins. The WER error count does not change.
- Remaining ties are broken in this order: C, SPLIT/MERGE, S, D, I.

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

- `tokens` has one `TokenAlignment` per reference token, with `op`, `correct`, `hyp_words`, `phone_pairs` (`PhonePair(ref, hyp, cost)`) and `concat_match`.
- `insertions` lists the inserted hyp words.
- `ops` holds all of them in order.
- For MERGE, the phone pairs of the concatenated reference go back to each reference token by phone position. Insertions go to the preceding token.

## 5. Error tagging (`tagger.py`)

Each erroneous token gets `tags` (all that apply) and `primary`, the first tag in this precedence:

**segmentation > orthographic > morphosyntactic > phonological > named_entity > lexical > deletion / insertion**

| Tag | Definition |
|---|---|
| segmentation | The token is in a SPLIT or MERGE. If the match is `fuzzy` and the phone test passes, `phonological` is added too. |
| orthographic | S, and the two words are equal after `normalize_orthographic` (with the configured nukta mode), or their G2P phones are identical. |
| morphosyntactic | (a) S where ref and hyp share a stem (with at least one consonant) and differ only in endings from `INFLECTION_SUFFIXES` (ा/ी/े, ता/ती/ते, ना/नी/ने, ें/ों, future गा/गी/गे, …), or only in a final anusvara (है/हैं), or have the same lemma when a lemmatiser is given. (b) D of ref ने, or I of hyp ने. |
| phonological | S where the phone alignment has n non-identical pairs with 1 ≤ n ≤ min(k, max(1, ⌊n_ref/2⌋)). Each pair must be feature-small: a substitution with `sub_cost` ≤ δ, or an insertion or deletion of a short vowel ə ɪ ʊ. Defaults: k = 2, δ = 0.6. |
| named_entity | The ref word is in `ne_list` (`ne_source="list"`). Otherwise, with `ne_heuristic=True`, the word matches a small built-in gazetteer of states, cities and rivers, or ends in -पुर, -नगर, -गढ़, -आबाद, -गंज, -स्तान, -प्रदेश, -सिंह or -कुमार (`ne_source="heuristic"`). The heuristic is crude. |
| lexical | Any other S. If `freq` is given, `details["delta_logfreq"]` = log(f_hyp+1) − log(f_ref+1). |
| deletion / insertion | D or I with no other tag. |

- Precedence rationale: segmentation and orthography are not recognition errors of the word. Morphosyntax is more specific than phonology: मेरा→मेरी is one vowel change, but it is agreement. NE errors that are phonologically close stay phonological, but `named_entity` is always kept in `tags`.
- `TaggerConfig` fields: `nukta`, `k`, `delta`, `indel_ok`, `ne_list`, `ne_heuristic`, `lemmatizer`, `freq`, `phones`.

## Known weaknesses

- Schwa deletion has no morphological analysis. Compounds and prefixed forms can fail (राष्ट्रपति, अहमदाबाद, जन्मदिन). The exception lexicon is small.
- Anusvara before fricatives and after long vowels gives a nasal vowel. This is a convention choice and differs from Wiktionary. Variant spellings (चाँद / चांद) give different phones; the orthographic normaliser removes this difference.
- ष is ʂ (spelling-based). Most speakers say [ʃ]. Contrasts that involve ʂ need care.
- Allophony is not modelled: ə→[ɛ] near ɦ, final devoicing, gemination detail, vowel nasalisation before nasals.
- The English fallback is a rough letter-rule approximation, outside a 59-word lexicon.
- The morphosyntactic test is string-based. Short stems can give false positives (को/की are lexical, but ये/या can match). A real lemmatiser can be plugged in.
- The phonological threshold (k = 2, δ = 0.6) and the feature weights are hand-set before any data analysis. They are not fitted. Sensitivity analysis should vary k and δ.
- The NE heuristic is crude. Use a real list (districts, schemes, names) for entity analysis.
- The gold set is single-source (Wiktionary) and small for some categories (visarga 3, ऋ 8, compound 12).
