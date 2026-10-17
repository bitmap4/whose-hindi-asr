# Phonology (W2): inventories, contrasts, predictions

Owner: W2. Code: `src/salproj/phonology.py`, `scripts/phonology/`. Outputs: `prereg/*.csv`.
No ASR output was read to build any part of this. Inputs are phoneme inventories and the literature only.

Rebuild:

```
scripts/phonology/fetch_phoible.sh                      # PHOIBLE v2.0 into data/phoible/ (git-ignored)
uv run python scripts/phonology/derive_predictions.py   # writes prereg/*.csv
uv run python scripts/phonology/check_phonology.py      # self-checks
```

## 1. PHOIBLE data

- Repository `github.com/phoible/dev`, tag `v2.0`, commit `862bec9af5db42e3c9ceedeaa378bf4c6fa0ec8b` (release "PHOIBLE 2.0", 2019-04-03).
- Files: `data/phoible.csv` (105,467 phoneme rows, sha256 `cc19b7a1…b618`, checked by the derive script), `mappings/InventoryID-Bibtex.csv`, `data/phoible-references.bib`.
- Licence: data CC BY-SA 3.0 (phoible.org footer, checked 2026-10-17); repository `LICENSE` is MIT (code). The proposal's "CC BY 4.0" for PHOIBLE is wrong. Cite Moran & McCloy (2019).

## 2. Inventory selection

Rule (mechanical, `select_inventory_ids`): every PHOIBLE inventory whose Glottocode equals the L1's Glottocode, or whose ISO 639-3 code is in the L1's accepted list (`LANGUAGES` in the code). Plus two documented reassignments. All 53 selected inventories are in `prereg/inventories_selected.csv`.

| L1 | Glottocode | Inventories (PHOIBLE ID, source) | n |
|---|---|---|---|
| Hindi | hind1269 | 176 SPA, 354 UPSID, 1728 RA, 2190 UZ (Ohala 1994), 2542 EA (Kaye 1997) | 5 |
| Assamese | assa1263 | 1706 RA, 2159 UZ (Mahanta 2012), 2598 EA (Goswami & Tamuli 2003) | 3 |
| Bengali | beng1280 | 177 SPA, 250 UPSID, 1711 RA, 2162 UZ (Khan 2010, Dhaka), 2624 EA (Barman 2011, Dhaka) | 5 |
| Bodo | bodo1269 | 263 UPSID; 1197 PH and 1714 RA (reassigned, see below) | 3 |
| Dogri | dogr1250 | not in PHOIBLE; DGO-GHAI1980 (non-PHOIBLE, Ghai 1980) | 1 |
| Gujarati | guja1252 | 1725 RA, 2452 EA (Mistry 1997) | 2 |
| Kannada | nucl1305 | 1734 RA, 2277 EA (Steever 1998) | 2 |
| Kashmiri | kash1277 | 174 SPA, 389 UPSID, 1738 RA | 3 |
| Konkani | konk1267 (ISO knn) | 422 UPSID, 1747 RA | 2 |
| Maithili | mait1250 | 1761 RA, 2302 EA (Yadav 2003) | 2 |
| Malayalam | mala1464 | 1762 RA, 2559 EA (Asher & Kumari 1997) | 2 |
| Marathi | mara1378 | 1766 RA | 1 |
| Nepali | nepa1254, ISO nep | 488 UPSID (east1436/nep), 1772 RA, 2204 UZ (Khatiwada 2009), 2342 EA (Riccardi 2003) | 4 |
| Odia | oriy1255 | 1775 RA, 2495 EA (Ray 2003) | 2 |
| Punjabi | panj1256 | 175 SPA, 1780 RA, 2479 EA (Shackle 2003; Bhatia 1993) | 3 |
| Sindhi | sind1272 | 1148 PH (Nihalani 1995), 1786 RA, 2437 EA (Nihalani 1995), 2508 EA (Raza et al. 2004) | 4 |
| Tamil | tami1289 | 1058 PH (Keane 2004), 1788 RA, 2611 EA (Annamalai & Steever 1998) | 3 |
| Telugu | telu1262 | 8 SPA, 568 UPSID, 1791 RA, 2387 EA (Krishnamurti 1998) | 4 |
| Urdu | urdu1245 | 1797 RA, 2466 EA (Kaye 1997) | 2 |

Source codes: PH = PHOIBLE's own transcriptions, UZ = UZ-PhonCorpus (JIPA Illustrations), EA = Eurasian Phonologies Database, UPSID, SPA = Stanford Phonology Archive, RA = Ramaswami (1999), compilation of CIIL phonetic readers and grammars.

Findings on coverage:

- **Bodo**: PHOIBLE files two Bodo descriptions under Glottocode `boro1277` / ISO `bwo` (Boro of Ethiopia, Omotic). Inventory 1714 (RA) is from Bhat (1968) *Boro Vocabulary*, Deccan College; PHOIBLE's own `Bhat1968` bib entry has ISO `brx`. Inventory 1197 (PH) is from Bhattacharya (1977) *A Descriptive Analysis of the Boro Language*, Gauhati University. Both have tones and no ejectives. Both are reassigned to Bodo (`REASSIGNED_INVENTORIES`).
- **Dogri**: no PHOIBLE inventory under any code (`dogr1250`, `dgo`, `doi`) or name. Hand-coded from Ghai (1980), see §3.
- **Konkani, Maithili, Kashmiri, Sindhi**: in PHOIBLE. Konkani is coded `konk1267`/`knn`; LAHAJA's 7 Konkani speakers are from Goa (`gom`, W1). UPSID 422 draws on Goan and Kanara Christian dialects.
- **Dialect mismatch**: Bengali 2162 and 2624 describe Dhaka (Bangladesh) Bengali; Sindhi 1148, 2437, 2508 describe Pakistani varieties (Vicholi, Jacobabad). LAHAJA speakers live in India. These inventories are kept (no dialect filter) and the mismatch is a stated limitation.
- **Data quality**: RA inventories have clear omissions (RA Urdu 1797 has no /s/ and no /l/; RA Hindi 1728 has no /ʃ/; RA Oriya 1775 has no oral /a/). PH/UZ codings omit nasal vowels for Hindi 2190 and Bengali 2162 although both languages have them. This is the reason for the multi-source majority rule below.

## 3. Non-PHOIBLE inventory: Dogri

File `prereg/inventories_nonphoible.csv`, inventory `DGO-GHAI1980`. Source: Ghai, Ved Kumari 1980. Contributions to Dogri phonetics and phonology. *Annual Report of the Institute of Phonetics, University of Copenhagen (ARIPUC)* 14: 31–94. Read from the PDF at `tidsskrift.dk/ARIPUC/article/view/131736`.

- Consonants (p. 65, "Dogri has twenty-eight consonants"): k c ʈ t̪ p · kʰ cʰ ʈʰ t̪ʰ pʰ · ɡ ɟ ɖ d̪ b · ŋ ɲ ɳ n m · ɽ ɾ · l · ʃ s h · j w. /h/ is coded marginal ("phonemic status of h is doubtful", p. 65). /w/ is from the text below the table. Ghai's palatal series is coded c ɟ (counts as the postalveolar affricate class).
- Vowels (p. 34): 10 oral iː ɪ eː ɛː ə aː ɔː oː ʊ uː; 5 nasal ĩ ũ ɛ̃ ɔ̃ ã (coded long).
- Tones (pp. 53–54): three tones (neutral, falling, rising). They come from lost (voiced) aspiration; a word-initial voiced aspirate loses voice: Hindi *ghar* → Dogri [kə̀r]-type forms.
- No /f/, /z/ in Ghai (1980). Bahri (2001), *Dogri: Phonology and Grammatical Sketch* (New Delhi: Bahri), as tabulated in Wikipedia "Dogri language" (accessed 2026-10-17), lists /f z x ɣ/ as loanword-only. Not used as an inventory (not checked against the original).

## 4. Hindi contrasts

Defined in `CONTRASTS`. Target phones use the project symbols of `salproj.hindi_phones` (G2P alphabet); `prereg/contrasts.csv` also gives the PHOIBLE spelling. C_w = 1 iff the G2P phones of word w contain a target (`phonology.c_w`); for SCHWA, iff the G2P flag `schwa_deleted` is set.

Theory for every contrast: contrastive analysis (Lado 1957) gives the candidate; SLM (Flege 1995) predicts no new category when an L2 sound is "similar" to an L1 one (equivalence classification); PAM-L2 (Best & Tyler 2007) predicts the strongest merger when two L2 categories map onto one L1 category (single-category assimilation).

| ID | Hindi targets | L1 has the contrast if its inventory has | Predicted substitution if lacking |
|---|---|---|---|
| DENT_RETRO | t̪ t̪ʰ d̪ d̪ʱ ʈ ʈʰ ɖ ɖʱ | plain stops at ≥2 of dental, alveolar, retroflex | both series → one L1 (alveolar) series |
| ASP | pʰ t̪ʰ ʈʰ tʃʰ kʰ | a voiceless aspirated stop/affricate | Cʰ → C |
| BREATHY | bʱ d̪ʱ ɖʱ dʒʱ ɡʱ | a breathy / voiced-aspirated stop/affricate | Cʱ → C; Dogri, Punjabi: C + tone, initial devoicing |
| VOICING | b d̪ ɖ dʒ ɡ | voiced and voiceless plain stops at one place | initial devoicing, medial voicing |
| SIB | s ʃ ʂ | s and one of ʃ ɕ ʂ | ʃ → s (s-only L1) or s → ʃ (ʃ-only L1) |
| AFFRIC | tʃ tʃʰ dʒ dʒʱ | a palatal/postalveolar affricate or palatal stop (0.5 if only ts dz) | tʃ → s, dʒ → z; or tʃ → ts, dʒ → dz |
| V_B | ʋ | ʋ, v, w, β or β̞ | ʋ → b |
| Z | z | z, or dz beside a voiced palatal affricate | z → dʒ |
| F | f | f or ɸ | f → pʰ (p if no pʰ) |
| FLAP | ɽ ɽʱ | ɽ | ɽ → ɖ (r if no ɖ) |
| VLEN | ɪ iː ʊ uː (+ nasal) | two high front and two high back oral vowels by length or tenseness (0.5 if one side only) | iː/ɪ → i, uː/ʊ → u |
| NASAL | native nasal vowels | a nasal vowel | Ṽ → V or VN |
| SCHWA | words with a G2P-deleted schwa | literature: native words may end in an obstruent | final vowel kept or added |

Not tested: ʂ separately (standard Hindi ष is [ʃ], Ohala 1983); q x ɣ (natives merge them too); ɦ; ɳ ɲ.

## 5. Derivation of L_s

Per inventory, the lack score is the mean of the predicate on core segments (PHOIBLE `Marginal` removed) and on all segments: 0 = contrast present, 0.5 = present only through marginal (loanword) segments, 1 = absent (AFFRIC and VLEN also have 0.5 for partial cases).

- **Primary rule**: graded L = mean lack over the L1's inventories; **L_s = 1 iff graded L > 0.5** (a strict majority of descriptions lack the contrast; a tie counts as having it).
- Reason: single sources make errors of omission (RA Urdu without /s/) and of commission (loan phones as phonemes). A majority over independent descriptions reduces both; the graded value keeps the disagreement.
- Check: under the primary rule Hindi lacks none of the 12 inventory contrasts (asserted in code).
- Sensitivity rules (columns in `prereg/predictions.csv`): `union` (pooled segments of all inventories), `best_source` (JIPA/PH/UZ first, then non-PHOIBLE, EA, UPSID, SPA, RA), `ra_only` (one uniform source; no Dogri). An `intersection` rule was dropped: Hindi would lack 9 of 12 contrasts.
- Binary cells (12 inventory contrasts, 19 L1s) that differ from the primary rule: union 17/228, best_source 23/228, ra_only 24/216. best_source fails the Hindi check (2190 has no nasal vowels).

**Overrides: none.** `prereg/overrides.csv` is empty. Cases considered and rejected:

- Tamil VOICING (graded 0.17). Literature: voicing is positional in native Tamil words (Keane 2004 codes voiced stops as marginal); RA and EA list b d ɖ ɡ as phonemes. Left at the mechanical value; VOICING is exploratory anyway (no L1 lacks it).
- Bengali / Assamese / Odia V_B. Eastern Indo-Aryan speakers are often said to replace व with b, but all inventories of these L1s list /w/ (Bengali 3 of 5). The b-for-v pattern is a cognate/orthographic mapping, not an inventory gap. Left mechanical; reported as an exploratory prediction.
- Bengali SIB (graded 0.5, tie → 0). Kolkata Bengali has /ʃ/ as the main sibilant; RA and SPA write it s. Left mechanical.

Design changes made after looking at inventory results (no ASR data existed or was read): the Z predicate accepts dz beside a voiced palatal affricate (PAM two-category assimilation: Kashmiri, Konkani, Marathi z → dz stays apart from dʒ); the threshold changed from ≥ 0.5 to > 0.5 (ties produced Konkani/Maithili/Sindhi "lack nasal vowels" and Urdu "lacks s/ʃ" from one omission each); the tone substitution is limited to L1s with aspirate tonogenesis (Dogri, Punjabi), not Bodo.

## 6. L1 x contrast matrix (graded L; **bold** = L_s = 1)

| L1 | DENT_RETRO | ASP | BREATHY | VOICING | SIB | AFFRIC | V_B | Z | F | FLAP | VLEN | NASAL | SCHWA |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hindi | 0 | 0 | 0 | 0 | 0.3 | 0 | 0 | 0.1 | 0.1 | 0.1 | 0 | 0.2 | 0 |
| Assamese | **1** | 0 | 0 | 0 | **1** | **1** | 0 | 0 | **1** | **1** | **0.67** | 0 | 0 |
| Bengali | 0 | 0 | 0 | 0 | 0.5 | 0 | 0.4 | **1** | **0.8** | 0.4 | **1** | 0.2 | 0 |
| Bodo | **1** | 0.33 | **1** | 0.33 | **1** | **0.83** | 0.33 | 0 | **0.67** | **1** | **1** | **1** | 0 |
| Dogri | 0 | 0 | **1** | 0 | 0 | 0 | 0 | **1** | **1** | 0 | 0 | 0 | 0 |
| Gujarati | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **1** | 0.5 | 0.5 | 0.5 | 0 | 0 |
| Kannada | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.5 | 0 | **1** | 0 | **1** | **1** |
| Kashmiri | 0 | 0 | **1** | 0 | 0.33 | 0 | 0 | 0 | **1** | **1** | 0 | 0 | 0 |
| Konkani | 0 | 0.5 | 0.5 | 0 | 0.5 | 0 | 0 | 0.5 | **0.75** | **1** | 0.5 | 0.5 | 0 |
| Maithili | 0 | 0 | 0 | 0 | 0.5 | 0 | 0.5 | **1** | **1** | 0.5 | **1** | 0.5 | 0 |
| Malayalam | 0 | 0.5 | 0.5 | 0 | 0 | 0 | 0 | **1** | 0.5 | **1** | 0 | **1** | **0.75** |
| Marathi | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **1** | 0 | **1** | 0 |
| Nepali | 0 | 0 | 0 | 0 | **0.75** | 0.25 | 0.5 | **1** | **1** | **0.75** | **0.75** | 0.25 | 0 |
| Odia | 0 | 0 | 0 | 0 | **1** | 0 | 0 | **1** | **1** | **1** | **1** | 0 | **1** |
| Punjabi | 0 | 0 | **1** | 0 | 0.33 | 0 | 0 | 0.33 | 0.33 | 0 | 0 | 0 | 0 |
| Sindhi | 0 | 0 | 0 | 0 | 0.25 | 0 | 0 | 0 | 0 | 0 | 0 | 0.5 | **1** |
| Tamil | 0 | **1** | **1** | 0.17 | **0.67** | 0 | 0 | **1** | **0.67** | **0.67** | 0 | **1** | **0.75** |
| Telugu | 0 | 0.12 | 0.12 | 0 | 0.12 | 0.06 | 0 | **0.75** | 0.12 | **0.75** | 0 | **1** | **1** |
| Urdu | 0 | 0 | 0 | 0 | 0.5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Confirmatory (≥ 2 non-Hindi L1s lack it and ≥ 2 have it): DENT_RETRO, BREATHY, SIB, AFFRIC, Z, F, FLAP, VLEN, NASAL, SCHWA. Exploratory: ASP (Tamil only), VOICING (none), V_B (none).

## 7. Per-L1 summary

- **Hindi** (control): no contrast lacking. Graded > 0 only from single-source omissions.
- **Assamese**: one coronal stop series (alveolar); no /ʃ/ (s, x, z); no affricates (tʃ → s, dʒ → z); no /f/, /ɽ/; no i/ɪ distinction (u/ʊ kept). Has aspirates, breathy stops, nasal vowels, /z/.
- **Bengali**: has retroflex/dental, aspirates, breathy, affricates. Lacks /z/, /f/ (marginal), vowel length. s/ʃ tie (0.5). ʋ: /w/ in 3 of 5 sources.
- **Bodo**: one coronal series; no breathy stops; one sibilant /s/ (plus z); affricates absent or dz only; no /ɽ/, no vowel length, no nasal vowels; lexical tone. Aspiration in 2 of 3 sources.
- **Dogri**: no voiced aspirates (tone instead, Ghai 1980); no /f z/ (native). Otherwise Hindi-like.
- **Gujarati**: lacks /z/. Ties for /f/, /ɽ/, vowel length.
- **Kannada**: lacks /ɽ/, nasal vowels; vowel-final words (SCHWA). Aspirates and voiced stops present (Sanskrit-derived lexicon); /z/ tie.
- **Kashmiri**: no voiced aspirates; no /f/, /ɽ/. Has /z/ or dz beside dʒ.
- **Konkani**: lacks /f/ (0.75), /ɽ/. Many ties (UPSID 422 vs RA 1747 disagree on aspirates, nasal vowels, length).
- **Maithili**: lacks /z/, /f/, vowel length. Ties for s/ʃ, ʋ, /ɽ/, nasal vowels.
- **Malayalam**: lacks /z/, /ɽ/, nasal vowels; final obstruents (SCHWA 0.75). Aspirates and breathy stops: tie (0.5) → have.
- **Marathi**: lacks /ɽ/, nasal vowels. One inventory only (RA 1766).
- **Nepali**: one main sibilant (ʃ → s); lacks /z/, /f/, /ɽ/, vowel length. Affricates mainly alveolar (ts dz) in 2 of 4 sources (graded 0.25).
- **Odia**: lacks /ʃ/, /z/, /f/, /ɽ/ (allophone of /ɖ/ not listed), vowel length; final inherent vowel kept (SCHWA).
- **Punjabi**: no voiced aspirates (tone). Has /f z ʃ/ in most sources.
- **Sindhi**: inventory covers Hindi; vowel-final native words (SCHWA).
- **Tamil**: no aspiration, no breathy stops; voicing contrast only weak (0.17); lacks /ʃ/ (0.67), /z/, /f/ (→ p), /ɽ/, nasal vowels; final obstruents (SCHWA 0.75).
- **Telugu**: lacks /z/ (0.75), /ɽ/ (0.75), nasal vowels; vowel-final words (SCHWA). Aspirates and breathy stops present.
- **Urdu**: inventory covers Hindi.

## 8. Distances for H2 (`prereg/distances.csv`)

- `d_contrast_graded_tested` (primary for H2): mean graded L over the 10 confirmatory contrasts.
- `d_contrast_binary_tested`: share of the 10 with L_s = 1. `d_contrast_graded_all`: over all 13.
- `d_jaccard_inventory`, `d_jaccard_consonants`: 1 − Jaccard between consensus inventories (coarse segments present in ≥ half of an L1's inventories; dental/alveolar merged, length on consonants dropped, palatal stops and postalveolar affricates merged, tones and diphthongs dropped).
- `d_feature_hindi_to_l1`: mean over Hindi consensus segments of the share of PHOIBLE features that differ from the nearest L1 segment (PAM-style, asymmetric).

| L1 | d_contrast (primary) | d_jaccard_inventory |
|---|---|---|
| Bodo | 0.75 | 0.57 |
| Odia | 0.60 | 0.28 |
| Tamil | 0.58 | 0.61 |
| Assamese | 0.57 | 0.38 |
| Malayalam, Nepali | 0.48 | 0.38, 0.33 |
| Maithili | 0.45 | 0.31 |
| Konkani | 0.43 | 0.34 |
| Telugu | 0.39 | 0.35 |
| Bengali | 0.39 | 0.25 |
| Kannada | 0.35 | 0.37 |
| Kashmiri | 0.33 | 0.34 |
| Dogri | 0.30 | 0.35 |
| Gujarati | 0.25 | 0.20 |
| Marathi, Punjabi | 0.20 | 0.40, 0.20 |
| Sindhi | 0.18 | 0.25 |
| Hindi | 0.08 | 0 |
| Urdu | 0.05 | 0.18 |

## 9. SCHWA coding (`prereg/schwa_coding.csv`)

Binary: L_s = 1 iff native words of the L1 cannot end in an obstruent. Graded: 1 = no word-final consonants; 0.75 = final sonorants only; 0 = final obstruents allowed.

| Graded | L1s | Sources |
|---|---|---|
| 1 | Kannada, Telugu, Odia, Sindhi | Sridhar 1990; Krishnamurti & Gwynn 1985; Ray 2003; Khubchandani 2003 |
| 0.75 | Tamil, Malayalam | Annamalai & Steever 1998; Asher & Kumari 1997 |
| 0 | all others | see the CSV |

Page numbers for these codings were not checked against the books; Konkani and Maithili codings are uncertain (both retain some final short vowels).

## 10. Exploratory (literature-only) predictions, not in the confirmatory family

- ʋ → b for Bengali, Assamese, Odia (cognate mapping: Sanskrit v is b in these languages).
- Tamil voicing: word-initial devoicing of Hindi b d ɖ ɡ dʒ.
- Tamil aspiration loss (ASP has only one L1 lacking it).
- Assamese s → x (historical s > x; proposal Table 3). Not inventory-derived.
- Direction of SIB substitution: ʃ → s for Assamese, Bodo, Nepali, Odia, Tamil.

## References

- Annamalai, E. & Steever, Sanford B. 1998. Modern Tamil. In S. B. Steever (ed.), *The Dravidian Languages*, 100–128. London: Routledge.
- Asher, R. E. & Kumari, T. C. 1997. *Malayalam* (Descriptive Grammars). London: Routledge.
- Bahri, Ujjal Singh 2001. *Dogri: Phonology and Grammatical Sketch*. New Delhi: Bahri Publications. (Secondary report only.)
- Bandhu, C. M., Dahal, B. M., Holzhausen, A. & Hale, A. 1971. *Nepali Segmental Phonology*. Kirtipur: SIL / Tribhuvan University.
- Barman, Binoy 2011. A contrastive analysis of English and Bangla phonemics. *Dhaka University Journal of Linguistics* 2(4): 19–42.
- Best, Catherine T. & Tyler, Michael D. 2007. Nonnative and second-language speech perception: commonalities and complementarities. In O.-S. Bohn & M. J. Munro (eds.), *Language Experience in Second Language Speech Learning*, 13–34. Amsterdam: Benjamins. doi:10.1075/lllt.17.07bes
- Bhat, D. N. S. 1968. *Boro Vocabulary (with a grammatical sketch)*. Poona: Deccan College.
- Bhatia, Tej K. 1993. *Punjabi: A Cognitive-Descriptive Grammar*. London: Routledge.
- Bhattacharya, Pramod Chandra 1977. *A Descriptive Analysis of the Boro Language*. Gauhati: Gauhati University.
- Cardona, George & Suthar, Babu 2003. Gujarati. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 659–697. London: Routledge.
- Ferguson, Charles A. & Chowdhury, Munier 1960. The phonemes of Bengali. *Language* 36: 22–59.
- Flege, James Emil 1995. Second language speech learning: theory, findings, and problems. In W. Strange (ed.), *Speech Perception and Linguistic Experience*, 233–277. Timonium, MD: York Press.
- Ghai, Ved Kumari 1980. Contributions to Dogri phonetics and phonology. *Annual Report of the Institute of Phonetics, University of Copenhagen* 14: 31–94.
- Goswami, G. C. & Tamuli, Jyotiprakash 2003. Asamiya. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 391–443. London: Routledge.
- Kaye, Alan S. 1997. Hindi-Urdu phonology. In A. S. Kaye & P. T. Daniels (eds.), *Phonologies of Asia and Africa*, vol. 2, 637–652. Winona Lake: Eisenbrauns.
- Keane, Elinor 2004. Tamil. *Journal of the International Phonetic Association* 34(1): 111–116.
- Kelkar, Ashok R. & Trisal, Pran Nath 1964. Kashmiri word phonology: a first sketch. *Anthropological Linguistics* 6(1): 13–22.
- Khan, Sameer ud Dowla 2010. Bengali (Bangladeshi Standard). *Journal of the International Phonetic Association* 40(2): 221–225.
- Khatiwada, Rajesh 2009. Nepali. *Journal of the International Phonetic Association* 39(3): 373–380.
- Khubchandani, Lachman M. 2003. Sindhi. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 622–658. London: Routledge.
- Koul, Omkar N. & Wali, Kashi 2006. *Modern Kashmiri Grammar*. Springfield, VA: Dunwoody Press.
- Krishnamurti, Bh. 1998. Telugu. In S. B. Steever (ed.), *The Dravidian Languages*, 202–240. London: Routledge.
- Krishnamurti, Bh. & Gwynn, J. P. L. 1985. *A Grammar of Modern Telugu*. Delhi: Oxford University Press.
- Lado, Robert 1957. *Linguistics Across Cultures*. Ann Arbor: University of Michigan Press.
- Mahanta, Shakuntala 2012. Assamese. *Journal of the International Phonetic Association* 42(2): 217–224.
- Mistry, P. J. 1997. Gujarati phonology. In A. S. Kaye & P. T. Daniels (eds.), *Phonologies of Asia and Africa*, vol. 1, 653–674. Winona Lake: Eisenbrauns.
- Moran, Steven & McCloy, Daniel (eds.) 2019. *PHOIBLE 2.0*. Jena: Max Planck Institute for the Science of Human History. doi:10.5281/zenodo.2626687
- Nihalani, Paroo 1995. Sindhi. *Journal of the International Phonetic Association* 25(2): 95–98.
- Ohala, Manjari 1983. *Aspects of Hindi Phonology*. Delhi: Motilal Banarsidass.
- Ohala, Manjari 1994. Hindi. *Journal of the International Phonetic Association* 24(1): 35–38.
- Katre, Sumitra Mangesh 1966. *The Formation of Konkani*. Poona: Deccan College.
- Pandharipande, Rajeshwari V. 1997. *Marathi* (Descriptive Grammars). London: Routledge.
- Ramaswami, N. 1999. *Common Linguistic Features in Indian Languages: Phonetics*. Mysore: Central Institute of Indian Languages. (PHOIBLE source RA; per-inventory sources in `data/phoible/InventoryID-Bibtex.csv`: CIIL phonetic readers for Bengali, Gujarati, Kannada, Malayalam, Punjabi, Telugu, Urdu; Goswami 1978; Handoo 1973; Katre 1966; Davis 1984; Kelkar 1958; Berntsen & Nimbkar 1975; Srivastava 1962; Pattanayak 1966, 1972; Kubchandani 1963; Ramaswami n.d.; Ohala 1983; Bhat 1968.)
- Ray, Tapas S. 2003. Oriya. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 445–522. London: Routledge.
- Raza, Sarfraz, Zahid, Agha Furrukh & Raza, Usman 2004. Phonemic inventory of Sindhi and acoustic analysis of voiced implosives. Lahore: CRULP.
- Riccardi, Theodore 2003. Nepali. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 538–579. London: Routledge.
- Schmidt, Ruth Laila 1999. *Urdu: An Essential Grammar*. London: Routledge.
- Shackle, Christopher 2003. Panjabi. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 581–621. London: Routledge.
- Sridhar, S. N. 1990. *Kannada* (Descriptive Grammars). London: Routledge.
- Steever, Sanford B. 1998. Kannada. In S. B. Steever (ed.), *The Dravidian Languages*, 129–157. London: Routledge.
- Yadav, Ramawatar 1996. *A Reference Grammar of Maithili*. Berlin: Mouton de Gruyter.
- Yadav, Ramawatar 2003. Maithili. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 477–497. London: Routledge.
