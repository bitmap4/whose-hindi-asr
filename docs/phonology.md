# Phonology (W2): inventories, contrasts, predictions

Owner: W2. Code: `src/salproj/phonology.py`, `scripts/phonology/`. Outputs: `prereg/*`.
No ASR output was read to build any part of this. Inputs: phoneme inventories, primary descriptions (pages cited), speaker metadata, and the LAHAJA reference columns (pooled `text`/`verbatim` table; reference-only power simulation).
Revised 2026-10-18 after `reviews/prereg_review.md` (finding IDs F-…).

Rebuild:

```
scripts/phonology/fetch_phoible.sh                      # PHOIBLE v2.0 into data/phoible/ (git-ignored)
uv run python scripts/phonology/derive_predictions.py   # writes prereg/*.csv
uv run python scripts/phonology/check_phonology.py      # self-checks
# reference-only tables and simulations (Ada): see §10
```

## 1. PHOIBLE data

- Repository `github.com/phoible/dev`, tag `v2.0`, commit `862bec9af5db42e3c9ceedeaa378bf4c6fa0ec8b` (release "PHOIBLE 2.0", 2019-04-03).
- Files: `data/phoible.csv` (105,467 phoneme rows, sha256 `cc19b7a1…b618`, checked by the derive script), `mappings/InventoryID-Bibtex.csv`, `data/phoible-references.bib`.
- Licence: data CC BY-SA 3.0 (phoible.org footer, checked 2026-10-17); repository `LICENSE` is MIT (code). The proposal's "CC BY 4.0" for PHOIBLE is wrong. Cite Moran & McCloy (2019).
- The `Allophones` column is read too (FLAP and F, §5).

## 2. Inventory selection

Rule (mechanical, `select_inventory_ids`): every PHOIBLE inventory whose Glottocode equals the L1's Glottocode, or whose ISO 639-3 code is in the L1's accepted list (`LANGUAGES` in the code), plus two documented reassignments. All 53 inventories: `prereg/inventories_selected.csv`.

| L1 | Glottocode | Inventories (PHOIBLE ID, source) | n |
|---|---|---|---|
| Hindi | hind1269 | 176 SPA, 354 UPSID, 1728 RA, 2190 UZ (Ohala 1994), 2542 EA (Kaye 1997) | 5 |
| Assamese | assa1263 | 1706 RA, 2159 UZ (Mahanta 2012), 2598 EA (Goswami & Tamuli 2003) | 3 |
| Bengali | beng1280 | 177 SPA, 250 UPSID, 1711 RA, 2162 UZ (Khan 2010, Dhaka), 2624 EA (Barman 2011, Dhaka) | 5 |
| Bodo | bodo1269 | 263 UPSID; 1197 PH and 1714 RA (reassigned, below) | 3 |
| Dogri | dogr1250 | not in PHOIBLE; DGO-GHAI1980 (Ghai 1980) | 1 |
| Gujarati | guja1252 | 1725 RA, 2452 EA (Mistry 1997) | 2 |
| Kannada | nucl1305 | 1734 RA, 2277 EA (Steever 1998) | 2 |
| Kashmiri | kash1277 | 174 SPA, 389 UPSID, 1738 RA | 3 |
| Konkani | konk1267 (ISO knn) | 422 UPSID, 1747 RA | 2 |
| Maithili | mait1250 | 1761 RA, 2302 EA (Yadav 2003) | 2 |
| Malayalam | mala1464 | 1762 RA, 2559 EA (Asher & Kumari 1997) | 2 |
| Marathi | mara1378 | 1766 RA | 1 |
| Nepali | nepa1254, ISO nep | 488 UPSID, 1772 RA, 2204 UZ (Khatiwada 2009), 2342 EA (Riccardi 2003) | 4 |
| Odia | oriy1255 | 1775 RA, 2495 EA (Ray 2003) | 2 |
| Punjabi | panj1256 | 175 SPA, 1780 RA, 2479 EA (Shackle 2003; Bhatia 1993) | 3 |
| Sindhi | sind1272 | 1148 PH (Nihalani 1995), 1786 RA, 2437 EA (Nihalani 1995), 2508 EA (Raza et al. 2004) | 4 |
| Tamil | tami1289 | 1058 PH (Keane 2004), 1788 RA, 2611 EA (Annamalai & Steever 1998) | 3 |
| Telugu | telu1262 | 8 SPA, 568 UPSID, 1791 RA, 2387 EA (Krishnamurti 1998) | 4 |
| Urdu | urdu1245 | 1797 RA, 2466 EA (Kaye 1997) | 2 |

Source codes: PH = PHOIBLE's own transcriptions, UZ = UZ-PhonCorpus (JIPA Illustrations), EA = Eurasian Phonologies Database, UPSID, SPA = Stanford Phonology Archive, RA = Ramaswami (1999), a compilation of CIIL phonetic readers and grammars.

Coverage findings:

- **Bodo**: PHOIBLE files two Bodo descriptions under `boro1277` / `bwo` (Boro of Ethiopia). 1714 (RA) is from Bhat (1968) *Boro Vocabulary*, Deccan College (PHOIBLE's own `Bhat1968` entry has ISO `brx`); 1197 (PH) is from Bhattacharya (1977), Gauhati University. Both have tones and no ejectives. Both are reassigned to Bodo (`REASSIGNED_INVENTORIES`).
- **Dogri**: no PHOIBLE inventory under any code or name. Hand-coded from Ghai (1980), §3.
- **Konkani, Maithili, Kashmiri, Sindhi**: in PHOIBLE. Konkani is `konk1267`/`knn`; LAHAJA's 7 Konkani speakers are from Goa (`gom`, W1). UPSID 422 uses Goan and Kanara Christian dialects.
- **Variety check** (F-M1): Bengali 2162, 2624 describe Dhaka; Sindhi 1148, 2437, 2508 describe Pakistani varieties. Dropping them (when ≥ 2 inventories remain) changes no mechanical status (checked 2026-10-18).
- **Duplicate-source check**: 250 (UPSID) and 177 (SPA) both code Ferguson & Chowdhury (1960); 1714 and 263 both code Bhat (1968); 2437 and 1148 both code Nihalani (1995). Dropping 250, 1714, 2437 changes six mechanical cells: Bengali FLAP have → tie (candidate contrast) and five exploratory cells (Bengali F, Bodo ASP, VOICING, V_B, Sindhi NASAL_LEX). Robustness R5 should include this variant.
- **Data quality**: RA inventories omit segments (RA Urdu 1797 has no /s/ and no /l/; RA Oriya 1775 has no oral /a/). PH/UZ codings omit nasal vowels for Hindi 2190 and Bengali 2162. RA and SPA write the palatal sibilant श as `ç`; this is now read as ʃ (F-M2). Two statements of the first version of this file were wrong ("RA Hindi 1728 has no /ʃ/"; "Bengali … RA and SPA write it s"): both inventories have `ç`.

## 3. Non-PHOIBLE inventory: Dogri

File `prereg/inventories_nonphoible.csv`, inventory `DGO-GHAI1980`. Source: Ghai, Ved Kumari 1980. Contributions to Dogri phonetics and phonology. *Annual Report of the Institute of Phonetics, University of Copenhagen (ARIPUC)* 14: 31–94 (PDF at `tidsskrift.dk/ARIPUC/article/view/131736`).

- Consonants (p. 65, "Dogri has twenty-eight consonants"): k c ʈ t̪ p · kʰ cʰ ʈʰ t̪ʰ pʰ · ɡ ɟ ɖ d̪ b · ŋ ɲ ɳ n m · ɽ ɾ · l · ʃ s h · j w. /h/ is marginal ("phonemic status of h is doubtful", p. 65). /w/ is from the text under the table. The palatal series is coded c ɟ (counts as the postalveolar affricate class).
- Vowels (p. 34): 10 oral iː ɪ eː ɛː ə aː ɔː oː ʊ uː; 5 nasal ĩ ũ ɛ̃ ɔ̃ ã.
- Tones (pp. 53–54): three tones from lost (voiced) aspiration; a word-initial voiced aspirate loses voice (Hindi *ghar* → Dogri [kə̀r]-type forms).
- No /f/, /z/ in Ghai (1980).

## 4. Contrasts

Defined in `CONTRASTS`; `prereg/contrasts.csv`. Targets are `salproj.hindi_phones` symbols (G2P alphabet); `contrasts.csv` also gives PHOIBLE spellings. `phone_roles(phones, c, word)` returns T (target), C (comparison) or none for each phone; `token_role(word, phones)` serves SCHWA_FINAL; `c_w(...)` gives word-level C_w.

Candidates for the confirmatory family (rule in prereg §3). After the power screen (prereg §6.3) and the Odia SCHWA_FINAL recoding (round-2 review R2-1) the confirmatory family is **K = 3: CORONAL_NE, BREATHY, VLEN**; SCHWA_FINAL (power 0.475 after the rerun), SIB_SH (0.495) and FLAP (0.285) are exploratory.

| ID | Hindi targets | Comparison phones | L1 has the contrast if its inventory has | Predicted substitution |
|---|---|---|---|---|
| CORONAL_NE | t̪ t̪ʰ d̪ d̪ʱ ʈ ʈʰ ɖ ɖʱ tʃ tʃʰ dʒ dʒʱ | consonants except s z ʃ ʂ | plain stops at ≥ 2 of dental/alveolar/retroflex **and** a palatal-region affricate or palatal stop (worse of the two scores) | one alveolar stop series; tʃ → s, dʒ → z |
| BREATHY | bʱ d̪ʱ ɖʱ dʒʱ ɡʱ | consonants except b d̪ ɖ dʒ ɡ | a breathy or voiced-aspirated stop/affricate | Cʱ → C; Dogri, Punjabi: C + tone |
| SIB_SH | ʃ (ʂ) | consonants except s | a voiceless non-anterior sibilant (ʃ ɕ ʂ ç) | ʃ → s (Tamil: s or tʃ) |
| FLAP | ɽ ɽʱ | consonants except ɖ ɖʱ r | ɽ as a phoneme or as an allophone | ɽ → ɖ (r if no ɖ) |
| VLEN | ɪ iː ʊ uː (+ nasal), not word-final | vowels, not word-final | two high front and two high back oral vowels by length or tenseness (0.5 if one side) | iː/ɪ → i, uː/ʊ → u |
| SCHWA_FINAL | word ending in an obstruent after a deleted final schwa (`token_role` T) | vowel-final words | literature (§9): native words may end in an obstruent | final vowel added, or the word split |

Exploratory: Z (z; L1 has z, or dz beside a voiced palatal affricate), F (f/ɸ as phoneme or allophone), NASAL_LEX (lexical nasal vowels; no है/हैं, no inflectional -ें -ों -ीं -एँ), SIB_S (L1 has /s/), ASP, VOICING, V_B, and DENT_RETRO, AFFRIC (the two parts of CORONAL_NE, for the atlas). The first draft's SIB, NASAL and SCHWA are replaced by SIB_SH/SIB_S, NASAL_LEX and SCHWA_FINAL (F-B3).

Theory for every contrast: contrastive analysis (Lado 1957) gives the candidate; an L_s = 1 cell is a candidate single-category assimilation (PAM-L2, Best & Tyler 2007) inferred from the inventory; SLM (Flege 1987, 1995) predicts that "new" sounds (no L1 counterpart) are learned better than "similar" ones, and SLM-r (Flege & Bohn 2021) makes L2 input the main factor, which the inventory does not show.

## 5. Derivation of L_s

- Per inventory: lack = mean of the predicate on core segments (PHOIBLE `Marginal` removed) and on all segments: 0 = present, 0.5 = only marginal (loanword) segments, 1 = absent (AFFRIC and VLEN have partial scores). FLAP and F also see the inventory's PHOIBLE allophones (phone availability, F-B4).
- FLAP: a nasalised flap [ɽ̃] (an allophone of /n/ in Hindi 2190 and of /ŋ/ in Nepali 2204) does not count (R2-6). Only 12 of 53 inventories have allophone data; an inventory without it is scored on its phonemes only, so it can count as lacking [ɽ] although the language has the allophone (Kashmiri: only SPA 174 has allophones, and it lists [ɽ]; Kashmiri stays FLAP-lack). FLAP is exploratory.
- Graded L = mean over the L1's inventories. **Status: lack if graded L > 0.5, have if < 0.5, tie if = 0.5.** Ties are excluded from that contrast's primary models (F-M1). Hindi has status have for every contrast (asserted in code).
- Sensitivity columns in `prereg/predictions.csv`: `union`, `best_source` (PH/UZ first, then non-PHOIBLE, EA, UPSID, SPA, RA), `ra_only` (one uniform source; no Dogri), `old_rule` (first-draft predicates: no allophones, Z = z only), `status_threshold_ge` (≥ 0.5 rule). An intersection rule was dropped: Hindi would lack 9 of 12 contrasts.

**Overrides** (`prereg/overrides.csv`; each needs a primary source read by W2, with page; the code refuses a row without a page):

| L1 | Contrast | Mechanical → final | Source (page) | Reason |
|---|---|---|---|---|
| Odia | FLAP | lack → have | Grierson 1903 (LSI V(2)): 379 | ḍ, ḍh pronounced ṛ, ṛh (Cuttack *paṛiba*); ṛ disappears further south (Puri) |
| Malayalam | FLAP | lack → have | Namboodiripad & Garellek 2017: 112 | word-medial /ʈ ɖ/ usually [ɽ] |
| Nepali | FLAP | tie → have | Khatiwada 2009: 374 | after a vowel /ɖ/ is a retroflex flap |
| Telugu | FLAP | tie → have | Bhaskararao & Ray 2017: 235 | intervocalic /ɖ ɖʱ/ are flaps |
| Gujarati | VLEN | tie → lack | Fischer-Jørgensen 1968: 35 | eight vowels /i e ɛ a ɔ o u ə/: one i, one u |
| Marathi | VLEN | have → lack | Grierson 1905 (LSI VII): 22 | i/u length set by position, not lexical |
| Bengali | SIB_S | have → lack | Khan 2010: 224 | Kolkata Standard does not contrast /ʃ/ and /s/ |
| Tamil | SIB_SH | substitution only | Keane 2004: 112 | [s] is the usual intervocalic form of /tʃ/; Hindi ʃ → s or tʃ |

Cells checked against a primary source and left mechanical: Tamil FLAP have (Keane 2004: 112, "a voiced stop or a flap is found between vowels"; PHOIBLE 1058 allophone); Marathi FLAP lack (Grierson 1905: 22: ḍ after vowels is ṛ only in some dialects of Berar and the Central Provinces); Odia SIB_SH lack (Grierson 1903: 379: the three sibilants are pronounced alike as s); Nepali VLEN lack (Khatiwada 2009: 378: no length opposition in the spoken language).

Cells left mechanical because no primary source could be read: Kashmiri, Kannada, Konkani FLAP (lack); Gujarati and Maithili FLAP (tie); Maithili and Konkani SIB_SH (tie); Urdu SIB_S (tie; RA 1797 omits /s/).

Rule changes after seeing inventory results (no ASR data existed or was read), all declared and all in R5 (F-m4): Z accepts dz beside a voiced palatal affricate; the first threshold ≥ 0.5 became the ternary rule; the tone substitution is limited to Dogri and Punjabi (aspirate tonogenesis), not Bodo.

## 6. Status matrix (graded L; **bold** = lack, _italic_ = tie)

| L1 | CORONAL_NE | BREATHY | SIB_SH | FLAP | VLEN | SCHWA_FINAL | DENT_RETRO | AFFRIC | Z | F | NASAL_LEX | SIB_S | ASP | VOICING | V_B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hindi | 0 | 0 | 0.1 | 0.1 | 0 | 0 | 0 | 0 | 0.1 | 0.1 | 0.2 | 0 | 0 | 0 | 0 |
| Assamese | **1** | 0 | **1** | **1** | **0.67** | 0 | **1** | **1** | 0 | **1** | 0 | 0 | 0 | 0 | 0 |
| Bengali | 0 | 0 | 0 | 0.4 | **1** | 0 | 0 | 0 | **1** | **0.6** | 0.2 | **1** | 0 | 0 | 0.4 |
| Bodo | **1** | **1** | **1** | **1** | **1** | _0.5_ | **1** | **0.83** | 0 | **0.67** | **1** | 0 | 0.33 | 0.33 | 0.33 |
| Dogri | 0 | **1** | 0 | 0 | 0 | 0 | 0 | 0 | **1** | **1** | 0 | 0 | 0 | 0 | 0 |
| Gujarati | 0 | 0 | 0 | _0.5_ | **1** | _0.5_ | 0 | 0 | **1** | _0.5_ | 0 | 0 | 0 | 0 | 0 |
| Kannada | 0 | 0 | 0 | **1** | 0 | _0.5_ | 0 | 0 | _0.5_ | 0 | **1** | 0 | 0 | 0 | 0 |
| Kashmiri | 0 | **1** | 0 | **0.67** | 0 | _0.5_ | 0 | 0 | 0 | **0.67** | 0 | 0 | 0 | 0 | 0 |
| Konkani | 0 | _0.5_ | _0.5_ | **1** | _0.5_ | _0.5_ | 0 | 0 | _0.5_ | **0.75** | _0.5_ | 0 | _0.5_ | 0 | 0 |
| Maithili | 0 | 0 | _0.5_ | _0.5_ | **1** | _0.5_ | 0 | 0 | **1** | **1** | _0.5_ | 0 | 0 | 0 | _0.5_ |
| Malayalam | 0 | _0.5_ | 0 | 0 | 0 | **0.75** | 0 | 0 | **1** | _0.5_ | **1** | 0 | _0.5_ | 0 | 0 |
| Marathi | 0 | 0 | 0 | **1** | **1** | 0 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 |
| Nepali | 0.25 | 0 | **0.75** | 0 | **0.75** | 0 | 0 | 0.25 | **1** | **0.75** | 0.25 | 0 | 0 | 0 | _0.5_ |
| Odia | 0 | 0 | **1** | 0 | **1** | _0.5_ | 0 | 0 | **1** | **1** | 0 | 0 | 0 | 0 | 0 |
| Punjabi | 0 | **1** | 0 | 0 | 0 | 0 | 0 | 0 | 0.33 | 0.33 | 0 | 0 | 0 | 0 | 0 |
| Sindhi | 0 | 0 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 0 | _0.5_ | 0 | 0 | 0 | 0 |
| Tamil | 0 | **1** | **0.67** | 0.33 | 0 | **1** | 0 | 0 | **1** | **0.67** | **1** | 0.33 | **1** | 0.17 | 0 |
| Telugu | 0.06 | 0.12 | 0 | 0 | 0 | **1** | 0 | 0.06 | **0.75** | 0.12 | **1** | 0.12 | 0.12 | 0 | 0 |
| Urdu | 0 | 0 | 0 | 0 | 0 | _0.5_ | 0 | 0 | 0 | 0 | 0 | _0.5_ | 0 | 0 | 0 |

## 7. Per-L1 summary (candidate contrasts)

- **Hindi** (native baseline): have everywhere.
- **Assamese**: lacks CORONAL_NE (one alveolar stop series, no affricates), SIB_SH, FLAP, VLEN (front only; /u ʊ/ contrast). Final obstruents occur (Mahanta 2012: 222).
- **Bengali**: lacks VLEN. s/ʃ: one category in Kolkata (Khan 2010: 224; exploratory SIB_S).
- **Bodo**: lacks CORONAL_NE, BREATHY, SIB_SH, FLAP, VLEN; SCHWA_FINAL tie (no page read).
- **Dogri**: lacks BREATHY (tone instead; Ghai 1980: 53–54).
- **Gujarati**: lacks VLEN (Fischer-Jørgensen 1968: 35); FLAP and SCHWA_FINAL ties.
- **Kannada**: lacks FLAP (mechanical); SCHWA_FINAL tie (Grierson 1906: 286: words must end in a vowel, but the added u is often dropped).
- **Kashmiri**: lacks BREATHY, FLAP (2 of 3 inventories; SPA 174 lists [ɽ] as an allophone).
- **Konkani**: lacks FLAP; ties on BREATHY, SIB_SH, VLEN, SCHWA_FINAL (UPSID 422 and RA 1747 disagree).
- **Maithili**: lacks VLEN; ties on SIB_SH, FLAP, SCHWA_FINAL.
- **Malayalam**: lacks SCHWA_FINAL (0.75: final sonorants only, Namboodiripad & Garellek 2017: 112, 115); BREATHY tie.
- **Marathi**: lacks FLAP, VLEN (Grierson 1905: 22). Final schwa not pronounced (Grierson 1905: 21).
- **Nepali**: lacks SIB_SH, VLEN (Khatiwada 2009: 378); has [ɽ] (p. 374).
- **Odia**: lacks SIB_SH, VLEN; SCHWA_FINAL tie (standard Katki Odia keeps or adds a final vowel, Grierson 1903: 378–379 and Guru, Nayak & Sanyal 2025: 186, but Sambalpuri has C-final words, pp. 185, 187, and 5 of the 8 LAHAJA Odia speakers are from western Odisha); has [ɽ] (Grierson 1903: 379; Sambalpuri ɡoɽ, Guru et al. 2025: 185).
- **Punjabi**: lacks BREATHY (tone).
- **Sindhi**: lacks SCHWA_FINAL (native words in Nihalani 1995: 97 end in vowels).
- **Tamil**: lacks BREATHY, SIB_SH, SCHWA_FINAL (Keane 2004: 114); has [ɽ] (p. 112). Exploratory: ASP lack, VOICING weak (0.17).
- **Telugu**: lacks SCHWA_FINAL (Bhaskararao & Ray 2017: 234); has [ɽ] (p. 235).
- **Urdu**: have everywhere; SCHWA_FINAL tie (no Urdu page read).

## 8. Distances for H2 (`prereg/distances.csv`)

- `d_contrast_graded_tested` (primary for H2): mean graded L over the K confirmatory contrasts (ties count 0.5); `d_contrast_mechanical_tested`: the same without overrides.
- `d_jaccard_inventory`, `d_jaccard_consonants`: 1 − Jaccard between consensus inventories (coarse segments in ≥ half of an L1's inventories; dental/alveolar merged, consonant length dropped, palatal stops and postalveolar affricates merged, `ç` = ʃ, tones and diphthongs dropped).
- `d_feature_hindi_to_l1`: mean over Hindi consensus segments of the share of PHOIBLE features that differ from the nearest L1 segment (PAM-style, asymmetric).
- Primary H2 distance (round-2 review R2-3): `d_contrast_graded_candidates` = mean graded L over the 6 candidates, fixed before the power screen; SCHWA_FINAL cells marked "none read" are missing. Values: Bodo 1.00; Assamese 0.61; Tamil, Konkani 0.50; Odia 0.42; Maithili 0.40; Kashmiri, Marathi 0.33; Gujarati 0.30; Nepali 0.29; Kannada 0.25; Bengali 0.23; Malayalam 0.21; Telugu 0.20; Punjabi, Sindhi, Dogri 0.17; Urdu 0.00. `d_contrast_graded_tested` (K = 3) is a robustness variant.

## 9. SCHWA_FINAL coding (`prereg/schwa_coding.csv`)

Criterion: lack iff native words of the L1 cannot end in an obstruent. Graded: 1 = no word-final consonants; 0.75 = final sonorants only; 0 = final obstruents occur; 0.5 = tie (no primary page read, or the source is mixed). Every non-tie row cites a page (the code refuses one without).

| Graded | L1s | Sources (page) |
|---|---|---|
| 1 | Sindhi, Tamil, Telugu | Nihalani 1995: 97; Keane 2004: 114; Bhaskararao & Ray 2017: 234 |
| 0.75 | Malayalam | Namboodiripad & Garellek 2017: 112, 115 |
| 0 | Hindi, Assamese, Bengali, Dogri, Marathi, Nepali, Punjabi | Ohala 1994: 37; Mahanta 2012: 222; Khan 2010: 224; Ghai 1980: 65; Grierson 1905: 21; Khatiwada 2009: 379; Hussain et al. 2020: 295 |
| 0.5 (tie) | Bodo, Gujarati, Kannada, Kashmiri, Konkani, Maithili, Odia, Urdu | Kannada: Grierson 1906: 286 (mixed); Odia: Guru, Nayak & Sanyal 2025: 185–187 vs Grierson 1903: 378–379 (variety of the speakers mixed); others: no primary page read |

Notes: Sindhi is coded from the transcribed passage (native words vowel-final; final consonants only in Perso-Arabic loans *axɪr*, *kəbul*). Punjabi uses the Lyallpuri (Pakistan) Illustration. Telugu: final /m/ is phonetically [ʋ̃], so all native words end in vocoids (p. 234); the reviewer's 0.75 was not adopted.

## 10. Reference-only tables, standardisation pairs, power simulation

- `scripts/phonology/extract_refs.py`: copies the LAHAJA reference columns (no audio) to `data/derived/lahaja_refs.parquet`.
- `scripts/phonology/text_verbatim_pairs.py` (Ada, `ada_textverb.sbatch`): pooled `text` → `verbatim` differences → `prereg/text_verbatim_pairs.csv`. W2 selected `prereg/standardisation_pairs.csv` from it by hand, without L1 information (rules in that file's header).
- `scripts/phonology/build_power_table.py` (Ada): eligible reference tokens of non-native speakers, P1 roles, L1 status (`data/derived/power/`).
- `scripts/phonology/power_p1.R` (Ada, `ada_power.sbatch`, R env `scripts/phonology/ada_salr.yml`): simulation of the P1 test; `power_summary.py` writes `prereg/power.csv`. Spec and results: prereg §6.3.
- Power at OR = 2 (α = 0.05/6, 200 simulations each): VLEN 0.92, CORONAL_NE 0.64, BREATHY 0.56, SIB_SH 0.495, SCHWA_FINAL 0.475 (rerun after the Odia tie; 0.56 before), FLAP 0.285. Null rejection (100 each): 0–2 % at α/6, 2–8 % at 0.05. Raw per-simulation files are on Ada (`~/sal-project/w2/results/power/`; round-1 SCHWA_FINAL files in `results/power_r1_superseded/`); `results/power/` is git-ignored.
- `scripts/phonology/word_freq.py` (Ada, `ada_word_freq.sbatch`): counts every normalised LAHAJA `text` type in hiwiki-20261001 → `prereg/word_freq.csv`.
- H3 sites: every closed-list site, found by `salproj.analysis.h3.sites` (reference-only; prereg §8 and `prereg/amendment-01.md`). There is no sample and no annotation; the former sampler `scripts/phonology/h3_sample_sites.py` was removed.

## 11. Exploratory (literature) predictions, not confirmatory

- ʋ → b for Bengali, Assamese, Odia (cognate mapping; no primary page read, so not coded).
- Tamil voicing: word-initial devoicing of Hindi b d ɖ ɡ dʒ (Keane 2004 codes voiced stops as loanword-only; mechanical graded 0.17).
- Assamese s → x (historical s > x; proposal Table 3). Not inventory-derived.

## References

- Annamalai, E. & Steever, Sanford B. 1998. Modern Tamil. In S. B. Steever (ed.), *The Dravidian Languages*, 100–128. London: Routledge.
- Asher, R. E. & Kumari, T. C. 1997. *Malayalam*. London: Routledge.
- Barman, Binoy 2011. A contrastive analysis of English and Bangla phonemics. *Dhaka University Journal of Linguistics* 2(4): 19–42.
- Barr, Dale J., Levy, Roger, Scheepers, Christoph & Tily, Harry J. 2013. Random effects structure for confirmatory hypothesis testing: keep it maximal. *Journal of Memory and Language* 68: 255–278.
- Best, Catherine T. & Tyler, Michael D. 2007. Nonnative and second-language speech perception. In O.-S. Bohn & M. J. Munro (eds.), *Language Experience in Second Language Speech Learning*, 13–34. Amsterdam: Benjamins.
- Bhaskararao, Peri & Ray, Arpita 2017. Telugu. *Journal of the International Phonetic Association* 47(2): 231–241. doi:10.1017/S0025100316000207
- Bhat, D. N. S. 1968. *Boro Vocabulary (with a grammatical sketch)*. Poona: Deccan College.
- Bhatia, Tej K. 1993. *Punjabi: A Cognitive-Descriptive Grammar*. London: Routledge.
- Bhattacharya, Pramod Chandra 1977. *A Descriptive Analysis of the Boro Language*. Gauhati: Gauhati University.
- Clark, Herbert H. 1973. The language-as-fixed-effect fallacy. *Journal of Verbal Learning and Verbal Behavior* 12: 335–359.
- Ferguson, Charles A. & Chowdhury, Munier 1960. The phonemes of Bengali. *Language* 36: 22–59.
- Fischer-Jørgensen, Eli 1968. Phonetic analysis of breathy (murmured) vowels in Gujarati. *ARIPUC* 2: 35–85. doi:10.7146/aripuc.v2i.130674
- Flege, James Emil 1987. The production of "new" and "similar" phones in a foreign language. *Journal of Phonetics* 15: 47–65.
- Flege, James Emil 1995. Second language speech learning: theory, findings, and problems. In W. Strange (ed.), *Speech Perception and Linguistic Experience*, 233–277. Timonium, MD: York Press.
- Flege, James Emil & Bohn, Ocke-Schwen 2021. The revised Speech Learning Model (SLM-r). In R. Wayland (ed.), *Second Language Speech Learning*, 3–83. Cambridge: CUP.
- Ghai, Ved Kumari 1980. Contributions to Dogri phonetics and phonology. *ARIPUC* 14: 31–94.
- Goswami, G. C. & Tamuli, Jyotiprakash 2003. Asamiya. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 391–443. London: Routledge.
- Grierson, George A. 1903. *Linguistic Survey of India*, vol. V, part II: *Specimens of the Bihārī and Oriyā Languages*. Calcutta: Superintendent of Government Printing. (Reprint Delhi: Motilal Banarsidass 1968; scan archive.org `in.ernet.dli.2015.42223`.)
- Grierson, George A. 1905. *Linguistic Survey of India*, vol. VII: *Specimens of the Marāṭhī Language*. Calcutta. (Scan archive.org `in.ernet.dli.2015.32107`.)
- Grierson, George A. 1906. *Linguistic Survey of India*, vol. IV: *Muṇḍā and Dravidian Languages*. Calcutta. (Scan archive.org `in.ernet.dli.2015.42222`.)
- Guru, Pratikshya, Nayak, Anusuya & Sanyal, Paroma 2025. Prosodic licensing of /o/ in Katki and Sambalpuri: a nonce-based study. In *Proceedings of FASAL-15*, 184–200 (pp. 184–188 read). ojs.ub.uni-konstanz.de/jsal/index.php/fasal/article/view/354
- Holm, Sture 1979. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6: 65–70.
- Hussain, Qandeel, Proctor, Michael, Harvey, Mark & Demuth, Katherine 2020. Punjabi (Lyallpuri variety). *Journal of the International Phonetic Association* 50(2): 282–297. doi:10.1017/S0025100319000021
- Kaye, Alan S. 1997. Hindi-Urdu phonology. In A. S. Kaye & P. T. Daniels (eds.), *Phonologies of Asia and Africa*, vol. 2, 637–652. Winona Lake: Eisenbrauns.
- Keane, Elinor 2004. Tamil. *Journal of the International Phonetic Association* 34(1): 111–116. doi:10.1017/S0025100304001549
- Kelkar, Ashok R. & Trisal, Pran Nath 1964. Kashmiri word phonology: a first sketch. *Anthropological Linguistics* 6(1): 13–22.
- Khan, Sameer ud Dowla 2010. Bengali (Bangladeshi Standard). *Journal of the International Phonetic Association* 40(2): 221–225. doi:10.1017/S0025100310000071
- Khatiwada, Rajesh 2009. Nepali. *Journal of the International Phonetic Association* 39(3): 373–380. doi:10.1017/S0025100309990181
- Krishnamurti, Bh. 1998. Telugu. In S. B. Steever (ed.), *The Dravidian Languages*, 202–240. London: Routledge.
- Lado, Robert 1957. *Linguistics Across Cultures*. Ann Arbor: University of Michigan Press.
- Mahanta, Shakuntala 2012. Assamese. *Journal of the International Phonetic Association* 42(2): 217–224. doi:10.1017/S0025100312000096
- Mistry, P. J. 1997. Gujarati phonology. In A. S. Kaye & P. T. Daniels (eds.), *Phonologies of Asia and Africa*, vol. 1, 653–674. Winona Lake: Eisenbrauns.
- Moran, Steven & McCloy, Daniel (eds.) 2019. *PHOIBLE 2.0*. Jena: Max Planck Institute for the Science of Human History. doi:10.5281/zenodo.2626687
- Namboodiripad, Savithry & Garellek, Marc 2017. Malayalam (Namboodiri dialect). *Journal of the International Phonetic Association* 47(1): 109–118. doi:10.1017/S0025100315000407
- Nihalani, Paroo 1995. Sindhi. *Journal of the International Phonetic Association* 25(2): 95–98.
- Ohala, Manjari 1983. *Aspects of Hindi Phonology*. Delhi: Motilal Banarsidass.
- Ohala, Manjari 1994. Hindi. *Journal of the International Phonetic Association* 24(1): 35–38.
- Ramaswami, N. 1999. *Common Linguistic Features in Indian Languages: Phonetics*. Mysore: CIIL. (PHOIBLE source RA; per-inventory sources in `data/phoible/InventoryID-Bibtex.csv`.)
- Ray, Tapas S. 2003. Oriya. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 445–522. London: Routledge.
- Raza, Sarfraz, Zahid, Agha Furrukh & Raza, Usman 2004. Phonemic inventory of Sindhi and acoustic analysis of voiced implosives. Lahore: CRULP.
- Riccardi, Theodore 2003. Nepali. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 538–579. London: Routledge.
- Shackle, Christopher 2003. Panjabi. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 581–621. London: Routledge.
- Steever, Sanford B. 1998. Kannada. In S. B. Steever (ed.), *The Dravidian Languages*, 129–157. London: Routledge.
- Yadav, Ramawatar 2003. Maithili. In G. Cardona & D. Jain (eds.), *The Indo-Aryan Languages*, 477–497. London: Routledge.
