# Literature check: L1-informed, merger-aware CTC decoding

Date of check: 2026-11-22. Every entry below was found by web search and its metadata was checked against Crossref (DOI) or the arXiv API. "Closeness" compares the work with our method: typology-derived merger sets, marginalisation over merged spellings in CTC decoding, lexicon/LM picks the spelling, no accented training data, optional test-time merger detection from posteriors.

## Verdict

Already published:
- L1-derived pronunciation variants and phone-confusion rules added to the lexicon (HMM era, 1996-2012). Goronzy et al. (2004) and Schaden (2003) even derive variants without accented data, from native data or hand-written L1/L2 rules.
- Expert rules for Mandarin accent mergers (zh/z, n/l type) as lexicon variants (Liu and Fung 2003; Zhang et al. 2010).
- Typology inventories (PHOIBLE, Allophoible) to constrain or transfer phone recognisers across languages (Allosaurus, Allophant). These target unseen languages. None of them targets accented L2 speech.
- Unsupervised per-speaker pronunciation adaptation exists (Stemmer et al. 2004, HMM interpolation), and test-time adaptation for CTC exists (SUTA, SGEM). Both change model parameters. Neither one outputs an explicit set of merged contrasts.
- Benchmarks show the Indian-accent problem (Svarah, LAHAJA). They do not propose accent-specific decoding.

Looks new (no matching paper found):
- Use of PHOIBLE/typology to predict an L1-specific merger set for L2 ASR.
- Marginalisation of CTC acoustic probability over spellings that differ only by merged letters, inside an end-to-end grapheme decoder, with the LM/lexicon choosing the spelling. The closest analogues are HMM lexicon variants and phoneme-to-word WFST decoding (EESEN-style). These need a pronunciation lexicon. Our method works on graphemes directly.
- Unsupervised test-time detection of a speaker's mergers from the separation of a letter pair in that speaker's posteriors. I found no paper on this (searches on merger detection from posteriorgrams returned only unit-discovery work).
- Application of all of the above to non-native Hindi (LAHAJA reports the worst WER for North-East and South Indian speakers, which matches the merger hypothesis, but the authors do not model it).

Closest 3 papers to cite and differentiate from:
1. Goronzy, Rapp and Kompe (2004). L1 variants without accented data, then lexicon adaptation. Difference: HMM pronunciation lexicon, variants derived from a native-data phone recogniser, no typology, no end-to-end decoder.
2. Li et al. (2020), Allosaurus. PHOIBLE inventories restrict a universal phone recogniser at decoding time. Difference: target is unseen languages, phone output, no L2 accent and no LM-based spelling choice.
3. Livescu and Glass (2000) or Bouselmi et al. (2012), phone-confusion rules for non-native ASR. Difference: confusion rules are estimated from non-native data. We use typology and need no accented data.

Also cite as differentiation for the test-time part: Stemmer et al. (2004) and Lin et al. (2022, SUTA). Cite LAHAJA and Svarah for the problem statement.

## 1. L1-derived pronunciation variants and phonological rules (HMM era)

| Work | What it does | Closeness |
|---|---|---|
| Humphries, Woodland, Pearce. "Using accent-specific pronunciation modelling for robust speech recognition." ICSLP 1996. doi:10.21437/ICSLP.1996-588 | Learns context-dependent variants from transcribed accented speech with a decision tree and builds a new dictionary. About 20% error reduction cross-accent. | Medium. Lexicon variants per accent, but data-driven from accented data, native-accent (British) case. |
| Livescu, Glass. "Lexical modeling of non-native speech for automatic speech recognition." ICASSP 2000. doi:10.1109/ICASSP.2000.862074 | Context-independent phone confusion rules with probabilities estimated from non-native data, one model for all L1s. WER 20.9 to 18.8. | Medium-high. Confusion rules in the lexicon equal soft mergers. Needs non-native data. No L1 specificity. |
| Liu Yi, Pascale Fung. "Partial change accent models for accented Mandarin speech recognition." IEEE ASRU 2003. doi:10.1109/ASRU.2003.1318413 | Accent-specific phone changes for regional Mandarin. | Medium. Same idea of known accent substitutions, HMM acoustic models. |
| Schaden. "Generating non-native pronunciation lexicons by phonological rules." ICPhS 2003. https://www.internationalphoneticassociation.org/icphs-proceedings/ICPhS2003/papers/p15_2545.pdf | Hand-written postlexical rewrite rules per L1/L2 pair produce accented variants. | High in spirit: L1 rules, no accented data. Rules written by hand, not from typology. HMM lexicon. |
| Goronzy, Rapp, Kompe. "Generating non-native pronunciation variants for lexicon adaptation." Speech Communication 42(1):109-123, 2004. doi:10.1016/j.specom.2003.09.003 | Derives non-native variants using only native databases (L1 phone recogniser on L2 words), adds them to the dictionary, plus MLLR. 5.2% WER gain from dictionary. | Highest of the HMM work. Same "no accented data" claim. Different source of variants and no end-to-end model. |
| Raux. "Automated lexical adaptation and speaker clustering based on pronunciation habits for non-native speech recognition." Interspeech 2004. doi:10.21437/Interspeech.2004-253 | Adds frequent observed substitutions to the lexicon and clusters speakers by pronunciation habits. | Medium. Speaker clustering by habit is near our per-speaker merger detection, but supervised. |
| Stemmer, Steidl, Hacker, Noth. "Adaptation in the pronunciation space for non-native speech recognition." Interspeech 2004. doi:10.21437/Interspeech.2004-11 | Interpolates native HMMs to model non-native sounds, works for unsupervised online adaptation to one speaker. | Medium for the test-time part. Changes acoustic models, does not detect mergers. |
| Bouselmi, Fohr, Illina. "Combined acoustic and pronunciation modelling for non-native speech recognition." Interspeech 2007. doi:10.21437/Interspeech.2007-421; and "Multilingual recognition of non-native speech using acoustic model transformation and pronunciation modeling." Int. J. Speech Technology 15:203-213, 2012. doi:10.1007/s10772-012-9134-8 | Extracts L2-to-L1 phone confusions with L1 and L2 recognisers on non-native data, adds L1 phone paths to L2 HMMs. Later versions condition on graphemes. | Medium-high. L1-specific confusions, but needs non-native data. |
| Zhang, Shi, Qin. "Modeling syllable-based pronunciation variation for accented Mandarin speech recognition." ICPR 2010. doi:10.1109/ICPR.2010.397 | Expert rules for Southern-accented Mandarin, augmented dictionary with variant probabilities from forced alignment. | Medium-high. Expert merger rules plus lexicon. Not typology, not end-to-end. |

## 2. Typology databases in ASR

| Work | What it does | Closeness |
|---|---|---|
| Li, Dalmia, Li, Lee, Littell, Yao, et al. "Universal phone recognition with a multilingual allophone system" (Allosaurus). ICASSP 2020. doi:10.1109/ICASSP40776.2020.9054362 | Shared phone encoder plus allophone layer. PHOIBLE inventories restrict output for unseen languages (about 17% gain). | High for the typology part. Uses PHOIBLE at decode time, but for language coverage, not L2 accent. |
| Li, Dalmia, Mortensen, Li, Black, Metze. "Towards zero-shot learning for automatic phonemic transcription." AAAI 2020. doi:10.1609/aaai.v34i05.6341 | Predicts articulatory attributes, maps them to phonemes of unseen languages. | Low-medium. Typology-style features, no accent. |
| Glocker, Herygers, Georges. "Allophant: Cross-lingual phoneme recognition with articulatory attributes." Interspeech 2023. doi:10.21437/Interspeech.2023-772 | Introduces Allophoible (PHOIBLE plus allophones and attributes), zero-shot phoneme recognition on 84 languages. | Medium. Resource we could use. No accent. |
| Jain, Pal, Vuppala, Ghosh, Yarra. "An investigation of Indian native language phonemic influences on L2 English pronunciations." Interspeech 2023. https://www.isca-archive.org/interspeech_2023/jain23b_interspeech.html | Compares phonemes and phonotactics of 18 Indian L1s with IndicTIMIT English pronunciations. Analysis only. | Medium. Supports the L1-inventory hypothesis for Indian speakers. No decoder. |
| Lertpetchpun et al. "Learning-free L2-accented speech generation using phonological rules." arXiv:2603.07550, 2026. https://arxiv.org/abs/2603.07550 | Phonological rules on phoneme sequences plus multilingual TTS produce Spanish- and Indian-accented English with no accented data. | Medium. Same "rules, no accented data" idea, but for TTS. Could provide test data. |

No paper found that uses PHOIBLE or WALS to predict accent errors for L2 ASR.

## 3. Accent-robust and confusion-aware decoding for end-to-end models

| Work | What it does | Closeness |
|---|---|---|
| Ghorbani, Hansen. "Leveraging native language information for improved accented speech recognition." Interspeech 2018. doi:10.21437/Interspeech.2018-1378 | Multi-task E2E training with L1 data (Spanish, Indian languages). | Low-medium. Uses L1 at training time, not decoding. |
| Jain, Upreti, Jyothi. "Improved accented speech recognition using accent embeddings and multi-task learning." Interspeech 2018. doi:10.21437/Interspeech.2018-1864 | Accent embeddings and accent-ID multi-task training. | Low. Needs accented data. |
| Viglino, Motlicek, Cernak. "End-to-end accented speech recognition." Interspeech 2019. doi:10.21437/Interspeech.2019-2122 | CTC with accent embeddings and multi-task training. | Low. |
| Bruguier, Prabhavalkar, Pundak, Sainath. "Phoebe: Pronunciation-aware contextualization for end-to-end speech recognition." ICASSP 2019. doi:10.1109/ICASSP.2019.8682441 | Adds pronunciation information to E2E biasing. | Low-medium. Pronunciation fusion in E2E, not accent. |
| Chu, Combs, Wang, Picheny. "Accented speech recognition inspired by human perception." arXiv:2104.04627, 2021. https://arxiv.org/abs/2104.04627 | Compares grapheme and phoneme units, pre-exposure, dropout for unseen accents. | Low. |
| Prabhu, Jyothi, Ganapathy, Unni. "Accented speech recognition with accent-specific codebooks." EMNLP 2023. doi:10.18653/v1/2023.emnlp-main.444 | Learnable accent codebooks in a Conformer. | Low. Needs accent labels in training. |
| O'Neill, Carson-Berndsen. "Investigating the sensitivity of automatic speech recognition systems to phonetic variation in L2 Englishes." arXiv:2305.07389, 2023. https://arxiv.org/abs/2305.07389 | Phone confusion analysis of ASR output for L2 speakers, including an L1 Hindi speaker (T to D errors). | Medium as motivation. Analysis only. |
| Choi, Park, Oh. "Data-driven mispronunciation pattern discovery for robust speech recognition." ICASSP 2025 (accepted), arXiv:2502.00583. https://arxiv.org/abs/2502.00583 | Discovers non-native phone patterns with attention alignment, adds variants. 12.8% gain for Korean speakers. Authors contrast it with rule-based variants that need L1 knowledge. | High among recent work. Data-driven, needs accented data. |
| Van Gysel et al. "Phonetically-augmented discriminative rescoring for voice search error correction." Interspeech 2025. doi:10.21437/Interspeech.2025-1885 | Phonetic lexicon search for correction candidates, then discriminative rescoring of E2E output. | Medium as a decoding mechanism. Target is rare entities, not accents. |
| Onda, Fukayama, Saito, Minematsu. "Advanced modeling of interlanguage speech intelligibility benefit with L1-L2 multi-task learning ..." ICASSP 2026 (accepted), arXiv:2601.19767. https://arxiv.org/abs/2601.19767 | L1-L2 multi-task discrete tokens for accent-robust ASR. | Low-medium. L1-informed, training side. |

No paper found that marginalises CTC probability over spellings differing by L1-merged letters.

## 4. Unsupervised or test-time accent adaptation

| Work | What it does | Closeness |
|---|---|---|
| Stemmer et al. 2004 (see section 1) | Unsupervised online per-speaker pronunciation-space adaptation. | Medium. |
| Turan, Vincent, Jouvet. "Achieving multi-accent ASR via unsupervised acoustic model adaptation." Interspeech 2020. doi:10.21437/Interspeech.2020-2742 | Accent embeddings from untranscribed accented data. 15% relative WER gain. | Low-medium. No explicit confusions. |
| Lin, Li, Lee. "Listen, adapt, better WER: Source-free single-utterance test-time adaptation for automatic speech recognition" (SUTA). Interspeech 2022. doi:10.21437/Interspeech.2022-600 | Entropy minimisation and minimum class confusion on one utterance for a wav2vec 2.0 CTC model. | Medium. Test-time and unsupervised, but updates weights and gives no merger set. Good baseline. |
| Kim, Park, Shim, Yang. "SGEM: Test-time adaptation for automatic speech recognition via sequential-level generalized entropy minimization." Interspeech 2023. doi:10.21437/Interspeech.2023-1282 | Sequence-level entropy TTA, evaluated on six non-native English corpora. | Medium. Same differences as SUTA. Good baseline. |
| Poncelet, Van hamme. "Unsupervised accent adaptation through masked language model correction of discrete self-supervised speech units." ICASSP 2024. doi:10.1109/ICASSP48485.2024.10446344 | Masked LM trained on native units corrects accented units, no transcripts. | Medium. Unsupervised accent normalisation, no explicit merger detection. |

## 5. Indian-accent and non-native Hindi ASR

| Work | What it does | Closeness |
|---|---|---|
| Jain, Yadavalli, Mirishkar, Yarra, Vuppala. "IE-CPS Lexicon: An automatic speech recognition oriented Indian-English pronunciation dictionary." ICON 2021. https://aclanthology.org/2021.icon-main.24 | Maps American English phones to Indian common phone set by perceptual similarity. Up to 3.95% WER gain. | Medium. Knowledge-based Indian lexicon, HMM/hybrid, English. |
| Javed et al. "Svarah: Evaluating English ASR systems on Indian accents." Interspeech 2023. doi:10.21437/Interspeech.2023-2588 | 9.6 h Indian-accented English from 117 speakers, benchmark only. | Problem statement. |
| Bhogale et al. "Vistaar: Diverse benchmarks and training sets for Indian language ASR." Interspeech 2023. doi:10.21437/Interspeech.2023-2589 | 59 benchmarks, IndicWhisper. No accent modelling. | Baseline models and data. |
| Javed et al. "IndicVoices: Towards building an inclusive multilingual speech dataset for Indian languages." Findings of ACL 2024. doi:10.18653/v1/2024.findings-acl.639 | Large multi-district speech data, IndicASR. | Data and baseline. |
| Javed et al. "LAHAJA: A robust multi-accent benchmark for evaluating Hindi ASR systems." Interspeech 2024. doi:10.21437/Interspeech.2024-2376 | 12.5 h Hindi from 132 speakers in 83 districts. Worst WER for North-East and South Indian speakers. Fix is more diverse training data. | Closest Hindi work. Our main evaluation set. No merger modelling. |

## Notes

- Shillingford et al. (2018, "Large-scale visual speech recognition", arXiv:1807.05162) use phoneme CTC plus a WFST lexicon/LM to resolve homophene ambiguity. Our marginalisation is the grapheme-level analogue of this standard step, so reviewers may call the decoding step "a class-based lexicon". The novelty claim should rest on typology-predicted, L1-specific classes and on test-time merger detection.
- Choi et al. (2025) state that rule-based variants need known L1 information. Our optional test-time detection removes that need, which is the direct point of difference from them.
