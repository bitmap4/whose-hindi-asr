# LAHAJA data and decoding (W1)

## Source

- HF dataset `ai4bharat/Lahaja`, revision `d4ffd2ecbdd933e37c917ddcf620eef159ceb3a7` (gated). Paper: Javed et al., Interspeech 2024, arXiv 2408.11440.
- Licence is inconsistent: card metadata says MIT, card text says CC BY 4.0.
- The GitHub README (AI4Bharat/Lahaja) describes an older release (`audio/` + `meta-data-lahaja.csv`). Its tarball link (`indic-asr-public.objectstore.e2enetworks.net/lahaja_artifacts/lahaja.tgz`) returns HTTP 403 (checked 2026-10-17). We use only the HF release.

## Files

`data/test-0000{0..3}-of-00004.parquet`, 1.42 GB, one split (`test`). There is no separate metadata CSV in the HF release; all metadata is in the parquet rows.

| Column | Content |
|---|---|
| `audio_filepath` | struct {bytes: WAV, path: file name}. All 6152 are 16 kHz, mono, 16-bit PCM WAV. No duplicate audio (MD5). |
| `verbatim` | Verbatim transcript. Has 25 kinds of `[tag]` for fillers and noise (`[uhh]` 1464, `[inhaling]` 379, `[noise]` 64, `[unintelligible]` 15, ...). Colloquial spellings (`वो`). |
| `normalized` | Standardised spelling (`वो`→`वह`, `चलाए`→`चलाएँ`), fillers kept as `[uhh]`, English gloss after each English word or letter (`फ़िल्म [Film]`, `ए [A]`). |
| `text` | `normalized` without `[...]` and with hyphens replaced by spaces (`अलग-अलग`→`अलग अलग`). Devanagari and spaces only. |
| `duration` | seconds (0.31–27.8, median 6.3). |
| `scenario` | `Read` or `Extempore`. |
| `fname` | recording id. Not unique per row: one recording is cut into chunks. |
| `native_language`, `native_state`, `native_district`, `gender`, `age_group` | speaker metadata, repeated on every row. |
| `sp_id` | speaker id (13 digits). |
| `lang` | always `hi`. |

Utterance key: `utt_id` = audio file name without `.wav`, pattern `<fname>_f<rec_idx>_chunk_<i>_subchunk_<j>`. It is unique (6152). `rec_idx` is a per-recording index (one per `fname`), not a shared prompt id.

## Counts

- 6152 utterances, 132 speakers, 12.32 h (paper says 12.5 h). 2243 recordings.
- Read: 1586 utts, 3.03 h, 1489 recordings. Extempore: 4566 utts, 9.29 h, 754 recordings.
- 19 L1 values, including `Hindi` (10 speakers, 575 utts: native control group).
- Speakers per L1: 3 (Urdu) to 12 (Telugu). Minutes per L1: 14.8 (Urdu) to 61.1 (Hindi). Per speaker: 0.55–20.0 min, 5–153 utts.
- Gender 67 F / 65 M. Age 18-30: 49, 30-45: 46, 45-60: 28, 60+: 9.

## Speaker metadata

- Available: `native_language`, `native_state`, `native_district`, `gender`, `age_group`.
- Not available in the HF release: education (`qual`), job (`job_category`, `occupation_domain`, `occupation`, `job_type`). The GitHub README lists them; the release that had them is not downloadable.
- `results/speakers.csv`: one row per speaker. Columns: `speaker_id, l1_iso, l1_name, family, subgroup, state, district, district_raw, gender, age_group, minutes, n_utts, n_read, n_extempore`. Built by `python -m salproj.data speakers --parquet-dir data/lahaja/data --out results/speakers.csv`.
- ISO 639-3 codes are individual-language codes: Nepali `npi` (macro `nep`), Odia `ory` (macro `ori`), Konkani `gom` (Goan Konkani, macro `kok`; all 7 Konkani speakers are from Goa). `family`/`subgroup` use the standard top-level classification (Indo-European/Indo-Aryan, Dravidian, Sino-Tibetan/Tibeto-Burman for Bodo); W2 may refine them.

## Data issues

- No missing values and no empty strings in any column. One `verbatim` is a single letter (`ए`, 0.35 s).
- Every speaker has exactly one value for each speaker field (no inconsistent L1 labels within a speaker).
- District label `North` (speaker 8808200378513, Goa) = `North Goa`; fixed in `district`, raw kept in `district_raw`. 83 raw districts → 82 after the fix. Some district spellings are non-standard (`Annamaya`, `Sundergarh`); not changed.
- L1 does not match the state language for some speakers: Malayalam in Tamil Nadu (9434300345750), Telugu in Odisha (9868700334336), Marathi in Goa (9591700380987), Nepali in Meghalaya (9573700394695), Sindhi in Gujarat/Rajasthan, Urdu in Karnataka/Tamil Nadu/Telangana. L1-Hindi speakers come from MP, CG, Gujarat, J&K, Karnataka, Maharashtra, Punjab. Treat `native_language` as self-reported L1.
- Speaker ids 9110800349304 and 9110800349804 differ by one digit (both Dogri, Jammu) but have different gender: two speakers, not a duplicate.
- 3 speakers have no Read utterances (7891100370162, 6052300306044, 9485500319706). Speaker 6052300306044 has 5 utts (0.55 min).
- 1415 `verbatim` and 1521 `normalized`/`text` rows contain precomposed nukta letters (U+0958–U+095F). NFC decomposes them (`क़` → `क` + `़`). We apply NFC to reference and hypothesis.
- `text` and `verbatim` differ in spelling conventions. Scoring a perfect `text` hypothesis against `verbatim` gives 5.6% WER (minimal normalisation). Reported WER depends on the reference field.

## Content category

- Per-utterance field: `scenario` (Read / Extempore) only.
- The paper's finer analysis (named entities, specialised terms, topic domains) is not in the release. `rec_idx` ranges separate scenarios (Extempore 1–755, Read 756–2246) but carry no category.
- Possible proxies: (a) presence of English glosses in `normalized` (3542 utts; 55% of Extempore, 64% of Read) marks English/loanword content; (b) read prompts are mostly unique (41 of 1387 texts read by >1 speaker), so prompt-source matching needs the original prompt lists, which are not public.

## WER normalisation (`salproj.data.normalize_min`)

Applied to reference and hypothesis: Unicode NFC; delete `[...]`; zero-width characters (U+200B/C/D, U+2060, U+FEFF) → space; Unicode punctuation and symbol characters (categories P*, S*, includes `।` `॥` `-`) → space; lowercase (Latin only is affected); collapse spaces.
Not done (W3 owns these): nukta folding, chandrabindu/anusvara folding, spelling variants, number verbalisation, transliteration of Latin-script output.

Metrics (`python -m salproj.decode score`): `jiwer`. WER = Σ(S+D+I)/ΣN over utterances (corpus level). CER over Unicode code points after normalisation, spaces included. Primary reference: `text` (the field the LAHAJA README calls the cleaned transcript). Secondary: `verbatim` with tags removed.
