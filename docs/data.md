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

Since commit ebfc2fc, `normalize_min(s)` = `salproj.normalize.normalize_minimal(s, digits="ascii").text` (W3 owns it; it is the single minimal normaliser of the project). Applied to reference and hypothesis: Unicode NFC; delete `[...]` tags; delete zero-width characters; Devanagari digits → ASCII; delete commas between digits; Unicode punctuation and symbol characters (P*, S*, includes `।` `॥` `-`) → space, but keep a decimal point between digits; lowercase Latin; collapse spaces.
Not done: nukta folding, chandrabindu/anusvara folding, spelling variants, number verbalisation, transliteration of Latin-script output (W3 orthographic level).

The earlier W1 version (commits 31f6876–16f3c93) gave the same output on all 6152 `text` and all 6152 `verbatim` references. It differed on hypotheses only in digit handling (decimal points, digit commas, Devanagari digits) and in zero-width characters (replaced by a space, not deleted). All committed WER tables use the new version.

Metrics (`python -m salproj.decode score`): `jiwer`. WER = Σ(S+D+I)/ΣN over utterances (corpus level). CER over Unicode code points after normalisation, spaces included. Primary reference: `text` (the field the LAHAJA README calls the cleaned transcript). Secondary: `verbatim` with tags removed.

## Decoding settings (`salproj.decode`, `MODELS`)

All: greedy, fp32, no external LM, no prompt, one utterance per segment (all ≤ 27.8 s, so no long-form chunking), seed 0. Batches sorted by duration.

| Output | Model, revision | Settings |
|---|---|---|
| `whisper-large-v3` | `openai/whisper-large-v3` @ `06f233fe` | batch 2 (batch 8 ran out of memory on 11 GB); `language=hi, task=transcribe, num_beams=1, do_sample=False, return_timestamps=False, max_new_tokens=440`, no temperature fallback. Weights: `model.safetensors` (fp16 on Hub) loaded as fp32. |
| `mms-1b-all` | `facebook/mms-1b-all` @ `3d33597e` | batch 4; adapter + tokenizer `target_lang=hin`; CTC argmax over valid frames, collapse repeats, drop blank. |
| `indicconformer-600m-ctc`, `-rnnt` | `ai4bharat/indic-conformer-600m-multilingual` @ `2a77d305` | model's remote code, `model(wav, "hi", "ctc")` and `model(wav, "hi", "rnnt")`, batch 1; ONNX Runtime CUDA provider. |

All decoding runs on Ada via Slurm on RTX 2080 Ti nodes only (`--constraint=2080ti`; `gnode004`, `gnode069`, `gnode077` excluded: CUDA faults; `gnode079`: I/O error staging to `/ssd_scratch`; `gnode068` has the `2080ti` feature but has RTX 4070 cards, so shards that ran there were rerun with it excluded); `--device` accepts only `cuda` (`docs/conventions.md`: heavy compute on Ada only). Each `.meta.json` records GPU and host.

Output: `results/decodes/<output>.jsonl.gz`, one JSON object per line: `utt_id, speaker_id, duration, scenario, ref_verbatim, ref_normalized, ref_text, hyp`. Sidecar `<file>.meta.json`: decode and merge git SHA, model id and revision, parameters, GPU, library versions, dates. The files are gzipped because plain JSONL is about 4.8 MB, over the 1 MB limit in `docs/conventions.md`. Per-utterance error counts: `results/decodes/<output>.scores.csv`.

## Ada workflow

Paths on Ada: code `~/sal-project`, env `~/miniconda3/envs/sal`, data and HF model cache `~/sal-project/data/{lahaja,hf_hub}` (git-ignored, about 12 GB), shard outputs `~/sal-project/outputs/decodes`, logs `~/sal-project/logs`. Jobs copy data and models to `/ssd_scratch/$USER/sal` and run offline (`HF_HUB_OFFLINE=1`).

1. Env (once): `bash scripts/ada/make_env.sh` (conda-forge only; pip part in `envs/ada-pip.txt`; full export in `envs/ada.yml`).
2. Local: `bash scripts/ada/sync.sh` (needs committed code; writes `.git_sha` on Ada).
3. Ada login node: `hf auth login` (once, interactive), then `bash scripts/ada/fetch.sh`.
   `fetch.sh` also writes `refs/main` = pinned revision in each model's cache folder. Jobs run offline, and two loaders ignore `revision` (MMS `load_adapter`; IndicConformer remote code calls `snapshot_download` without it), so this makes every lookup resolve to the pinned snapshot.
4. Ada: `bash scripts/ada/submit_decode.sh <model> 8 <batch> [limit] [sbatch args]`. It copies `src/` to `outputs/code/<sha>/` and passes that path and the SHA to every array task, so a later rsync cannot change the code of a running array. Smoke test: limit 16. Full runs used: `whisper-large-v3 8 2 0 --account=research`, `mms-1b-all 8 4 0 --account=research`, `indicconformer-600m 8 1 0 --account=irel`.
5. Ada: `python -m salproj.decode merge --output <output> --parquet-dir data/lahaja/data` for each of the 4 outputs (the parquet files are only on Ada).
6. Local: rsync `results/decodes/` back; `uv run python -m salproj.decode score --by-l1 results/wer_by_l1.csv`; `uv run python -m salproj.decode lock`.

## Pre-registration gate

`score --by-l1` exits with an error unless git tag `prereg-v1` exists. The tag exists (the pre-registration is frozen), so WER/CER by L1 is computed. Nothing finer (phone, contrast, character confusion) is computed by W1.

## Results (`results/wer_overall.csv`, reference `text`, all 6152 utterances)

| Output | WER % | CER % | Read WER % | Extempore WER % | Published WER % |
|---|---|---|---|---|---|
| `indicconformer-600m-ctc` (primary) | 12.45 | 3.85 | 10.08 | 13.11 | IndicConformer family 14–19 |
| `indicconformer-600m-rnnt` | 11.74 | 3.74 | 10.08 | 12.20 | same |
| `mms-1b-all` | 34.41 | 13.97 | 44.47 | 31.61 | 34.4 |
| `whisper-large-v3` | 32.38 | 17.03 | 45.67 | 28.68 | 32.4 |

- Whisper and MMS match the published LAHAJA numbers within 0.02 points.
- IndicConformer-600M is 1.5–6.5 points better than the published IndicConformer-family range. The paper's models (M1–M4) are not this checkpoint. This multilingual 600M checkpoint uses the IndicVoices tokenizer, and LAHAJA's read sentences and extempore questions come from IndicVoices (prereg §2). Training-data overlap with LAHAJA content is possible and is not documented.
- Read speech has higher WER than Extempore for MMS and Whisper (digits, English acronyms and named entities in read prompts; minimal normalisation does not convert numbers to words). IndicConformer writes numbers as words, as the references do.
- Against `verbatim` (tags removed) WER changes by −0.95 (Whisper) to +0.59 (IndicConformer RNNT) points.
- Empty hypotheses: MMS 19, IndicConformer RNNT 1, others 0.
- `results/wer_by_l1.csv`: WER and CER per L1 × output × reference (no S/D/I split). Computed after tag `prereg-v1`.
- Hardware check: a first MMS/Whisper run had 6 MMS and 2 Whisper shards on RTX 4070 (`gnode068`). Rerunning them on RTX 2080 Ti changed 27 of 6152 MMS and 3 of 6152 Whisper hypotheses. Committed decodes are 2080 Ti only (`shard_gpu_host` in each `.meta.json`).

## Published reference numbers (LAHAJA paper, overall WER)

Whisper large-v3 32.4%; MMS 34.4%; IndicConformer-family models about 14–19%.

## Status (2026-10-21)

- Decoding is complete: 4 outputs × 6152 utterances in `results/decodes/`, all from decode revision a22856e on Ada, merged at 25043d5. `prereg/decode_lock.csv` holds their sha256 values.
- Ada notes: accounts `research` (QoS limits: CPUs per user, submitted jobs per user) and `irel` (shared with W4 arrays) were both used; job ids 30738, 30742/30851 (MMS), 30743/30759 (IndicConformer), 30850 (Whisper rerun).
- The local Mac test run of MMS (Apple MPS) was stopped and its output deleted. It is not used.
