# Amendment 01: zero-labelling design

- Date: 2026-10-20.
- Applies to: `prereg/preregistration.md` frozen by the tag `prereg-v1` (commit `f89ce12`). The tag is not moved and history is not changed. The current text of `prereg/preregistration.md` includes this amendment; `git show prereg-v1:prereg/preregistration.md` gives the original.
- Data state when this amendment was made: no ASR decode of LAHAJA had been run or analysed. No WER, no error statistic and no phone-, contrast- or L1-level breakdown existed. `prereg/decode_lock.csv` and the tag `prereg-v1-decodes` did not exist.
- Reason: the project has no human annotation resources. Nobody will label, annotate or listen to any item. The project uses only existing public data (LAHAJA, PHOIBLE 2.0, the Hindi Wikipedia dump for word frequencies) and automatic processing.

## Changes

| # | Section | Before (`prereg-v1`) | After |
|---|---|---|---|
| A1 | §2, §8 H3 sites | Sample of at most 25 sites per speaker (at most 5 के; 2,917 main sites) and a 100-site pilot with a form-drop rule | Every closed-list site of the `verbatim` reference, all speakers (Hindi-L1 speakers as a baseline); no sample, no pilot |
| A2 | §8 H3 labels | Two blind annotators label each site standard / non-standard / cannot judge; Cohen's κ; disagreements resolved by discussion | Removed. No human judgement of any site |
| A3 | §2, §8 H3 tests | H3a and H3b one-sided LRTs; "H3 supported" iff both are supported | Removed. H3 is exploratory: per site and source (the `text` reference and each of the four ASR systems), the aligned word is classified as same form / gender counterpart / other / deleted, and shares are reported per source and L1 group (§8) |
| A4 | §12, plan W5 | Listening check: 300 stratified error tokens, two independent human labels (listening and Praat), Cohen's κ, phone recogniser as a third label (plan and proposal, not in the confirmatory text) | Automatic phone check on the same stratified token sample: pretrained phone recogniser (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`; Allosaurus as sensitivity), forced alignment, and automatic acoustic measures (release interval and H1–H2 for BREATHY, F3 lowering and VOT for CORONAL_NE, vowel duration and F1/F2 for VLEN). Validation and robustness only, not confirmatory (`docs/acoustic_check.md`) |

## Effect

- H1, H2, the K = 3 confirmatory contrasts, the Holm family, the gate, the exclusions and all model specifications do not change.
- H3 was never in the Holm family of H1. It now makes no confirmatory claim.
- Limitation of the new H3 analysis: whether a site form is standard Hindi is not judged. The `verbatim` form is taken as what the speaker said, but LAHAJA's transcribers may have normalised non-standard agreement in `verbatim`, and more so in `text`. A gender counterpart in an ASR output is a change of form, not proven repair. The rate at which `text` gives the counterpart of the `verbatim` form is reported as a measure of transcriber normalisation, not of speaker production.
- Limitation of the automatic phone check: the recogniser and the acoustic measures have no ground truth for accented Hindi; only group shares are reported.

## Code

- `refactor(analysis)` commit `f2a19e7`: automatic H3 site tables (`salproj.analysis.h3`, `python -m salproj.analysis h3-tables`); annotation export, label import, κ and the site sampler removed.
- `refactor(analysis)` commit `cb5c2b4`: listening-study item files, label sheets and κ removed; sample, word timings and segments kept for the automatic check (`salproj.analysis.phonecheck`).
