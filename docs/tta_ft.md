# L1 exposure by fine-tuning M3: protocol

Status: written 2026-12-04, before any training run. Changes after the first result go to the list at
the end, with date and reason.

## Question (proposal, "From analysis to mitigation")

Does adding speech in the speakers' L1s to Hindi fine-tuning lower WER for those speakers more than
adding the same amount of extra Hindi? The proposal: "add 20 h of IndicVoices speech in the speaker's L1
to Hindi fine-tuning, against 20 h of extra Hindi as a control", for the L1 subsets as, bn, or, ne, brx,
ta, and release the fine-tuned model (O6).

## Runs (`salproj.tta.finetune`, `slurm/tta_ft.sbatch`)

Both start from LAHAJA M3 and use the same settings and the same number of hours (140 h).
- exposure: 20 h IndicVoices Hindi (train) + 20 h IndicVoices train speech in each of Assamese, Bengali,
  Odia, Nepali, Bodo and Tamil. Transcripts in other scripts are converted to Devanagari by the Unicode
  block offset of the Brahmic scripts (Assamese ra and wa, Bengali khanda ta, Odia wa and the Tamil
  laterals mapped by hand), because M3's tokenizer covers Devanagari only.
- control: the same 20 h of Hindi + 120 h of other IndicVoices Hindi train speech.
Selection (seed 2026): utterances of 1 to 20 s. Each pool is filled shard by shard in file order until it
holds 15% more than the hours needed: the Hindi base from train shards 0-9, the extra Hindi from shards 10
on, each L1 from its first shards. Dropped: empty text, any token unknown to M3's tokenizer, and any text that equals a LAHAJA
reference or shares a 6-word sequence with one. No LAHAJA audio or text is used for training or for any
choice, so every LAHAJA speaker is held out.

Settings, fixed here: one epoch; AdamW, peak learning rate 2e-5, 500 warm-up steps then linear decay to 0,
weight decay 1e-3, gradient clipping 1.0; batches of up to 24 utterances, 90 s of padded audio and 600,000 cells in the RNN-T joint tensor (a batch that runs out of GPU memory is skipped and counted), sorted
by length and shuffled; encoder in fp16 autocast; BatchNorm statistics of M3 kept; loss 0.7 RNN-T + 0.3
CTC (M3's own weighting) with M3's SpecAugment. All parameters are trained.

Deviations from the proposal: the base model is M3 (the study's system) instead of Whisper-medium or
MMS-1B with LoRA; the six L1s are pooled into one exposure model instead of one model per L1.

## Evaluation (`salproj.tta.ft_eval`)

RNN-T greedy decoding, as the baseline. Groups: the 34 speakers of the six exposed L1s, the other 88
non-native speakers, the 10 native speakers, Assamese, all; on all 132 speakers and on half B.
- L1 exposure test: WER of exposure minus control on the exposed-L1 speakers (speaker bootstrap 95% CI,
  2000 draws, seed 0; sign-flip test), and the difference of this difference to the other non-native
  speakers. Exposure helps those speakers only if the first CI lies below 0.
- Against M3: both runs, every group, and the native Hindi sets (IndicVoices Hindi valid, FLEURS Hindi
  test). The O5 rule applied to the exposure model: Assamese WER at least 15% lower than M3's, with no
  rise in all-speaker or native WER.

## Deviations

1. 2026-12-04, before any evaluation. The first exposure run skipped 6,225 of its 6,268 batches: the
   converted L1 transcripts split into more tokens, the RNN-T joint tensor ran out of GPU memory, and the
   failed step's tensors were not freed, so every later batch failed as well. Both runs were stopped (the
   control run was half way) and rerun with a cap of 600,000 cells on the joint tensor per batch and the
   tensors freed after a failure. Both runs use the same rule. No result of the first runs was looked at.
