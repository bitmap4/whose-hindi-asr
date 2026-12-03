# Whose Hindi Does ASR Hear?

Testing and mitigating first-language (L1) transfer errors in Hindi speech recognition, on the LAHAJA
benchmark of non-native Hindi speakers. Abhyudit Singh and Archit Choudhary, IIIT Hyderabad.

- Report: [paper/main.pdf](paper/main.pdf); proposal: [proposal/main.pdf](proposal/main.pdf)
- Pre-registered predictions: [prereg/](prereg/) (tags `prereg-v1`, `prereg-v2`)
- Protocols: [docs/tta_o5.md](docs/tta_o5.md) (combined decoder), [docs/tta_ft.md](docs/tta_ft.md) (fine-tuning)

## Environment

```bash
conda create -n hindi-asr python=3.10 -y && conda activate hindi-asr
pip install -r requirements.txt
pip install -e .                      # the salproj package (src/salproj)
huggingface-cli login                 # LAHAJA and IndicVoices are gated: request access on their pages first
```

The mixed-effects analyses need R with lme4 (`conda env create -f scripts/analysis/ada_salan.yml`).
The scripts in `slurm/` are the SLURM jobs we ran on a cluster with 11 GB GPUs; each runs the same
Python modules shown below.

## Data and models

- Test set: LAHAJA (Javed et al., Interspeech 2024), `ai4bharat/lahaja` on Hugging Face.
  `scripts/ada/fetch.sh` downloads it to `data/lahaja/`. A copy of every test set we used, with the
  speaker split, is on Google Drive: GOOGLE_DRIVE_LINK
- Fine-tuned checkpoints: https://huggingface.co/BitMap4/whose-hindi-asr-m3-finetuned
- Native Hindi checks: IndicVoices Hindi valid split (`ai4bharat/IndicVoices`) and FLEURS Hindi test
  (`scripts/ada/fetch_fleurs.sh`).
- The four LAHAJA paper models M1 to M4: `scripts/ada/fetch_lahaja_models.sh` (checksums in
  `src/salproj/tta/models.py`).
- Word language model: 4-gram KenLM on Hindi Wikipedia, built with `scripts/lm/build_lm.sh`.

## Inference

```bash
# M3 baseline (greedy CTC and RNN-T) for every LAHAJA utterance
python -m salproj.decode run --model lahaja-m3 --parquet-dir data/lahaja/data
# Combined decoder: candidates and scores per shard, Sarvam-1 scores, then the reranker
python -m salproj.tta.o5 encode --tag o5v1 --parquet-dir data/lahaja/data
python -m salproj.tta.o5 beam   --tag o5v1 --gazetteer results/tta/gazetteer_beam.tsv.gz
python -m salproj.tta.o5 score  --tag o5v1 --parquet-dir data/lahaja/data
python -m salproj.tta.llm --tag o5v1 --dataset lahaja --shard 0
python -m salproj.tta.rerank --tag o5v1 --mode test --fleurs
```
`slurm/tta_o5.sbatch` and `slurm/tta_llm.sbatch` run the first four steps per shard.

## Training

Fine-tuning M3 with L1 speech (exposure) or with extra Hindi (control); each run downloads its
IndicVoices data, trains one epoch and decodes LAHAJA, IndicVoices Hindi and FLEURS Hindi:
```bash
python -m salproj.tta.finetune prep   --run exposure
python -m salproj.tta.finetune train  --run exposure
python -m salproj.tta.finetune decode --run exposure --dataset lahaja --parquet-dir data/lahaja/data
```
(`slurm/tta_ft.sbatch exposure|control`.)

## Evaluation

```bash
python -m salproj.tta.rerank --tag o5v1 --mode test        # WER by group with speaker bootstrap CIs
python -m salproj.tta.rerank --tag o5v1 --mode test --native-only indicvoices
python -m salproj.tta.ft_eval                              # fine-tuned models against M3
python -m salproj.tta.o3                                   # errors by linguistic level
python -m salproj.tta.l1specific                           # L1-specific phone confusions
```
Every number in the report is mapped to its result file in [paper/facts.md](paper/facts.md).

## Licence

Code: MIT ([LICENSE](LICENSE)). The datasets keep their own licences; the error tags released here
contain LAHAJA reference words.
