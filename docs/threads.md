# Thread lanes

Three threads work on this project at the same time. Each thread has one lane. A thread reads and writes only its own lane.

| Lane | Branch | Local directory | Ada directory | New job-name prefix |
| --- | --- | --- | --- | --- |
| `pfd` | `lahaja-conformer` | `~/Desktop/iiit/4-1/SAL/project` | `~/sal-project` | `pfd-` |
| `alt` | `alt` | `~/Desktop/iiit/4-1/SAL/project-alt` | `~/sal-project-alt` | `alt-` |
| `tta` | `tta` | `~/Desktop/iiit/4-1/SAL/project-tta` | `~/sal-project-tta` | `tta-` |

`alt` and `tta` start from `main` (`33864e2`). They do not start from `lahaja-conformer`.

## Hard rules

1. Work only in your lane's local directory. Do not checkout the other branch there.
2. Sync code only to your lane's Ada directory. Do not rsync onto the other directory.
3. Do not edit, move, or delete the other lane's paths.
4. Do not run `scancel -u`. Cancel only a job id that your lane submitted.
5. Put new code under `src/salproj/<lane>/`.
6. Put new Ada outputs under `outputs/<lane>/`.
7. Put new result tables under `results/<lane>/`.
8. Name new batch scripts `slurm/<lane>_*.sbatch`.
9. Set `#SBATCH --job-name` to a name that starts with your prefix.
10. Edit `paper/` only on your own branch.

## Shared paths (read only)

`data/`, `prereg/`, `outputs/logprobs/`, `outputs/decodes/`, `results/analysis/`, `results/merger/`, `results/decodes/`, `results/wer_by_l1.csv`, `results/wer_overall.csv`.

## Lane pfd owns

- `src/salproj/pfd/`
- `slurm/pfd_bank.sbatch`, `slurm/pfd_train_eval.sbatch`, `slurm/pfd_base_eval.sbatch`, `slurm/leace_diag.sbatch`
- `results/pfd/`, `results/leace/`, `outputs/pfd/`
- Existing job names `sal-pfd`, `sal-pfd-bank`, `sal-base-ev`, `sal-leace`

## Lane alt owns

- `src/salproj/alt/`
- `slurm/alt_*.sbatch`
- `results/alt/`, `outputs/alt/`
- Job names that start with `alt-`

## Lane tta owns

- `src/salproj/tta/`
- `slurm/tta_*.sbatch`
- `results/tta/`, `outputs/tta/`
- Job names that start with `tta-`

Lane tta tests training-free, per-talker test-time adaptation of LAHAJA M3 (per-talker BatchNorm
statistics; talker prototypes and a talker kNN datastore for the CTC layer). It reads the shared M3
checkpoint, LAHAJA parquet and Wikipedia LM in `~/sal-project` and never writes there.

## Ada storage (all lanes)

- Home is about 99% full. Compute nodes do not mount `/share1`. Keep large intermediates on
  node-local `/ssd_scratch/$USER/<lane>` inside jobs and return only small text files.
