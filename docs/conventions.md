# Team conventions

Every teammate reads this file before any work.
This checkout is lane `pfd` (branch `lahaja-conformer`). The other thread is lane `alt`. Read [docs/threads.md](threads.md) before you edit, sync, or submit a job.

## Scope

- Work only inside `~/Desktop/iiit/4-1/SAL/project` (local) and `~/sal-project` on Ada.
- Do not edit `~/.ssh/config`, shell profiles or any file outside these two directories.
- Never write a venue name, a deadline or "submission target" into any file, commit message or paper draft.

## Git

- One semantic commit per coherent change. Allowed types only: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Optional scope: `feat(g2p): ...`.
- Stage only your own paths: `git add <paths>` then `git commit -m ...`. Never `git add -A`, never commit files another teammate owns.
- If `.git/index.lock` exists, wait a few seconds and retry. Never delete it while another process may hold it.
- End every commit message with:

  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  ```

- Never rewrite history (`rebase`, `reset --hard`, `push --force`, `commit --amend` on a shared commit).
- Data, audio, model weights and large outputs stay out of git (`data/`, `outputs/` are ignored). Commit only code, configs, docs and small result tables (< 1 MB each).

## Pre-registration rule (hard)

The contrastive predictions in `prereg/` are frozen by the git tag `prereg-v2`.
Before that tag exists, nobody computes or looks at error statistics broken down by phone, contrast or L1.
Decoding and per-utterance WER are allowed; phone-level confusion analysis is not.

## Ada (GPU cluster)

- Heavy compute (model downloads, decoding, training, large data processing) runs on Ada only, never on the local Mac.
- Host: `abhyudit.singh@ada-gw1.iiit.ac.in` (pass it to `ssh` directly; `ada.iiit.ac.in` is retired).
- Use `ssh -o BatchMode=yes`. Slurm accounts: `irel` (normal QoS), `research` (medium QoS). Partition `u22`.
- Project root on Ada: `~/sal-project` (home quota is 50 GB; keep caches small). Use node-local `/ssd_scratch/$USER` inside jobs for audio and model caches when it exists; copy results back.
- Python: `~/miniconda3` exists. Create one env `sal` and record its spec in `envs/ada.yml`.
- `hf` CLI is logged in locally. On Ada, check `hf auth whoami`; if not logged in, stop and report. Never copy, print or log a token.
- Sync code with `rsync -az --exclude data --exclude outputs --exclude .git` from local to Ada. Results come back to `results/`.

## Code

- Python package `src/salproj`, managed by `uv` (`pyproject.toml`). Tests in `tests/`, run with `uv run pytest`.
- Every script writes outputs with a provenance header (git SHA, date, model id, config).
- Seeds fixed and recorded. No silent fallbacks: fail loudly.

## Reporting to the lead

Finish with: what you did, commits (short SHA + subject), files produced, open problems. Facts only.
