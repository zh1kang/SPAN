# SPAN

SPAN tests content-aware token superposition for language-model pretraining.
During an early grouped phase, contiguous tokens are mean-pooled into groups whose boundaries come from a causal n-gram entropy score under an exact group budget.
Training then returns to ordinary next-token prediction, so the deployed model is unchanged.
[SPAN.md](SPAN.md) is the design of record.

## Status and result

The study is closed at development-split evaluation.
No test split was evaluated.

The result is negative for the adaptive method.
In the 15 core main runs, five arms at three seeds with 35,660,288 parameters at matched estimated compute, Span-entropy has a higher final dev NLL than fixed-size TST-4 in all three seeds.
Fixed superposition beats ordinary next-token training in every seed.
[results/README.md](results/README.md) has the per-seed values, paired differences, compute and times, limits, and the items that were not completed.

## Setup

The environment is locked in `uv.lock` and needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
```

## Tests and lint

```sh
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The tests run on CPU and need no data download.

## Results

```sh
uv run --locked python -m span.analysis.main_dev --check
```

This command recomputes every generated file in `results/main_dev/` and the generated tables in `results/README.md` from the packaged per-run snapshot, and exits 1 if one differs.
Without `--check` it rewrites them.
It runs offline, needs no Della access and submits no job.

## Layout

| Path | Content |
|---|---|
| `SPAN.md` | Design, version 2, with a status note on the completed scope |
| `configs/` | Arm configs; `pilot/` and `main/` hold the run tables of each phase |
| `span/data/` | Download, splits, tokenizer, document-local blocks, manifests |
| `span/grouping/` | n-gram scorer, exact-K causal partitioner, random controls, pooling |
| `span/model/` | Decoder-only transformer with RoPE |
| `span/training/` | Objectives, recovery schedule, compute budget, trainer, run manifest |
| `span/evaluation/` | Ordinary autoregressive NLL, partition diagnostics, timing |
| `span/analysis/` | Run table, pilot LR rule and gate, dev results summary |
| `scripts/` | Command-line entry points |
| `slurm/` | Della environment and job scripts |
| `tests/` | Unit and end-to-end tests, including the SPAN.md section 13 checks |
| `results/` | Tracked dev results package; other run outputs stay untracked |

## Della

All Della work stays under `/scratch/gpfs/JORDANAT/caleb/span`: the repository copy, the environment, caches, data, score caches, runs and logs.
Nothing is written at the top level of `/scratch/gpfs/JORDANAT/caleb` or in the home directory.
`slurm/env.sh` sets every cache and temp variable below that folder.
Compute nodes have no internet, so downloads run on a login or visualization node.
Training, evaluation and CPU data preparation run only as Slurm jobs; `scripts/train.py` refuses to run outside Slurm unless `--allow-local` is given for a development machine.

Each `sbatch` line below submits a job; run it only for a deliberate new run.
The order of the completed study was:

1. `bash slurm/sync.sh [HOST]` on the development machine copies the git-tracked files of a clean commit to `/scratch/gpfs/JORDANAT/caleb/span/span`.
2. `bash slurm/setup_env.sh` on a login node builds the environment with `uv sync --locked`.
3. `bash slurm/check_cluster.sh` shows partitions, QOS limits and quota; it writes nothing.
4. `bash slurm/download.sh` on a login or visualization node downloads FineWeb-Edu `sample/10BT` at the pinned revision.
5. `sbatch slurm/prepare_data.sbatch [--config data_config.json]` builds splits, tokenizer, blocks and manifests.
6. `sbatch slurm/fit_scorer.sbatch [--shard-blocks M]` fits the scorer and writes the train score cache.
7. `sbatch slurm/partition_diagnostics.sbatch [--split train|calibration] [--rule ...] [--gain G ...]` checks the partition gate.
8. `sbatch slurm/smoke.sbatch` runs the GPU smoke test.
9. `sbatch slurm/throughput.sbatch --config CONFIG ... --microbatches N ...` measures step throughput.
10. `python scripts/run_matrix.py TABLE --dry-run` prints the plan of a run table, for example `configs/main/phase_core.yaml`; `--submit` instead of `--dry-run` submits `slurm/train.sbatch` for each run.
11. `python scripts/select_lr.py --runs DIR ...` and `python scripts/pilot_gate.py --runs-root DIR --data-root DIR` apply the pilot LR rule and gate to dev NLL.

`slurm/eval.sbatch OUT_NAME SPLIT` runs `scripts/evaluate.py`, which writes into the run manifest and has no finality preflight at commit `cdae724`.
`span-eval-protocol-v1.md` requires those two fixes before any final evaluation, and they are not implemented.
