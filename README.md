# SPAN: content-aware token superposition for language-model pretraining

SPAN tests whether it matters where a pretraining run spends its transformer positions.
Token Superposition Training (TST) [1] averages the embeddings of fixed groups of four contiguous tokens early in pretraining, predicts the tokens of the next group, and then returns to ordinary next-token prediction.
SPAN keeps that recipe and the same group budget, but places the group boundaries by content: a causal n-gram entropy score gives predictable text larger groups and keeps uncertain text at finer resolution.
The deployed model is an ordinary decoder-only transformer in every arm.

**Result.** At 35.7M parameters and matched estimated compute, content-aware grouping does not help.
Span-entropy has a higher final dev NLL than fixed TST-4 in all three seeds, by 0.0125 nats per token on average, and a higher NLL than random grouping under the same budget in all three seeds, by 0.0059.
Every grouped arm, Span-entropy included, has a lower dev NLL than ordinary next-token training in every seed.
The study is closed at development-split evaluation; no test split was evaluated.

![Final dev NLL of each run by arm](results/figures/final_dev_nll.png)

**Figure 1. Final dev NLL by arm.**
Each dot is one run; the bar is the mean over seeds 0, 1 and 2.
Values are ordinary autoregressive NLL in nats per target token on the filtered dev stream, at the end of a matched compute budget; lower is better.
TST-4 is lowest, and Span-entropy sits between Random-exact and Span-shuffled.

## Method

Training has two phases, and only the first differs between arms.

1. **Grouped phase, the first 30% of the compute budget.**
   Each 1,024-token training block is split into K = 256 contiguous groups of 1 to 8 tokens, so the mean group size is 4.
   The input at each position is the mean of the group's token embeddings.
   The model predicts the token distribution of the next group with a bag cross-entropy loss, so each grouped block still supervises all 1,024 tokens.
2. **Recovery phase, the remaining 70%.**
   Training continues on single tokens with the standard next-token loss.
   The optimizer state and the learning-rate schedule carry over; no arm resets them.

Span-entropy chooses where the 255 internal boundaries go.
A smoothed order-3 n-gram model, fit on a scorer shard that the transformer never trains on, gives a causal entropy score at each position.
An exact-K causal partitioner with a feedback threshold then places the boundaries, so every block has exactly 256 groups.
The illustrative example below is from [SPAN.md](SPAN.md); both rows use four positions.

```text
Source tokens:     [The, result, of, 12, +, 7, is, 19]
Fixed groups:      [The result] [of 12] [+ 7] [is 19]
Adaptive groups:   [The result of] [12 +] [7] [is 19]
```

The five core arms separate the effect of grouping from the effect of content alignment.

| Arm | Grouped phase | What it controls for |
|---|---|---|
| NTP | None, single tokens throughout | Ordinary pretraining reference |
| TST-4 | Fixed groups of four | Fixed superposition, the main baseline |
| Random-exact | Group lengths drawn uniformly from all valid length vectors | Variable group sizes without content |
| Span-entropy | Entropy score, feedback threshold, exact K | The proposed method |
| Span-shuffled | Span-entropy partitioner on the scores of a different block | Same length process, no alignment with the text |

[SPAN.md](SPAN.md) is the full design: objective, scorer, partitioner, leakage safeguards, compute accounting and the planned evaluation.

## Setup

| Item | Value |
|---|---|
| Model | Decoder-only transformer, 35,660,288 parameters, 8 layers, width 512, RoPE, tied embeddings |
| Tokenizer | 16,384-token BPE trained on a training-only text sample |
| Data | FineWeb-Edu `sample/10BT` at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, document-local 1,024-token blocks |
| Budget | Matched estimated compute at 1B NTP source tokens; NTP reads 1.00B tokens and each grouped arm reads 2.00B; no token is repeated |
| Optimizer | AdamW, peak LR 2.4e-3 for every arm, cosine schedule on the shared compute counter |
| Runs | 5 arms × seeds 0, 1, 2; one non-MIG 80 GB GPU per run; 22.7 GPU-hours in total |
| Evaluation | Ordinary autoregressive NLL on the dev split at 25%, 50%, 75% and 100% of the budget |

The pilot runs chose the learning rate on dev NLL and passed a gate before the main runs.

## Results

| Arm | Filtered dev NLL | SD | Unfiltered dev NLL | Job GPU-hours |
|---|---|---|---|---|
| NTP | 3.2355 | 0.0022 | 3.2405 | 4.33 |
| TST-4 | **3.1972** | 0.0005 | **3.2019** | 4.31 |
| Random-exact | 3.2038 | 0.0005 | 3.2082 | 4.41 |
| Span-entropy | 3.2097 | 0.0028 | 3.2142 | 4.83 |
| Span-shuffled | 3.2116 | 0.0006 | 3.2159 | 4.83 |

Mean over 3 seeds in nats per target token; lower is better and bold marks the lowest.
SD is the sample SD over seeds.
The filtered stream holds full 1,024-token blocks, as in training; the unfiltered stream adds short documents and tails.
Job GPU-hours is the sum over the three runs of the Slurm elapsed time, one GPU per run; it does not include the shared CPU scorer job.

![Dev NLL over the compute budget](results/figures/dev_nll_curves.png)

**Figure 2. Dev NLL over training.**
Each line is the mean over three seeds of the filtered dev NLL at the in-run evaluations, against the fraction of the compute budget used.
The 25% evaluation is not shown: it falls inside the grouped phase, where the grouped arms score 6.4 to 6.8 nats against 3.62 for NTP.
TST-4 and Random-exact are below NTP by the 50% evaluation and the two Span arms by the 75% evaluation; from 75% on the order of the arms does not change.

![Paired differences between Span-entropy and each comparator](results/figures/paired_differences.png)

**Figure 3. Span-entropy minus each comparator, within seed.**
Dots are the three per-seed differences in final filtered dev NLL, the short vertical bar is their mean, and the horizontal line is the paired t 95% interval.
Values right of zero mean that Span-entropy is worse.

- **Fixed superposition helps at this scale.** TST-4 is 0.038 nats per token below NTP on average and lower in every seed.
  The grouped arms also read 2.003 times the source tokens of NTP at matched compute, so this gap mixes data exposure with grouping.
- **Content-aware allocation does not.** Span-entropy is worse than TST-4 and Random-exact in every seed, and its difference from Span-shuffled changes sign across seeds.
  This is the SPAN.md section 14 outcome "grouped methods beat NTP but Span does not beat fixed TST".
- **It also costs more time.** Span-entropy has a 6.4% longer mean step time and a 12.1% longer mean job time than TST-4.
- **Statistics.** With three seeds the smallest exact sign-flip p-value is 0.25, and all eight Holm-adjusted p-values in the comparison family are 1.
  No comparison is significant at 0.05, and a nonsignificant difference is not evidence of equivalence.

[results/README.md](results/README.md) has the per-seed values, all paired differences on both streams, exposure and timing, and the run integrity checks.

## Limits

- **Dev only.** The pilot learning-rate grid was extended twice after dev results were seen, and the analysis protocol was fixed after the main dev results; the dev values are not held-out values.
- **Seeds.** Three seeds share one training data order, so the seed spread covers initialization and the random controls, not data order.
- **One configuration.** The result covers one scorer (order-3 n-gram entropy), one controller gain (4), mean pooling of raw embeddings, 35.7M parameters and a 1B-token budget. It does not show that all adaptive grouping fails.
- **Training filter.** Training uses only full 1,024-token blocks, which come from 30% of the training documents. Every arm has the same filter, and the unfiltered dev stream gives the same order of arm means.
- **Context.** Each evaluation window starts again with BOS and no earlier context, also inside long documents.
- **Compute.** FLOPs are estimates from the shared counter, not hardware measurements; the times come from a shared cluster.
- **Not run.** The exploratory arms, the iso-data panel, the time-to-quality endpoint and the SPAN.md section 11.2 and 11.3 diagnostics.

The most direct open test is a control with Span-entropy's group-size histogram and random boundary positions.
If Span-entropy stays clearly behind TST-4 under that control, the content-aware arm has no remaining support at this scale.

## Reproduce

The environment is locked in `uv.lock` and needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

The tests run on CPU and need no data download.

### Tables and figures

```sh
uv run --locked python -m span.analysis.main_dev --check
uv run --locked --group plots python scripts/plot_results.py
```

The first command recomputes every generated file in `results/main_dev/` and the generated tables in `results/README.md` from the packaged per-run snapshot, and exits 1 if one differs; without `--check` it rewrites them.
The second command draws the three figures in `results/figures/` from the committed CSV files.
Both run offline.

### Training pipeline on Slurm

The study ran on Princeton's Della cluster, and the scripts in `slurm/` follow its layout: every file goes under one scratch folder, `/scratch/gpfs/JORDANAT/caleb/span`, which `slurm/env.sh` sets for the repository copy, environment, caches, data, runs and logs.
To run elsewhere, change the paths in `slurm/env.sh` and the `#SBATCH` lines.
Compute nodes have no internet, so downloads run on a login node.
`scripts/train.py` refuses to run outside Slurm unless `--allow-local` is given.

Each `sbatch` line submits a job.
The order of the completed study was:

1. `bash slurm/sync.sh [HOST]` on the development machine copies the tracked files of a clean commit to the cluster.
2. `bash slurm/setup_env.sh` on a login node builds the environment with `uv sync --locked`.
3. `bash slurm/check_cluster.sh` shows partitions, QOS limits and quota; it writes nothing.
4. `bash slurm/download.sh` on a login node downloads FineWeb-Edu `sample/10BT` at the pinned revision.
5. `sbatch slurm/prepare_data.sbatch` builds the splits, tokenizer, blocks and manifests.
6. `sbatch slurm/fit_scorer.sbatch` fits the n-gram scorer and writes the training score cache.
7. `sbatch slurm/partition_diagnostics.sbatch` checks the partition gate.
8. `sbatch slurm/smoke.sbatch` runs the GPU smoke test.
9. `sbatch slurm/throughput.sbatch --config CONFIG --microbatches N` measures step throughput.
10. `python scripts/run_matrix.py TABLE --dry-run` prints the plan of a run table, such as `configs/main/phase_core.yaml`; `--submit` submits `slurm/train.sbatch` for each run.
11. `python scripts/select_lr.py` and `python scripts/pilot_gate.py` apply the pilot learning-rate rule and the gate.

Steps 10 and 11 run in the repository copy on the cluster after `source slurm/env.sh`, with `$SPAN_VENV/bin/python` as the interpreter.
Before any test-split run, add two safeguards to `scripts/evaluate.py`: a check that each checkpoint is the complete final one recorded in its manifest, and output to a separate file instead of the run manifest.

## Layout

| Path | Content |
|---|---|
| `SPAN.md` | Design, version 2, with a status note on the completed scope |
| `configs/` | Arm configs; `pilot/` and `main/` hold the run tables |
| `span/data/` | Download, splits, tokenizer, document-local blocks, manifests |
| `span/grouping/` | n-gram scorer, exact-K causal partitioner, random controls, pooling |
| `span/model/` | Decoder-only transformer with RoPE |
| `span/training/` | Objectives, recovery schedule, compute budget, trainer, run manifest |
| `span/evaluation/` | Autoregressive NLL, partition diagnostics, timing |
| `span/analysis/` | Run table, pilot LR rule and gate, dev results summary |
| `scripts/` | Command-line entry points, including `plot_results.py` |
| `slurm/` | Cluster environment and job scripts |
| `tests/` | Unit and end-to-end tests, including the SPAN.md section 13 checks |
| `results/` | Dev results tables and figures; other run outputs stay untracked |

## References

1. Peng, B., Gigant, T., & Quesnelle, J. (2026). *Efficient Pre-Training with Token Superposition.* [arXiv:2605.06546](https://arxiv.org/abs/2605.06546).
2. Shao, C., Meng, F., & Zhou, J. (2025). *Beyond Next Token Prediction: Patch-Level Training for Large Language Models.* ICLR. [arXiv:2407.12665](https://arxiv.org/abs/2407.12665).
3. Nawrot, P., et al. (2023). *Efficient Transformers with Dynamic Token Pooling.* ACL. [arXiv:2211.09761](https://arxiv.org/abs/2211.09761).
4. Pagnoni, A., et al. (2025). *Byte Latent Transformer: Patches Scale Better Than Tokens.* ACL. [arXiv:2412.09871](https://arxiv.org/abs/2412.09871).
5. Hugging Face. *FineWeb-Edu.* [Dataset card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).
