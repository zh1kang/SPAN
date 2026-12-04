# SPAN core runs: development results

The study ended at development-split evaluation.
No test split was evaluated, so every number here is a dev value.
The values are the final dev evaluations of the 15 core main runs: five arms at seeds 0, 1 and 2.
The design is [SPAN.md](../SPAN.md), version 2.

<!-- BEGIN GENERATED: python -m span.analysis.main_dev -->

## Result

Span-entropy against TST-4 on filtered dev NLL: lower in 0 of 3 seeds, higher in 3 of 3, mean d +0.0125 nats per token, SD 0.0025.
Span-entropy against Random-exact: lower in 0 of 3 seeds, higher in 3 of 3, mean d +0.0059 nats per token, SD 0.0032.
Span-entropy against Span-shuffled: lower in 2 of 3 seeds, higher in 1 of 3, mean d -0.0019 nats per token, SD 0.0027.
4 of 4 grouped arms are lower than NTP in all 3 seeds; TST-4 has the lowest mean.
The unfiltered stream gives the same order of arm means.
Filtered means, in nats per token: NTP 3.2354568492, TST-4 3.1972366995, Random-exact 3.2038129735, Span-entropy 3.2097085369, Span-shuffled 3.2115588437.

### Final dev NLL by arm

| Arm | Filtered mean | Filtered SD | Unfiltered mean | Unfiltered SD |
|---|---|---|---|---|
| NTP | 3.235457 | 0.002225 | 3.240489 | 0.001922 |
| TST-4 | 3.197237 | 0.000528 | 3.201906 | 0.000520 |
| Random-exact | 3.203813 | 0.000499 | 3.208191 | 0.000403 |
| Span-entropy | 3.209709 | 0.002757 | 3.214205 | 0.002684 |
| Span-shuffled | 3.211559 | 0.000637 | 3.215901 | 0.000383 |

Nats per target token, lower is better; n = 3 seeds; SD is the sample SD.

### Per-seed final dev values

| Arm | Seed | Filtered NLL | Unfiltered NLL | Unfiltered bits/byte | Step |
|---|---|---|---|---|---|
| NTP | 0 | 3.237877 | 3.242633 | 1.085643 | 15259 |
| NTP | 1 | 3.234993 | 3.239912 | 1.084732 | 15259 |
| NTP | 2 | 3.233500 | 3.238921 | 1.084400 | 15259 |
| TST-4 | 0 | 3.197266 | 3.202062 | 1.072060 | 15652 |
| TST-4 | 1 | 3.197749 | 3.202329 | 1.072149 | 15652 |
| TST-4 | 2 | 3.196695 | 3.201326 | 1.071813 | 15652 |
| Random-exact | 0 | 3.203245 | 3.207761 | 1.073968 | 15652 |
| Random-exact | 1 | 3.204180 | 3.208252 | 1.074132 | 15652 |
| Random-exact | 2 | 3.204013 | 3.208559 | 1.074235 | 15652 |
| Span-entropy | 0 | 3.212522 | 3.216926 | 1.077036 | 15652 |
| Span-entropy | 1 | 3.209593 | 3.214130 | 1.076100 | 15652 |
| Span-entropy | 2 | 3.207011 | 3.211560 | 1.075240 | 15652 |
| Span-shuffled | 0 | 3.211306 | 3.215784 | 1.076654 | 15652 |
| Span-shuffled | 1 | 3.212283 | 3.216330 | 1.076836 | 15652 |
| Span-shuffled | 2 | 3.211087 | 3.215591 | 1.076589 | 15652 |

### Paired differences

| Comparison | Stream | Role | d seeds 0 / 1 / 2 | Mean d | SD d | Lower | Paired t 95% | Exact p | Holm p |
|---|---|---|---|---|---|---|---|---|---|
| Span-entropy - NTP | filtered | family | -0.025355 / -0.025400 / -0.026489 | -0.025748 | 0.000642 | 3 of 3 | [-0.027344, -0.024153] | 0.25 | 1.00 |
| Span-entropy - TST-4 | filtered | family | +0.015255 / +0.011844 / +0.010316 | +0.012472 | 0.002529 | 0 of 3 | [+0.006190, +0.018753] | 0.25 | 1.00 |
| Span-entropy - Random-exact | filtered | family | +0.009276 / +0.005413 / +0.002998 | +0.005896 | 0.003167 | 0 of 3 | [-0.001971, +0.013763] | 0.25 | 1.00 |
| Span-entropy - Span-shuffled | filtered | family | +0.001216 / -0.002690 / -0.004076 | -0.001850 | 0.002744 | 2 of 3 | [-0.008667, +0.004967] | 0.50 | 1.00 |
| Span-entropy - NTP | unfiltered | family | -0.025708 / -0.025782 / -0.027361 | -0.026284 | 0.000934 | 3 of 3 | [-0.028603, -0.023964] | 0.25 | 1.00 |
| Span-entropy - TST-4 | unfiltered | family | +0.014864 / +0.011800 / +0.010234 | +0.012299 | 0.002355 | 0 of 3 | [+0.006449, +0.018149] | 0.25 | 1.00 |
| Span-entropy - Random-exact | unfiltered | family | +0.009165 / +0.005878 / +0.003001 | +0.006014 | 0.003084 | 0 of 3 | [-0.001648, +0.013676] | 0.25 | 1.00 |
| Span-entropy - Span-shuffled | unfiltered | family | +0.001142 / -0.002200 / -0.004031 | -0.001696 | 0.002623 | 2 of 3 | [-0.008212, +0.004819] | 0.50 | 1.00 |
| TST-4 - NTP | filtered | descriptive | -0.040611 / -0.037244 / -0.036806 | -0.038220 | 0.002082 | 3 of 3 | [-0.043391, -0.033049] |  |  |
| Random-exact - NTP | filtered | descriptive | -0.034631 / -0.030813 / -0.029487 | -0.031644 | 0.002671 | 3 of 3 | [-0.038278, -0.025009] |  |  |
| Span-shuffled - NTP | filtered | descriptive | -0.026571 / -0.022710 / -0.022413 | -0.023898 | 0.002320 | 3 of 3 | [-0.029660, -0.018136] |  |  |
| TST-4 - NTP | unfiltered | descriptive | -0.040571 / -0.037582 / -0.037595 | -0.038583 | 0.001722 | 3 of 3 | [-0.042861, -0.034305] |  |  |
| Random-exact - NTP | unfiltered | descriptive | -0.034872 / -0.031660 / -0.030362 | -0.032298 | 0.002322 | 3 of 3 | [-0.038066, -0.026529] |  |  |
| Span-shuffled - NTP | unfiltered | descriptive | -0.026849 / -0.023582 / -0.023330 | -0.024587 | 0.001963 | 3 of 3 | [-0.029464, -0.019711] |  |  |

d is the first arm minus the second arm within a seed; a negative d means the first arm has the lower NLL. The t interval uses t(0.975, 2) = 4.303, assumes normal seed differences, and is per comparison, not simultaneous. Exact p counts ties over all 8 sign vectors; Holm adjusts over the 8 family rows. With 3 seeds the smallest exact p is 0.25, so no family test can reject at 0.05, and a nonrejection is not evidence of equivalence. Descriptive rows have no test.

### Exposure and GPU time

| Arm | Updates (grouped + singleton) | Source tokens | Estimated FLOPs | Compute fraction | Mean step s | Mean job s | Mean input s | Step GPU-h | Job GPU-h |
|---|---|---|---|---|---|---|---|---|---|
| NTP | 15,259 (0 + 15,259) | 1,000,013,824 | 2.390786e+17 | 1.000014 | 5,058 | 5,194 | 16 | 4.22 | 4.33 |
| TST-4 | 15,652 (4,971 + 10,681) | 2,003,107,840 | 2.390873e+17 | 1.000050 | 5,041 | 5,177 | 20 | 4.20 | 4.31 |
| Random-exact | 15,652 (4,971 + 10,681) | 2,003,107,840 | 2.390873e+17 | 1.000050 | 5,150 | 5,286 | 112 | 4.29 | 4.41 |
| Span-entropy | 15,652 (4,971 + 10,681) | 2,003,107,840 | 2.390873e+17 | 1.000050 | 5,364 | 5,801 | 308 | 4.47 | 4.83 |
| Span-shuffled | 15,652 (4,971 + 10,681) | 2,003,107,840 | 2.390873e+17 | 1.000050 | 5,329 | 5,796 | 308 | 4.44 | 4.83 |
| All 15 runs |  |  |  |  | 5,189 | 5,451 | 153 | 21.62 | 22.71 |

FLOPs are the estimated backbone and output-head count of the shared compute counter, not measured hardware FLOPs; the grouped arms exceed NTP by 0.00362%. Step time is the synchronized optimizer-step time; job time is the Slurm elapsed time of the training job without queue wait, with startup, 4 dev evals, checkpoints and, for the Span arms, the score-cache load. Each job used one GPU. Span-entropy is slower than TST-4: mean step time +6.41%, mean job time +12.05%.

Scorer, not in the GPU-hour totals: the shared score cache came from one CPU job (18755565, elapsed 1:47:12, 6,432 s). Its counter scorer_one_time_seconds = 54.9 s covers only the n-gram fit and calibration scoring, so it is a partial cost. The per-run counter scorer_amortized_seconds = 988.3 s is a rate-based charge, not a measured time.

### Snapshot verification flags

| Check | Runs passing |
|---|---|
| manifest status complete | 15 of 15 |
| Slurm state COMPLETED, exit 0:0 | 15 of 15 |
| one Slurm job, no resume | 15 of 15 |
| config hash equals ledger hash | 15 of 15 |
| checkpoint sha256 equals manifest | 15 of 15 |
| checkpoint step equals optimizer steps | 15 of 15 |
| train steps contiguous from 1 | 15 of 15 |
| no nonfinite loss or grad norm | 15 of 15 |
| no singleton-phase loss spike | 15 of 15 |
| unique source tokens equal consumed | 15 of 15 |
| zero padding positions | 15 of 15 |
| final compute fraction >= 1 | 15 of 15 |
| peak LR 0.0024 | 15 of 15 |
| no standalone dev or test eval | 15 of 15 |

source/verify_main.py computed these flags on Della from the raw run files and sacct. This package counts them; it did not recheck the raw files.

<!-- END GENERATED -->

## Setup

- Arms: NTP, TST-4, Random-exact, Span-entropy and Span-shuffled, as defined in SPAN.md section 9.
- Model: the same decoder-only transformer for every arm, with 35,660,288 parameters, 8 layers, width 512, a 16,384-token BPE vocabulary, tied embeddings and RoPE.
- Budget: matched estimated backbone compute at 1B NTP-reference source tokens.
  NTP reads 1,000,013,824 source tokens.
  Each grouped arm reads 2,003,107,840 source tokens, 2.003 times NTP, because 30% of its compute is grouped at mean size 4.
  No token is repeated.
- Grouped arms: 4,971 grouped updates, then 10,681 singleton updates, with T = 1,024 source tokens and K = 256 groups per block and a maximum group size of 8.
  Span-entropy splits on causal order-3 n-gram entropy with the feedback threshold at the code default gain 4.
  Span-shuffled runs the same partitioner on the scores of a different training block.
- Optimizer: AdamW, peak LR 2.4e-3 for every arm, cosine schedule on the shared compute counter.
- Data: FineWeb-Edu `sample/10BT` at revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`.
  Training uses document-local full 1,024-token blocks.
- Evaluation: ordinary autoregressive NLL on dev at four compute fractions in each run.
  The tables use the last one, at the final checkpoint.
  The filtered stream has 5,580 full-block windows from 2,711 documents.
  The unfiltered stream has 14,533 windows from 8,958 documents and includes short documents and tails.
- Hardware: one non-MIG 80 GB GPU per training job on Della, at training commit `cdae724`.

## Interpretation

- Fixed superposition helps at this scale and budget: every grouped arm has a lower dev NLL than NTP in every seed.
  This is a descriptive comparison at matched estimated compute, where the grouped arms also read about twice the source tokens.
- Content-aware allocation does not help in this configuration.
  Span-entropy loses to TST-4 and to Random-exact in every seed, and its difference from Span-shuffled changes sign across seeds.
  This is the SPAN.md section 14 outcome "Grouped methods beat NTP but Span does not beat fixed TST".
- Span-entropy also takes more step time and more job time than TST-4, so the runs give no support for a net efficiency gain.
- The result applies to this implementation: an n-gram entropy proxy, a feedback controller at gain 4, mean pooling of raw embeddings, 35.7M parameters and a 1B budget.
  It does not show that all adaptive grouping fails.
- An independent method audit of commit `cdae724` found no critical bug in target alignment, causal scoring, loss normalization, the optimizer transition or evaluation.
  It read the source and ran 46 focused test cases; it did not recompute the snapshot flags.

## Limits

- Three seeds: the smallest exact sign-flip p is 0.25, all Holm-adjusted p-values are 1, and no comparison can be rejected at 0.05.
  A nonrejection is not evidence of equivalence; no equivalence margin exists.
  The paired t intervals assume normal seed differences and are per comparison, not simultaneous.
- Pairing: same-seed runs of different arms share the initial weights, and every run reads the same ordered training stream from row 0.
  The seed changes only the initialization and the random controls, so the seed spread does not include data-order variation.
- Dev reuse: the pilot LR grid was extended twice at its top edge, to 2.4e-3 and 4.8e-3, after dev results were seen, and 2.4e-3 was chosen on dev NLL.
  The paired-analysis protocol `span-eval-protocol-v1.md` was written after the main dev results were seen.
  It is a post-dev protocol, not a preregistration, and the dev values are not held-out values.
- Training filter: training uses only full 1,024-token blocks, which come from 30% of the training documents.
  This biases training toward long documents.
  Every arm has the same filter, and the unfiltered dev stream gives the same order of arm means.
- Context reset: each evaluation window starts again with BOS and no earlier context, also inside long documents.
  The NLL is not a full-document-context NLL.
- Exposure: at matched estimated compute the grouped arms read 2.003 times the NTP source tokens.
  Grouped-against-NTP differences therefore mix data exposure with grouping; the grouped arms have identical exposure to each other.
- Compute and time: FLOPs are estimates from the shared counter, not hardware measurements.
  Times come from one job per run on a shared cluster, not from a controlled benchmark.
- Scorer accounting is incomplete.
  The full one-time build of the score cache was one CPU job of 1:47:12 elapsed time.
  The counter value of 54.9 s covers only the n-gram fit and calibration scoring.
  The score-cache load is inside the Span job times but outside the step times.
- Span-shuffled matches Span-entropy in length distribution over the whole cache, not exactly over the consumed prefix, so the small Span-entropy against Span-shuffled difference does not isolate alignment.
- Production lineage was checked only in part.
  `source/verify_main.py` computed the verification flags on Della from the raw run files; this package did not recompute them.
  The audit checked the source safeguards and small fixtures, not the production scorer manifests or cache rows.
  The snapshot does not hold the resolved feedback gain, the forced-decision rates or the realized length histograms of the main runs.
- Bits per byte are in the snapshot for the unfiltered stream only.

## Not completed

These items were deliberately not run when the study closed.
They are neither results nor cancelled negative results.

- Test-split evaluation of the 15 final checkpoints, which `span-eval-protocol-v1.md` specifies.
- The time-to-quality endpoint, SPAN.md primary endpoint 2: compute and runtime to reach a dev quality target.
- Exploratory arms at seed 0: TST-2, Span-surprise, Span-repetition, Random-hist, and TST-faithful with its paired NTP run.
- The iso-data panel: TST-4, Span-shuffled and Span-entropy at about 1B source tokens.
- Diagnostics of SPAN.md sections 11.2 and 11.3: loss slices, minimal pairs, realized length histograms on the main runs, high-score isolation and gradient norms by group length.
- Document bootstrap intervals and plots of dev NLL against compute, time and tokens.

## Files

All files are in `main_dev/`.

| File | Content |
|---|---|
| `source/verify_main.json` | Snapshot of the 15 runs, made on Della; sha256 `bee2331b27e72442e8d04d057955c49c21ea3b8d4b1468ec35a9151e6d011841` |
| `source/verify_main.py` | Script that made the snapshot from the run manifests, metrics, checkpoints and sacct |
| `inputs.json` | Provenance and scorer costs that the snapshot does not hold, each with its source |
| `runs.csv` | One row per run: counters, times, verification flags and final dev NLL |
| `evals.csv` | The four dev evaluations of each run |
| `arms.csv` | Mean, sample SD and per-seed final dev NLL by arm and stream |
| `paired.csv` | Paired differences, t intervals, exact p and Holm p |
| `costs.csv` | Exposure, mean times and GPU-hours by arm, and the total |
| `summary.json` | Main values and provenance in one file |

The generated files and the generated part of this report come from `span/analysis/main_dev.py`.
To check them offline:

```sh
uv run --locked python -m span.analysis.main_dev --check
```

Without `--check` the command rewrites them.
It reads only the files above; it needs no Della access and submits no job.
