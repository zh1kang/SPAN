"""Summarize the 15 core main runs on dev: python -m span.analysis.main_dev [--check].

Reads results/main_dev/inputs.json and the snapshot it names (source/verify_main.json, made on
Della by source/verify_main.py), refuses a snapshot whose sha256 differs from inputs.json, and
writes runs.csv, evals.csv, arms.csv, paired.csv, costs.csv and summary.json next to them plus
the generated tables of results/README.md. --check writes nothing and exits 1 when a file
differs from what it would write. It is offline and needs no Della access.

Every NLL, count and time comes from the per-run snapshot records; inputs.json supplies only
provenance and the scorer costs. Paired statistics follow span-eval-protocol-v1.md section 3:
seed-paired differences, sample SD (ddof 1), a per-comparison paired t 95% interval with df 2
that assumes normal seed differences, and exact two-sided sign-flip p-values with ties counted,
Holm-adjusted over the 8 family tests. With 3 seeds the smallest exact p is 2/8, so no family
test can reject at 0.05. All values are dev values; no test split was evaluated.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO / "results" / "main_dev"
REPORT = REPO / "results" / "README.md"
BEGIN = "<!-- BEGIN GENERATED: python -m span.analysis.main_dev -->"
END = "<!-- END GENERATED -->"

ARMS = ("ntp", "tst", "random_exact", "span_entropy", "span_shuffled")
LABELS = {
    "ntp": "NTP",
    "tst": "TST-4",
    "random_exact": "Random-exact",
    "span_entropy": "Span-entropy",
    "span_shuffled": "Span-shuffled",
}
SEEDS = (0, 1, 2)
STREAMS = ("filtered", "unfiltered")
EVAL_POINTS = 4
# Snapshot eval tuple: (compute fraction rounded to 5 places, step, filtered NLL,
# unfiltered NLL, unfiltered bits per byte), from metrics.jsonl records of kind "eval".
EVAL_FIELDS = (
    "compute_fraction",
    "step",
    "filtered_nll",
    "unfiltered_nll",
    "unfiltered_bpb",
)
# Comparisons are Span-entropy minus comparator within seed (span-eval-protocol-v1.md section 2).
FAMILY = (("span_entropy", "ntp"), ("span_entropy", "tst"))
FAMILY += (("span_entropy", "random_exact"), ("span_entropy", "span_shuffled"))
DESCRIPTIVE = (("tst", "ntp"), ("random_exact", "ntp"), ("span_shuffled", "ntp"))
# t(0.975, df=2); df 2 has the closed form t_p = (2p - 1) / sqrt(2 p (1 - p)).
T975_DF2 = 0.95 / math.sqrt(2 * 0.975 * 0.025)

# Snapshot key -> output column, with the source of each value (see source/verify_main.py).
RUN_FIELDS = (
    ("status", "status"),  # run_manifest.json status
    ("slurm", "slurm_state"),  # sacct State
    ("exit", "slurm_exit"),  # sacct ExitCode
    ("jobs", "jobs"),  # Slurm jobs recorded in the manifest
    ("lr", "peak_lr"),
    ("ref", "reference_source_tokens"),
    ("opt", "optimizer_steps"),
    ("g", "grouped_steps"),
    ("sg", "singleton_steps"),
    ("switch", "switch_step"),  # first train record of the singleton phase
    ("ck_step", "checkpoint_step"),
    ("src", "source_tokens"),
    ("uniq", "unique_source_tokens"),
    ("pad", "padding_positions"),
    ("blocks", "blocks"),
    (
        "flops",
        "compute_flops_estimated",
    ),  # shared counter: backbone and head, not measured
    ("final_cf", "final_compute_fraction"),
    ("job_s", "job_elapsed_s"),  # sacct ElapsedRaw: whole Slurm job, no queue wait
    (
        "step_s",
        "train_step_s",
    ),  # counters.wall_time_s: synchronized optimizer steps only
    ("py_s", "process_s"),  # manifest finished - started timestamps
    ("input_s", "input_s"),  # counters.input_time_s
    ("mem", "peak_memory_allocated_bytes"),
    ("bytes", "run_dir_bytes"),
    ("hash_ok", "config_hash_matches_ledger"),
    ("ck_ok", "checkpoint_sha256_matches_manifest"),
    ("steps_contig", "steps_contiguous"),
    ("nonfinite", "nonfinite_train_records"),
    (
        "spikes",
        "singleton_loss_spikes",
    ),  # loss > 1.2 x mean of the previous 100 records
    ("splits", "standalone_eval_splits"),  # manifest evals.splits; empty: no test eval
)


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_inputs(results_dir) -> tuple[dict, dict]:
    """inputs.json and the snapshot it names, after the snapshot sha256 check."""
    results_dir = Path(results_dir)
    inputs = json.loads((results_dir / "inputs.json").read_text())
    snapshot_path = results_dir / inputs["snapshot"]["file"]
    found = sha256_file(snapshot_path)
    if found != inputs["snapshot"]["sha256"]:
        raise ValueError(
            f"{snapshot_path}: sha256 {found}, inputs.json expects "
            f"{inputs['snapshot']['sha256']}"
        )
    return inputs, json.loads(snapshot_path.read_text())


def run_records(snapshot: dict) -> list[dict]:
    """One record per run in ARMS x SEEDS order; refuses missing, extra or incomplete runs."""
    expected = [f"{arm}-s{seed}" for arm in ARMS for seed in SEEDS]
    if sorted(snapshot) != sorted(expected):
        missing = sorted(set(expected) - set(snapshot))
        extra = sorted(set(snapshot) - set(expected))
        raise ValueError(f"snapshot runs: missing {missing}, extra {extra}")
    records = []
    for name in expected:
        raw = snapshot[name]
        arm, seed = name.rsplit("-s", 1)
        if raw["seed"] != int(seed):
            raise ValueError(f"{name}: snapshot seed {raw['seed']}")
        if raw["status"] != "complete":
            raise ValueError(f"{name}: status {raw['status']}")
        evals = [dict(zip(EVAL_FIELDS, row, strict=True)) for row in raw["evals"]]
        if len(evals) != EVAL_POINTS:
            raise ValueError(f"{name}: {len(evals)} dev evals, expected {EVAL_POINTS}")
        if evals[-1]["step"] != raw["opt"] or evals[-1]["compute_fraction"] < 1:
            raise ValueError(
                f"{name}: last dev eval is not at the final step and budget"
            )
        record = {"run": name, "arm": arm, "seed": int(seed)}
        record |= {column: raw[key] for key, column in RUN_FIELDS}
        record["gmax_after_step_500"], record["gmax_step"] = raw["gmax_after500"]
        for stream in STREAMS:
            record[f"final_{stream}_nll"] = evals[-1][f"{stream}_nll"]
        record["final_unfiltered_bpb"] = evals[-1]["unfiltered_bpb"]
        record["evals"] = evals
        records.append(record)
    return records


def mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def sample_sd(values) -> float:
    values = list(values)
    centre = mean(values)
    return math.sqrt(math.fsum((v - centre) ** 2 for v in values) / (len(values) - 1))


def paired_t_interval(diffs) -> tuple[float, float]:
    """Mean +- t(0.975, df 2) x SD / sqrt(3); defined here for exactly 3 differences."""
    if len(diffs) != 3:
        raise ValueError("the closed-form t quantile is for n = 3 (df 2) only")
    half = T975_DF2 * sample_sd(diffs) / math.sqrt(3)
    return mean(diffs) - half, mean(diffs) + half


def sign_flip_p(diffs) -> float:
    """Exact two-sided sign-flip p of |mean|, counting ties, over all 2^n sign vectors."""
    observed = abs(mean(diffs))
    # Sign flips sum the same magnitudes in another order, so an exact tie can differ by
    # rounding; this tolerance counts those ties.
    tolerance = 1e-12 * max(1.0, math.fsum(abs(d) for d in diffs))
    vectors = list(itertools.product((1, -1), repeat=len(diffs)))
    hits = sum(
        abs(mean(s * d for s, d in zip(signs, diffs, strict=True)))
        >= observed - tolerance
        for signs in vectors
    )
    return hits / len(vectors)


def holm(pvalues) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def _by_arm(records) -> dict[str, list[dict]]:
    return {arm: [r for r in records if r["arm"] == arm] for arm in ARMS}


def arm_rows(records) -> list[dict]:
    rows = []
    for arm, runs in _by_arm(records).items():
        for stream in STREAMS:
            values = [r[f"final_{stream}_nll"] for r in runs]
            row = {"arm": arm, "label": LABELS[arm], "stream": stream, "n": len(values)}
            row |= {f"nll_s{r['seed']}": r[f"final_{stream}_nll"] for r in runs}
            row |= {"mean": mean(values), "sd": sample_sd(values)}
            row |= {"min": min(values), "max": max(values)}
            rows.append(row)
    return rows


def paired_rows(records) -> list[dict]:
    final = {
        (r["arm"], r["seed"], s): r[f"final_{s}_nll"] for r in records for s in STREAMS
    }
    rows = []
    for role, pairs in (("family", FAMILY), ("descriptive", DESCRIPTIVE)):
        for stream in STREAMS:
            for arm, comparator in pairs:
                diffs = [
                    final[arm, s, stream] - final[comparator, s, stream] for s in SEEDS
                ]
                low, high = paired_t_interval(diffs)
                row = {
                    "role": role,
                    "comparison": f"{LABELS[arm]} - {LABELS[comparator]}",
                    "arm": arm,
                    "comparator": comparator,
                    "stream": stream,
                }
                row |= {f"d_s{s}": d for s, d in zip(SEEDS, diffs, strict=True)}
                row |= {"mean": mean(diffs), "sd": sample_sd(diffs)}
                row |= {
                    "n_lower": sum(d < 0 for d in diffs),
                    "n_higher": sum(d > 0 for d in diffs),
                }
                row |= {"t95_low": low, "t95_high": high}
                row["sign_flip_p"] = sign_flip_p(diffs) if role == "family" else None
                rows.append(row)
    family = [r for r in rows if r["role"] == "family"]
    for row, adjusted in zip(
        family, holm([r["sign_flip_p"] for r in family]), strict=True
    ):
        row["holm_p"] = adjusted
    for row in rows:
        row.setdefault("holm_p", None)
    return rows


def _single(runs, column):
    values = {r[column] for r in runs}
    if len(values) != 1:
        raise ValueError(f"{column} differs across seeds of {runs[0]['arm']}: {values}")
    return values.pop()


def cost_rows(records) -> list[dict]:
    """Per-arm exposure and GPU time, then a total row. One GPU per job, so job seconds are
    GPU seconds; the CPU scorer job is reported apart (inputs.json) and never added."""
    rows = []
    groups = list(_by_arm(records).items()) + [("total", records)]
    for arm, runs in groups:
        row = {"arm": arm, "label": LABELS.get(arm, "All 15 runs"), "runs": len(runs)}
        if arm != "total":
            for column in ("optimizer_steps", "grouped_steps", "singleton_steps"):
                row[column] = _single(runs, column)
            for column in (
                "source_tokens",
                "compute_flops_estimated",
                "final_compute_fraction",
            ):
                row[column] = _single(runs, column)
        for column in ("train_step_s", "job_elapsed_s", "input_s"):
            row[f"mean_{column}"] = mean(r[column] for r in runs)
        row["mean_non_step_s"] = mean(
            r["job_elapsed_s"] - r["train_step_s"] for r in runs
        )
        row["job_gpu_hours"] = math.fsum(r["job_elapsed_s"] for r in runs) / 3600
        row["train_step_gpu_hours"] = math.fsum(r["train_step_s"] for r in runs) / 3600
        row["peak_memory_allocated_gib"] = (
            max(r["peak_memory_allocated_bytes"] for r in runs) / 2**30
        )
        rows.append(row)
    return rows


def check_rows(records) -> list[dict]:
    """Snapshot verification flags, counted over the 15 runs. These flags were computed on
    Della by source/verify_main.py; this module only counts them."""
    checks = (
        ("manifest status complete", lambda r: r["status"] == "complete"),
        (
            "Slurm state COMPLETED, exit 0:0",
            lambda r: (r["slurm_state"], r["slurm_exit"]) == ("COMPLETED", "0:0"),
        ),
        ("one Slurm job, no resume", lambda r: r["jobs"] == 1),
        (
            "config hash equals ledger hash",
            lambda r: r["config_hash_matches_ledger"] is True,
        ),
        (
            "checkpoint sha256 equals manifest",
            lambda r: r["checkpoint_sha256_matches_manifest"] is True,
        ),
        (
            "checkpoint step equals optimizer steps",
            lambda r: r["checkpoint_step"] == r["optimizer_steps"],
        ),
        ("train steps contiguous from 1", lambda r: r["steps_contiguous"] is True),
        ("no nonfinite loss or grad norm", lambda r: r["nonfinite_train_records"] == 0),
        ("no singleton-phase loss spike", lambda r: r["singleton_loss_spikes"] == 0),
        (
            "unique source tokens equal consumed",
            lambda r: r["unique_source_tokens"] == r["source_tokens"],
        ),
        ("zero padding positions", lambda r: r["padding_positions"] == 0),
        ("final compute fraction >= 1", lambda r: r["final_compute_fraction"] >= 1),
        ("peak LR 0.0024", lambda r: r["peak_lr"] == 0.0024),
        ("no standalone dev or test eval", lambda r: r["standalone_eval_splits"] == []),
    )
    return [
        {
            "check": name,
            "passed": sum(bool(test(r)) for r in records),
            "runs": len(records),
        }
        for name, test in checks
    ]


def eval_rows(records) -> list[dict]:
    return [
        {"run": r["run"], "arm": r["arm"], "seed": r["seed"], "eval": i + 1} | e
        for r in records
        for i, e in enumerate(r["evals"])
    ]


def build(inputs: dict, snapshot: dict) -> dict:
    records = run_records(snapshot)
    runs = [{k: v for k, v in r.items() if k != "evals"} for r in records]
    for run in runs:
        run["standalone_eval_splits"] = ";".join(run["standalone_eval_splits"])
    return {
        "runs": runs,
        "evals": eval_rows(records),
        "arms": arm_rows(records),
        "paired": paired_rows(records),
        "costs": cost_rows(records),
        "checks": check_rows(records),
    }


def _cell(value):
    if value is None:
        return ""
    return repr(value) if isinstance(value, float) else value


def _csv(rows) -> str:
    """Columns in first-seen order over all rows; a key a row lacks is an empty cell."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_cell(row.get(column)) for column in columns])
    return out.getvalue()


def _summary(inputs: dict, tables: dict) -> str:
    arms = {
        f"{r['arm']}/{r['stream']}": {k: r[k] for k in ("n", "mean", "sd")}
        for r in tables["arms"]
    }
    total = tables["costs"][-1]
    summary = {
        "schema_version": 1,
        "scope": "dev split only; final periodic eval of each run; no test evaluation",
        "generator": "python -m span.analysis.main_dev",
        "snapshot_sha256": inputs["snapshot"]["sha256"],
        "training_commit": inputs["training"]["commit"],
        "parameters": inputs["training"]["parameters"],
        "runs": len(tables["runs"]),
        "arm_final_dev_nll": arms,
        "paired": tables["paired"],
        "statistics": {
            "t975_df2": T975_DF2,
            "min_exact_sign_flip_p": 2 / 2 ** len(SEEDS),
            "family_size": len(FAMILY) * len(STREAMS),
            "note": "paired t intervals assume normal seed differences and are not simultaneous; "
            "exact p-values assume sign-exchangeable seed differences; no equivalence margin",
        },
        "gpu_hours": {
            "job": total["job_gpu_hours"],
            "train_step": total["train_step_gpu_hours"],
        },
        "scorer": {
            k: inputs["scorer"][k]
            for k in ("cpu_job_id", "cpu_job_elapsed_s", "partial_one_time_s")
        },
        "checks": tables["checks"],
    }
    return json.dumps(summary, indent=1) + "\n"


def _f(value, places=6) -> str:
    return f"{value:.{places}f}"


def _signed(value, places=6) -> str:
    return f"{value:+.{places}f}"


def _table(header, rows) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]


def _lead(tables: dict) -> list[str]:
    """Result statements computed from the tables, one sentence per line."""
    means = {(r["arm"], r["stream"]): r["mean"] for r in tables["arms"]}
    paired = {(r["arm"], r["comparator"], r["stream"]): r for r in tables["paired"]}

    def versus(comparator, stream="filtered"):
        row = paired["span_entropy", comparator, stream]
        return (
            f"lower in {row['n_lower']} of 3 seeds, higher in {row['n_higher']} of 3, "
            f"mean d {_signed(row['mean'], 4)} nats per token, SD {row['sd']:.4f}"
        )

    order = {s: sorted(ARMS, key=lambda a: means[a, s]) for s in STREAMS}
    best = LABELS[order["filtered"][0]]
    grouped = ARMS[1:]
    below_ntp = sum(paired[arm, "ntp", "filtered"]["n_lower"] == 3 for arm in grouped)
    same = "the same" if order["filtered"] == order["unfiltered"] else "a different"
    return [
        "## Result",
        "",
        f"Span-entropy against TST-4 on filtered dev NLL: {versus('tst')}.",
        f"Span-entropy against Random-exact: {versus('random_exact')}.",
        f"Span-entropy against Span-shuffled: {versus('span_shuffled')}.",
        (
            f"{below_ntp} of {len(grouped)} grouped arms are lower than NTP in all 3 seeds; "
            f"{best} has the lowest mean."
        ),
        f"The unfiltered stream gives {same} order of arm means.",
        "Filtered means, in nats per token: "
        + ", ".join(f"{LABELS[a]} {means[a, 'filtered']:.10f}" for a in ARMS)
        + ".",
        "",
    ]


def render_report(inputs: dict, tables: dict) -> str:
    """The generated block of results/README.md."""
    out = [BEGIN, "", *_lead(tables), "### Final dev NLL by arm", ""]
    rows = []
    for arm in ARMS:
        cells = [LABELS[arm]]
        for stream in STREAMS:
            row = next(
                r for r in tables["arms"] if r["arm"] == arm and r["stream"] == stream
            )
            cells += [_f(row["mean"]), _f(row["sd"])]
        rows.append(cells)
    header = ["Arm", "Filtered mean", "Filtered SD", "Unfiltered mean", "Unfiltered SD"]
    out += _table(header, rows)
    out += [
        "",
        "Nats per target token, lower is better; n = 3 seeds; SD is the sample SD.",
        "",
    ]

    out += ["### Per-seed final dev values", ""]
    rows = [
        [
            LABELS[r["arm"]],
            r["seed"],
            _f(r["final_filtered_nll"]),
            _f(r["final_unfiltered_nll"]),
            _f(r["final_unfiltered_bpb"]),
            r["checkpoint_step"],
        ]
        for r in tables["runs"]
    ]
    out += _table(
        [
            "Arm",
            "Seed",
            "Filtered NLL",
            "Unfiltered NLL",
            "Unfiltered bits/byte",
            "Step",
        ],
        rows,
    )
    out += [""]

    out += ["### Paired differences", ""]
    rows = []
    for r in tables["paired"]:
        p = "" if r["sign_flip_p"] is None else f"{r['sign_flip_p']:.2f}"
        holm_p = "" if r["holm_p"] is None else f"{r['holm_p']:.2f}"
        rows.append(
            [
                r["comparison"],
                r["stream"],
                r["role"],
                " / ".join(_signed(r[f"d_s{s}"]) for s in SEEDS),
                _signed(r["mean"]),
                _f(r["sd"]),
                f"{r['n_lower']} of 3",
                f"[{_signed(r['t95_low'])}, {_signed(r['t95_high'])}]",
                p,
                holm_p,
            ]
        )
    header = [
        "Comparison",
        "Stream",
        "Role",
        "d seeds 0 / 1 / 2",
        "Mean d",
        "SD d",
        "Lower",
        "Paired t 95%",
        "Exact p",
        "Holm p",
    ]
    out += _table(header, rows)
    out += [
        "",
        (
            "d is the first arm minus the second arm within a seed; a negative d means the first "
            "arm has the lower NLL. "
            f"The t interval uses t(0.975, 2) = {T975_DF2:.3f}, assumes normal seed differences, "
            "and is per comparison, not simultaneous. "
            "Exact p counts ties over all 8 sign vectors; Holm adjusts over the 8 family rows. "
            f"With 3 seeds the smallest exact p is {2 / 2 ** len(SEEDS):.2f}, so no family test can "
            "reject at 0.05, and a nonrejection is not evidence of equivalence. "
            "Descriptive rows have no test."
        ),
        "",
    ]

    out += ["### Exposure and GPU time", ""]
    rows = []
    for r in tables["costs"]:
        exposure = (
            ["", "", "", ""]
            if r["arm"] == "total"
            else [
                f"{r['optimizer_steps']:,} ({r['grouped_steps']:,} + {r['singleton_steps']:,})",
                f"{r['source_tokens']:,}",
                f"{r['compute_flops_estimated']:.6e}",
                f"{r['final_compute_fraction']:.6f}",
            ]
        )
        rows.append(
            [
                r["label"],
                *exposure,
                f"{r['mean_train_step_s']:,.0f}",
                f"{r['mean_job_elapsed_s']:,.0f}",
                f"{r['mean_input_s']:,.0f}",
                f"{r['train_step_gpu_hours']:.2f}",
                f"{r['job_gpu_hours']:.2f}",
            ]
        )
    header = [
        "Arm",
        "Updates (grouped + singleton)",
        "Source tokens",
        "Estimated FLOPs",
        "Compute fraction",
        "Mean step s",
        "Mean job s",
        "Mean input s",
        "Step GPU-h",
        "Job GPU-h",
    ]
    out += _table(header, rows)
    by_arm = {r["arm"]: r for r in tables["costs"]}
    span, tst = by_arm["span_entropy"], by_arm["tst"]
    step_pct = 100 * (span["mean_train_step_s"] / tst["mean_train_step_s"] - 1)
    job_pct = 100 * (span["mean_job_elapsed_s"] / tst["mean_job_elapsed_s"] - 1)
    flops_pct = 100 * (
        tst["compute_flops_estimated"] / by_arm["ntp"]["compute_flops_estimated"] - 1
    )
    scorer = inputs["scorer"]
    out += [
        "",
        (
            "FLOPs are the estimated backbone and output-head count of the shared compute counter, "
            f"not measured hardware FLOPs; the grouped arms exceed NTP by {flops_pct:.5f}%. "
            "Step time is the synchronized optimizer-step time; job time is the Slurm elapsed time "
            "of the training job without queue wait, with startup, 4 dev evals, checkpoints and, for "
            "the Span arms, the score-cache load. Each job used one GPU. "
            f"Span-entropy is slower than TST-4: mean step time {_signed(step_pct, 2)}%, "
            f"mean job time {_signed(job_pct, 2)}%."
        ),
        "",
        (
            f"Scorer, not in the GPU-hour totals: the shared score cache came from one CPU job "
            f"({scorer['cpu_job_id']}, elapsed {scorer['cpu_job_elapsed']}, "
            f"{scorer['cpu_job_elapsed_s']:,} s). Its counter scorer_one_time_seconds = "
            f"{scorer['partial_one_time_s']} s covers only the n-gram fit and calibration scoring, "
            f"so it is a partial cost. The per-run counter scorer_amortized_seconds = "
            f"{scorer['amortized_charge_s_per_span_run']} s is a rate-based charge, not a measured time."
        ),
        "",
    ]

    out += ["### Snapshot verification flags", ""]
    out += _table(
        ["Check", "Runs passing"],
        [[c["check"], f"{c['passed']} of {c['runs']}"] for c in tables["checks"]],
    )
    out += [
        "",
        (
            "source/verify_main.py computed these flags on Della from the raw run files and sacct. "
            "This package counts them; it did not recheck the raw files."
        ),
        "",
        END,
    ]
    return "\n".join(out) + "\n"


def outputs(results_dir, report_path) -> dict[Path, str]:
    """Every generated file and its full text."""
    results_dir = Path(results_dir)
    inputs, snapshot = load_inputs(results_dir)
    tables = build(inputs, snapshot)
    files = {
        results_dir / f"{name}.csv": _csv(tables[name])
        for name in ("runs", "evals", "arms", "paired", "costs")
    }
    files[results_dir / "summary.json"] = _summary(inputs, tables)
    report_path = Path(report_path)
    text = report_path.read_text()
    if (
        text.count(BEGIN) != 1
        or text.count(END) != 1
        or text.index(BEGIN) > text.index(END)
    ):
        raise ValueError(f"{report_path}: needs one {BEGIN} ... {END} block")
    head, rest = text.split(BEGIN)
    tail = rest.split(END, 1)[1]
    files[report_path] = head + render_report(inputs, tables).rstrip("\n") + tail
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument(
        "--check", action="store_true", help="compare only; write nothing"
    )
    args = parser.parse_args(argv)
    try:
        files = outputs(args.results_dir, args.report)
    except (ValueError, OSError, KeyError) as error:
        print(f"main_dev: {error}", file=sys.stderr)
        return 1
    stale = [
        path
        for path, text in files.items()
        if not path.exists() or path.read_text() != text
    ]
    if args.check:
        for path in stale:
            print(f"main_dev: {path} differs from the generated text", file=sys.stderr)
        return 1 if stale else 0
    for path in stale:
        path.write_text(files[path])
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
