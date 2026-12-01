"""Pilot run readers, the pilot LR rule (SPAN.md section 8), and the H1 gate (section 9).

Only run_manifest.json, config.resolved.json, and metrics.jsonl of a run are read. Of the eval
records, only those with split "dev" are kept; eval_test.json and test records are never read,
so no decision here can depend on test data. The rules are pure functions of the records and
put no timestamp in their output.
"""

import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from span.training.config import PATH_FIELDS, RESOLVED_NAME
from span.training.manifest import MANIFEST_NAME
from span.training.trainer import METRICS_NAME

# On Della, slurm/env.sh exports SPAN_BASE; every SPAN file is written below this folder.
SPAN_BASE = Path("/scratch/gpfs/JORDANAT/caleb/span")
BASE_LR_GRID = (0.0003, 0.0006, 0.0012)
# An edge of the grid holding a best LR is extended by a factor of 2, at most this many times.
MAX_LR_EXTENSIONS = 2
PILOT_REFERENCE_SOURCE_TOKENS = 200_000_000
NOISE_FLOOR_UNKNOWN = "noise floor unknown"
METRIC = "dev filtered nll, final periodic eval"
COMPUTE_TOLERANCE = 0.01
GROUPED_ROLES = ("tst", "random_exact", "span_entropy", "span_shuffled")
SPAN_ROLES = ("span_entropy", "span_shuffled")
# Gate role -> arm. ntp_s0, tst, ntp_s1, and ntp_s0_floor (NTP seed 0 at the LR of ntp_s1; the
# same run as ntp_s0 when the LRs agree) come from pilot_lr, the rest from pilot_arms.
ROLE_ARMS = {
    "ntp_s0": "ntp",
    "tst": "tst",
    "ntp_s1": "ntp",
    "ntp_s0_floor": "ntp",
    "random_exact": "random_exact",
    "span_entropy": "span_entropy",
    "span_shuffled": "span_shuffled",
}
IDENTITY_KEYS = ("prepare_config_hash", "train_stream_sha256", "tokenizer_hash")
FLOOR_ROLES = ("ntp_s1", "ntp_s0_floor")


def check_out_path(path) -> Path:
    """path, unchanged. With SPAN_BASE in the environment (Della), raises ValueError unless
    path resolves strictly below SPAN_BASE."""
    path = Path(path)
    if os.environ.get("SPAN_BASE"):
        base = SPAN_BASE.resolve()
        resolved = path.resolve()
        if resolved == base or not resolved.is_relative_to(base):
            raise ValueError(f"output {path} resolves to {resolved}, not below {base}")
    return path


@dataclass(frozen=True)
class RunRecord:
    name: str
    path: str
    arm: str
    seed: int
    peak_lr: float
    status: str
    config_hash: str
    counters: dict
    data: dict
    scorer_hash: str | None
    gpu_name: str | None
    resolved_config: dict
    train_records: list[dict]
    dev_evals: list[dict]  # eval records with split "dev", in file order


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"{path.parent}: missing {path.name}")
    return json.loads(path.read_text())


def _without_paths(resolved: dict) -> dict:
    data = {k: v for k, v in resolved["data"].items() if k not in PATH_FIELDS}
    return {**resolved, "data": data}


def load_run(run_dir) -> RunRecord:
    run_dir = Path(run_dir)
    manifest = _read_json(run_dir / MANIFEST_NAME)
    resolved = _read_json(run_dir / RESOLVED_NAME)
    if _without_paths(manifest["resolved_config"]) != _without_paths(resolved):
        raise ValueError(f"{run_dir}: {MANIFEST_NAME} and {RESOLVED_NAME} disagree")
    metrics = run_dir / METRICS_NAME
    if not metrics.is_file():
        raise ValueError(f"{run_dir}: missing {METRICS_NAME}")
    records = [json.loads(line) for line in metrics.read_text().splitlines() if line]
    scorer = manifest["scorer"]
    return RunRecord(
        name=run_dir.name,
        path=str(run_dir),
        arm=resolved["arm"],
        seed=manifest["seed"],
        peak_lr=float(resolved["training"]["peak_lr"]),
        status=manifest["status"],
        config_hash=manifest["config_hash"],
        counters=manifest["counters"],
        data=manifest["data"],
        scorer_hash=None if scorer is None else scorer["scorer_hash"],
        gpu_name=manifest["hardware"]["gpu_name"],
        resolved_config=resolved,
        train_records=[r for r in records if r["kind"] == "train"],
        dev_evals=[
            r for r in records if r["kind"] == "eval" and r.get("split") == "dev"
        ],
    )


def load_runs(dirs: Iterable) -> list[RunRecord]:
    """Every run directory directly inside each of dirs (one with any run file)."""
    runs = []
    for parent in map(Path, dirs):
        if not parent.is_dir():
            raise ValueError(f"{parent} is not a directory")
        for sub in sorted(parent.iterdir()):
            names = (MANIFEST_NAME, RESOLVED_NAME, METRICS_NAME)
            if sub.is_dir() and any((sub / n).exists() for n in names):
                runs.append(load_run(sub))
    return runs


def _fractions(run: RunRecord) -> list[float]:
    return list(run.resolved_config["training"]["eval_compute_fractions"])


def _series_problem(run: RunRecord) -> str | None:
    """Why the run's dev evals are not a complete series of its eval targets, or None."""
    if run.status != "complete":
        return f"status {run.status}"
    fractions = _fractions(run)
    if not fractions or fractions[-1] != 1.0:
        return f"eval_compute_fractions {fractions} do not end at 1.0"
    if len(run.dev_evals) != len(fractions):
        return (
            f"{len(run.dev_evals)} dev evals for {len(fractions)} targets {fractions}"
        )
    for target, record in zip(fractions, run.dev_evals):
        if not record["compute_fraction"] >= target:
            return (
                f"dev eval at compute fraction {record['compute_fraction']} < {target}"
            )
    return None


def _dev_record(run: RunRecord, target: float) -> dict:
    problem = _series_problem(run)
    if problem is not None:
        raise ValueError(f"run {run.path}: {problem}")
    fractions = _fractions(run)
    if target not in fractions:
        raise ValueError(f"run {run.path}: {target} is not an eval target {fractions}")
    return run.dev_evals[fractions.index(target)]


def dev_nll_at(run: RunRecord, target: float) -> float:
    """Dev filtered-stream nll of the eval for one eval_compute_fractions target."""
    return float(_dev_record(run, target)["filtered"]["nll"])


def final_dev_nll(run: RunRecord) -> float:
    """Dev filtered-stream nll of the final periodic eval (target 1.0)."""
    return dev_nll_at(run, 1.0)


def _argmin(values: Mapping[float, float]) -> float:
    """Key of the smallest value; ties take the smaller key."""
    return min(sorted(values), key=lambda lr: values[lr])


def lr_grid(runs: Sequence[RunRecord]) -> list[float]:
    """The pilot LR grid: BASE_LR_GRID and the peak_lr of every ntp or tst seed 0 run.

    A peak_lr outside the base grid must be an edge extension: the lower edge divided by 2**k
    or the upper edge times 2**k, with k = 1, 2, ... and no step left out. More than
    MAX_LR_EXTENSIONS extensions, or any other peak_lr, raises ValueError.
    """
    low, high = BASE_LR_GRID[0], BASE_LR_GRID[-1]
    ladder = [
        *(low / 2**k for k in range(MAX_LR_EXTENSIONS, 0, -1)),
        *BASE_LR_GRID,
        *(high * 2**k for k in range(1, MAX_LR_EXTENSIONS + 1)),
    ]
    found = {run.peak_lr for run in runs if run.arm in ("ntp", "tst") and run.seed == 0}
    for lr in sorted(found):
        if lr not in ladder:
            raise ValueError(
                f"ntp or tst seed 0 run at peak_lr {lr}, which is not on the pilot LR "
                f"grid {BASE_LR_GRID} or an edge extension (factor 2, at most "
                f"{MAX_LR_EXTENSIONS}): {ladder}"
            )
    grid = sorted(found | set(BASE_LR_GRID))
    if grid != ladder[ladder.index(grid[0]) : ladder.index(grid[-1]) + 1]:
        raise ValueError(
            f"pilot LR grid {grid} leaves out an extension step of {ladder}"
        )
    if len(grid) - len(BASE_LR_GRID) > MAX_LR_EXTENSIONS:
        raise ValueError(
            f"pilot LR grid {grid} has more than {MAX_LR_EXTENSIONS} edge extensions"
        )
    return grid


def select_lr(runs: Sequence[RunRecord]) -> dict:
    """The SPAN.md section 8 decision from ntp and tst seed 0 runs at each grid LR.

    The grid is lr_grid(runs). While the best LR of ntp or tst is at an edge of the grid and
    fewer than MAX_LR_EXTENSIONS extensions exist, no decision is made: ValueError names the
    LRs to run next. Noise floor: the largest |nll(ntp seed 0) - nll(ntp seed 1)| over grid
    LRs with both seeds; with none, "noise floor unknown" and strict best (delta 0). Missing,
    incomplete, or duplicate inputs raise ValueError naming the run.
    """
    grid = lr_grid(runs)
    chosen: dict[tuple[str, int, float], RunRecord] = {}
    for run in runs:
        if run.arm not in ("ntp", "tst") or run.peak_lr not in grid:
            continue
        if run.seed == 0 or (run.arm == "ntp" and run.seed == 1):
            key = (run.arm, run.seed, run.peak_lr)
            if key in chosen:
                raise ValueError(
                    f"duplicate runs for {run.arm} seed {run.seed} peak_lr {run.peak_lr}: "
                    f"{chosen[key].path} and {run.path}"
                )
            chosen[key] = run
    for arm in ("ntp", "tst"):
        for lr in grid:
            if (arm, 0, lr) not in chosen:
                raise ValueError(f"missing run: {arm} seed 0 peak_lr {lr}")
    nll = {key: final_dev_nll(run) for key, run in chosen.items()}
    curves = {arm: {lr: nll[(arm, 0, lr)] for lr in grid} for arm in ("ntp", "tst")}
    best = {arm: _argmin(curves[arm]) for arm in curves}
    extensions = len(grid) - len(BASE_LR_GRID)
    edges = sorted({best["ntp"], best["tst"]} & {grid[0], grid[-1]})
    if edges and extensions < MAX_LR_EXTENSIONS:
        nxt = [lr / 2 if lr == grid[0] else lr * 2 for lr in edges]
        raise ValueError(
            f"best LR at the grid edge {edges} (ntp {best['ntp']}, tst {best['tst']}) "
            f"after {extensions} of {MAX_LR_EXTENSIONS} extensions: run ntp and tst seed 0 "
            f"at peak_lr {nxt} first (SPAN.md section 8)"
        )
    trace = [
        (
            f"inputs: {METRIC} of ntp and tst, seed 0, at peak_lr {grid} "
            f"(base grid {list(BASE_LR_GRID)}, {extensions} edge extensions)"
        ),
        (
            f"best: ntp {best['ntp']} (nll {curves['ntp'][best['ntp']]}), "
            f"tst {best['tst']} (nll {curves['tst'][best['tst']]}); ties take the smaller LR"
        ),
    ]
    if edges:
        trace.append(
            f"best LR at the grid edge {edges} after the maximum {MAX_LR_EXTENSIONS} "
            "extensions; the rule selects on the full grid"
        )

    pairs = []
    for lr in grid:
        if ("ntp", 1, lr) in chosen:
            a, b = nll[("ntp", 0, lr)], nll[("ntp", 1, lr)]
            pairs.append(
                {
                    "peak_lr": lr,
                    "nll_seed0": a,
                    "nll_seed1": b,
                    "abs_diff": abs(a - b),
                    "runs": [chosen[("ntp", 0, lr)].path, chosen[("ntp", 1, lr)].path],
                }
            )
    if pairs:
        delta = max(p["abs_diff"] for p in pairs)
        floor = {"status": "measured", "value": delta, "pairs": pairs}
        trace.append(
            f"noise floor measured: delta = max |nll seed 0 - nll seed 1| = {delta} "
            f"at peak_lr {[p['peak_lr'] for p in pairs]}"
        )
    else:
        delta = 0.0
        floor = {"status": NOISE_FLOOR_UNKNOWN, "value": None, "pairs": []}
        trace.append(
            f"{NOISE_FLOOR_UNKNOWN}: no ntp seed 1 run at a grid LR; strict best (delta 0)"
        )

    candidates = []
    for lr in grid:
        gap_ntp = curves["ntp"][lr] - curves["ntp"][best["ntp"]]
        gap_tst = curves["tst"][lr] - curves["tst"][best["tst"]]
        if gap_ntp <= delta and gap_tst <= delta:
            candidates.append({"peak_lr": lr, "gap_ntp": gap_ntp, "gap_tst": gap_tst})
    trace.append(
        f"candidates (both gaps <= delta {delta}): {[c['peak_lr'] for c in candidates]}"
    )
    if best["ntp"] == best["tst"]:
        decision = {"mode": "shared", "ntp_lr": best["ntp"], "grouped_lr": best["ntp"]}
        trace.append(f"shared: {best['ntp']} is best for both")
    elif candidates:
        pick = min(
            candidates, key=lambda c: (max(c["gap_ntp"], c["gap_tst"]), c["peak_lr"])
        )
        lr = pick["peak_lr"]
        decision = {"mode": "shared", "ntp_lr": lr, "grouped_lr": lr}
        trace.append(
            f"shared: {lr} has the smallest max gap among candidates (ties: smaller LR)"
        )
    else:
        decision = {"mode": "split", "ntp_lr": best["ntp"], "grouped_lr": best["tst"]}
        trace.append(
            f"split: no candidate; ntp uses {best['ntp']}, grouped arms use {best['tst']}"
        )

    inputs = []
    for (arm, seed, lr), run in sorted(chosen.items()):
        record = run.dev_evals[-1]
        inputs.append(
            {
                "run": run.path,
                "arm": arm,
                "seed": seed,
                "peak_lr": lr,
                "nll": nll[(arm, seed, lr)],
                "step": record["step"],
                "compute_fraction": record["compute_fraction"],
                "config_hash": run.config_hash,
            }
        )
    return {
        "metric": METRIC,
        "grid": grid,
        "inputs": inputs,
        "noise_floor": floor,
        "best": best,
        "candidates": candidates,
        "rule_trace": trace,
        "decision": decision,
    }


def gate_runs(
    lr_runs: Sequence[RunRecord], arm_runs: Sequence[RunRecord], decision: Mapping
) -> dict[str, RunRecord]:
    """Gate role -> run: from the pilot_lr runs, ntp_s0 and tst at the decision LRs and, when
    an NTP seed 1 run exists, ntp_s1 and ntp_s0_floor (NTP seed 0 at the LR of ntp_s1); from
    the pilot_arms runs, random_exact, span_entropy, and span_shuffled, each of which must be
    at grouped_lr. Raises ValueError for a missing, extra, or duplicate run.
    """
    ntp_lr, grouped_lr = float(decision["ntp_lr"]), float(decision["grouped_lr"])

    def lr_of(arm: str) -> float:
        return ntp_lr if arm == "ntp" else grouped_lr

    roles: dict[str, RunRecord] = {}

    def put(role: str, run: RunRecord) -> None:
        if role in roles:
            raise ValueError(
                f"duplicate {role} runs: {roles[role].path} and {run.path}"
            )
        roles[role] = run

    for run in lr_runs:
        if (
            run.seed == 0
            and run.arm in ("ntp", "tst")
            and run.peak_lr == lr_of(run.arm)
        ):
            put("ntp_s0" if run.arm == "ntp" else "tst", run)
        elif run.arm == "ntp" and run.seed == 1:
            put("ntp_s1", run)
    if "ntp_s1" in roles:
        floor_lr = roles["ntp_s1"].peak_lr
        for run in lr_runs:
            if run.arm == "ntp" and run.seed == 0 and run.peak_lr == floor_lr:
                put("ntp_s0_floor", run)
        if "ntp_s0_floor" not in roles:
            raise ValueError(
                f"missing gate run ntp_s0_floor (ntp seed 0 at {floor_lr}, the LR of "
                f"{roles['ntp_s1'].path})"
            )
    for run in arm_runs:
        if run.arm not in SPAN_ROLES + ("random_exact",) or run.seed != 0:
            raise ValueError(
                f"run {run.path}: {run.arm} seed {run.seed} is not a pilot_arms gate run"
            )
        if run.peak_lr != grouped_lr:
            raise ValueError(
                f"run {run.path}: peak_lr {run.peak_lr}, the decision gives {grouped_lr}"
            )
        put(run.arm, run)
    for role, arm in ROLE_ARMS.items():
        if role not in roles and role not in FLOOR_ROLES:
            raise ValueError(f"missing gate run {role} ({arm} at {lr_of(arm)})")
    return roles


def _finite(value) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _check_h1(runs: Mapping[str, RunRecord]) -> dict:
    roles = [r for r in ("ntp_s0", "tst", *FLOOR_ROLES) if r in runs]
    problems = {r: _series_problem(runs[r]) for r in roles if _series_problem(runs[r])}
    if problems:
        return {"pass": False, "values": {"errors": problems}, "threshold": None}
    ntp, tst = final_dev_nll(runs["ntp_s0"]), final_dev_nll(runs["tst"])
    values = {"nll_ntp_s0": ntp, "nll_tst": tst, "ntp_minus_tst": ntp - tst}
    if "ntp_s1" not in runs:
        threshold = {"noise_floor": None, "status": NOISE_FLOOR_UNKNOWN}
        return {"pass": False, "values": values, "threshold": threshold}
    s0, s1 = final_dev_nll(runs["ntp_s0_floor"]), final_dev_nll(runs["ntp_s1"])
    delta = abs(s0 - s1)
    values |= {"nll_ntp_s0_floor": s0, "nll_ntp_s1": s1}
    threshold = {
        "noise_floor": delta,
        "noise_floor_lr": runs["ntp_s1"].peak_lr,
        "status": "measured",
        "rule": "ntp_minus_tst > noise_floor = |nll_ntp_s0_floor - nll_ntp_s1|",
    }
    return {"pass": ntp - tst > delta, "values": values, "threshold": threshold}


def _check_finite(runs: Mapping[str, RunRecord]) -> dict:
    failures = []
    for role, run in runs.items():
        if run.status != "complete":
            failures.append(f"{role}: status {run.status}")
        if not run.train_records:
            failures.append(f"{role}: no train records")
        for record in run.train_records:
            for key in ("loss", "grad_norm"):
                if not _finite(record.get(key)):
                    failures.append(
                        f"{role}: step {record.get('step')} {key} {record.get(key)}"
                    )
        for record in run.dev_evals:
            for stream in ("filtered", "unfiltered"):
                value = record.get(stream, {}).get("nll")
                if not _finite(value):
                    failures.append(
                        f"{role}: dev eval step {record.get('step')} {stream} nll {value}"
                    )
    return {
        "pass": not failures,
        "values": {"failures": failures},
        "threshold": "every train loss, grad_norm, and dev nll finite; status complete",
    }


def _check_recovery(runs: Mapping[str, RunRecord], margin: float) -> dict:
    ntp = runs["ntp_s0"]
    arms, passed = {}, True
    for role in GROUPED_ROLES:
        run = runs[role]
        grouped = run.resolved_config["span"]["grouped_compute_fraction"]
        entry: dict = {"grouped_compute_fraction": grouped}
        targets = [f for f in _fractions(run) if f >= grouped]
        problem = _series_problem(run) or _series_problem(ntp)
        if problem is None and not targets:
            problem = f"no eval target >= {grouped}"
        if problem is None:
            target = targets[0]
            entry["target"] = target
            if target not in _fractions(ntp):
                problem = f"ntp_s0 has no eval at target {target}"
        if problem is None:
            record = _dev_record(run, target)
            phases = {r["step"]: r["phase"] for r in run.train_records}
            if phases.get(record["step"]) != "singleton":
                problem = (
                    f"eval at target {target} follows step {record['step']} with phase "
                    f"{phases.get(record['step'])}, not singleton"
                )
        if problem is None:
            nll_arm, nll_ntp = dev_nll_at(run, target), dev_nll_at(ntp, target)
            value = nll_arm - nll_ntp
            entry |= {"nll_arm": nll_arm, "nll_ntp_s0": nll_ntp, "value": value}
            entry["pass"] = value <= margin
        else:
            entry |= {"error": problem, "pass": False}
        passed &= entry["pass"]
        arms[role] = entry
    return {
        "pass": passed,
        "values": arms,
        "threshold": {
            "recovery_margin": margin,
            "rule": "nll_arm - nll_ntp_s0 <= margin",
        },
    }


def _check_accounting(runs: Mapping[str, RunRecord]) -> dict:
    failures = []
    reference = runs["ntp_s0"].counters.get("compute_flops")
    ratios = {}
    for role, run in runs.items():
        c = run.counters
        flops = c.get("compute_flops")
        if not _finite(reference) or reference <= 0 or not _finite(flops):
            failures.append(f"{role}: compute_flops {flops} (ntp_s0 {reference})")
        else:
            ratios[role] = flops / reference
            if abs(ratios[role] - 1) > COMPUTE_TOLERANCE:
                failures.append(f"{role}: compute_flops ratio {ratios[role]} to ntp_s0")
        tokens = run.resolved_config["training"]["reference_source_tokens"]
        if tokens != PILOT_REFERENCE_SOURCE_TOKENS:
            failures.append(f"{role}: reference_source_tokens {tokens}")
        if c.get("padding_positions") != 0:
            failures.append(f"{role}: padding_positions {c.get('padding_positions')}")
        if c.get("target_tokens") is None or c.get("target_tokens") != c.get(
            "source_tokens"
        ):
            failures.append(
                f"{role}: target_tokens {c.get('target_tokens')} != source_tokens "
                f"{c.get('source_tokens')}"
            )
        steps = c.get("grouped_optimizer_steps")
        grouped = run.arm != "ntp"
        if not isinstance(steps, int) or (steps > 0) != grouped:
            failures.append(
                f"{role}: grouped_optimizer_steps {steps} for arm {run.arm}"
            )
    for key in IDENTITY_KEYS:
        values = {run.data.get(key) for run in runs.values()}
        if len(values) != 1 or None in values:
            failures.append(
                f"data {key} differs across runs: {sorted(map(str, values))}"
            )
    gpus = {run.gpu_name for run in runs.values()}
    if len(gpus) != 1 or None in gpus:
        failures.append(
            f"gpu_name differs across runs or is missing: {sorted(map(str, gpus))}"
        )
    scorers = {runs[role].scorer_hash for role in SPAN_ROLES}
    if len(scorers) != 1 or None in scorers:
        failures.append(
            f"scorer_hash differs across score arms: {sorted(map(str, scorers))}"
        )
    return {
        "pass": not failures,
        "values": {"compute_ratio_to_ntp_s0": ratios, "failures": failures},
        "threshold": {
            "compute_tolerance": COMPUTE_TOLERANCE,
            "reference_source_tokens": PILOT_REFERENCE_SOURCE_TOKENS,
        },
    }


def _check_partition(
    runs: Mapping[str, RunRecord], report: Mapping | None, sha256: str | None
) -> dict:
    if report is None:
        return {
            "pass": False,
            "values": {"error": "partition_diagnostics_train.json is missing"},
            "threshold": None,
        }
    values: dict = {
        "report_sha256": sha256,
        "num_blocks": report.get("num_blocks"),
        "split": report.get("split"),
    }
    passed = report.get("split") == "train"
    for role in SPAN_ROLES:
        run = runs[role]
        span = run.resolved_config["span"]
        T = run.resolved_config["training"]["source_block_size"]
        rule = span["threshold"]
        gain = span["feedback_gain"] if rule == "feedback" else None
        failures = []
        if report.get("scorer_hash") != run.scorer_hash:
            failures.append(
                f"scorer_hash {report.get('scorer_hash')} != run {run.scorer_hash}"
            )
        entries = [
            e
            for e in report.get("runs", [])
            if e.get("rule") == rule and e.get("gain") == gain
        ]
        if len(entries) != 1:
            failures.append(
                f"{len(entries)} report entries for rule {rule} gain {gain}"
            )
        else:
            diag = entries[0]["diagnostics"]
            expected = {
                "K": T // span["mean_group_size"],
                "T": T,
                "smax": span["max_group_size"],
            }
            for key, want in expected.items():
                if diag.get(key) != want:
                    failures.append(f"diagnostics {key} {diag.get(key)} != {want}")
            if entries[0].get("gate", {}).get("pass") is not True:
                failures.append(
                    f"report gate pass {entries[0].get('gate', {}).get('pass')}"
                )
        values[role] = {"rule": rule, "gain": gain, "failures": failures}
        passed &= not failures
    return {
        "pass": passed,
        "values": values,
        "threshold": "train report with the run's scorer, rule, gain, K, T, smax; gate pass",
    }


def gate(
    runs: Mapping[str, RunRecord],
    decision: Mapping,
    partition_report: Mapping | None,
    recovery_margin: float,
    *,
    partition_report_sha256: str | None = None,
) -> dict:
    """H1 gate and pilot checks (SPAN.md section 9 run plan) on the roles of gate_runs.

    decision is the "decision" object of lr_decision.json. Each check is
    {"pass", "values", "threshold"}; a value that cannot be computed makes its check FAIL.
    """
    for role, arm in ROLE_ARMS.items():
        if role in runs and runs[role].arm != arm:
            raise ValueError(f"role {role} needs arm {arm}, got {runs[role].arm}")
    checks = {
        "h1": _check_h1(runs),
        "finite": _check_finite(runs),
        "recovery": _check_recovery(runs, recovery_margin),
        "accounting": _check_accounting(runs),
        "partition_diagnostics": _check_partition(
            runs, partition_report, partition_report_sha256
        ),
    }
    return {
        "checks": checks,
        "pass": all(c["pass"] for c in checks.values()),
        "decision": dict(decision),
        "recovery_margin": recovery_margin,
    }
