"""Plan or submit the runs of a run table (SPAN.md section 9 run plan) through slurm/train.sbatch.

    run_matrix.py TABLE [--runs-root DIR] [--data-root DIR] (--dry-run | --submit)
        [--after-ok JOBID ...] [--local]

TABLE (YAML) has the keys phase, bos_id, scorer_identity (score arms only), lr_decision (path
of lr_decision.json relative to the runs root, or null), set (overrides of every run), and runs:
each run has name, config (relative to the repository), seed, and either set
{training.peak_lr: X} or peak_lr: from_decision (ntp_lr for arm ntp, grouped_lr otherwise).
The run directory is RUNS_ROOT/<phase>/<name>; the runs root must be below SPAN_BASE.

--dry-run prints each run's status (new, resume, complete-skip, active-skip), config hash
(the hash scripts/train.py computes), and sbatch command, or with --local the scripts/train.py
command; it writes nothing. --submit runs sbatch from the repository root for every run that is
not complete and has no queued or running job, and appends each job id to
RUNS_ROOT/<phase>/ledger.json right after its sbatch. --submit needs the runs root and data
root to be $SPAN_RUNS and $SPAN_DATA_ROOT, the roots slurm/train.sbatch uses. A run directory
whose config hash differs from the planned hash stops the whole table before any sbatch.
"""

import argparse
import json
import math
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from span.analysis.pilot import SPAN_BASE
from span.data.pipeline import SCORE_INDEX_FILE, data_identity
from span.training.config import (
    RESOLVED_NAME,
    SCORE_ARMS,
    config_hash,
    load_config,
    overrides_from_items,
    parse_set_item,
    score_signal,
)
from span.training.manifest import MANIFEST_NAME, now, write_json_atomic
from span.training.trainer import CHECKPOINT_NAME

REPO = Path(__file__).resolve().parents[1]
TRAIN_SBATCH = "slurm/train.sbatch"
LEDGER_NAME = "ledger.json"
FROM_DECISION = "from_decision"
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
JOB_ID = re.compile(r"[0-9]+")
TABLE_KEYS = {"phase", "bos_id", "scorer_identity", "lr_decision", "set", "runs"}
RUN_KEYS = {"name", "config", "seed", "set", "peak_lr"}
# Keys the table sets through its own fields, or that must come from the job script.
OWNED_KEYS = (
    "arm",
    "seed",
    "data",
    "data.root",
    "data.bos_id",
    "data.scorer_identity",
)


@dataclass(frozen=True)
class PlannedRun:
    name: str
    arm: str
    seed: int
    out_dir: Path
    data_root: Path
    overrides: list[str]  # KEY=VALUE items after --set, without data.root
    peak_lr: float
    config_hash: str
    sbatch_argv: list[str]
    train_argv: list[
        str
    ]  # scripts/train.py arguments with data.root, without --allow-local


def format_decimal(x: float) -> str:
    """x as a plain decimal without an exponent, such that float(text) == x."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"not a finite number: {x}")
    text = np.format_float_positional(x, trim="0")
    if float(text) != x or "e" in text.lower():
        raise ValueError(f"{x} has no plain decimal text that reads back equal")
    return text


def _render(key: str, value) -> str:
    """--set value text that train.py's YAML parse reads back as value."""
    if isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, float):
        text = format_decimal(value)
    elif isinstance(value, str):
        text = value
    else:
        raise ValueError(f"set {key}: unsupported value {value!r}")  # noqa: TRY004
    if parse_set_item(f"{key}={text}")[1] != value:
        raise ValueError(f"set {key}: {value!r} does not read back from {text!r}")
    return text


def _check_name(value, what: str) -> str:
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise ValueError(f"{what}: {value!r} does not match {NAME.pattern}")
    return value


def _below(path: Path, parent: Path, what: str) -> Path:
    """path resolved (symlinks of the existing prefix followed); it must be strictly below
    parent (already resolved)."""
    resolved = path.resolve()
    if resolved == parent or not resolved.is_relative_to(parent):
        raise ValueError(f"{what} {path} resolves to {resolved}, not below {parent}")
    return resolved


def _set_items(where: str, items) -> dict:
    if items is None:
        return {}
    if not isinstance(items, dict):
        raise ValueError(f"{where}: must be a mapping of KEY: VALUE")  # noqa: TRY004
    for key in items:
        if not isinstance(key, str) or not key:
            raise ValueError(f"{where}: bad key {key!r}")
        for owned in OWNED_KEYS:
            if key == owned or key.startswith(owned + "."):
                raise ValueError(
                    f"{where}: key {key} sets {owned}, which the table owns"
                )
    return items


def _load_decision(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(
            f"lr_decision: {path} does not exist; run scripts/select_lr.py"
        )
    decision = json.loads(path.read_text()).get("decision")
    if not isinstance(decision, dict):
        raise ValueError(f"lr_decision: {path} has no decision")  # noqa: TRY004
    for key in ("ntp_lr", "grouped_lr"):
        value = decision.get(key)
        if not isinstance(value, float) or not value > 0:
            raise ValueError(f"lr_decision: {path} decision.{key} = {value!r}")
    return decision


def _read_table(path: Path) -> dict:
    table = yaml.safe_load(Path(path).read_text())
    if not isinstance(table, dict):
        raise ValueError(f"{path}: top level must be a mapping")  # noqa: TRY004
    for key in table:
        if key not in TABLE_KEYS:
            raise ValueError(f"{path}: unknown key {key}")
    for key in ("phase", "bos_id", "runs"):
        if key not in table:
            raise ValueError(f"{path}: {key} is required")
    _check_name(table["phase"], "phase")
    if not isinstance(table["bos_id"], int) or isinstance(table["bos_id"], bool):
        raise ValueError(f"{path}: bos_id must be an int")  # noqa: TRY004
    runs = table["runs"]
    if not isinstance(runs, list) or not runs:
        raise ValueError(f"{path}: runs must be a non-empty list")
    names = set()
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError(f"{path}: each run must be a mapping")  # noqa: TRY004
        for key in run:
            if key not in RUN_KEYS:
                raise ValueError(f"{path}: unknown run key {key}")
        name = _check_name(run.get("name"), "run name")
        if name in names:
            raise ValueError(f"{path}: duplicate run name {name}")
        names.add(name)
    return table


def plan(table_path, runs_root, data_root, base=None) -> list[PlannedRun]:
    """Resolve every run of the table; reads the table, configs, decision, and data identity,
    and writes nothing. base defaults to SPAN_BASE."""
    table = _read_table(Path(table_path))
    phase = table["phase"]
    base = Path(SPAN_BASE if base is None else base).resolve()
    runs_root = _below(Path(runs_root), base, "runs root")
    phase_dir = _below(runs_root / phase, runs_root, "phase directory")
    data_root = Path(data_root).resolve()
    common = _set_items("set", table.get("set"))
    if "training.peak_lr" in common:
        raise ValueError("set: training.peak_lr is set per run")

    decision = None
    if table.get("lr_decision") is not None:
        rel = table["lr_decision"]
        if not isinstance(rel, str) or Path(rel).is_absolute():
            raise ValueError(f"lr_decision: {rel!r} must be relative to the runs root")
        decision = _load_decision(_below(runs_root / rel, runs_root, "lr_decision"))

    planned = []
    for run in table["runs"]:
        name = run["name"]
        where = f"run {name}"
        config = run.get("config")
        if not isinstance(config, str) or Path(config).is_absolute():
            raise ValueError(
                f"{where}: config must be a path relative to the repository"
            )
        config_path = REPO / config
        if not config_path.is_file() or not config_path.resolve().is_relative_to(
            REPO.resolve()
        ):
            raise ValueError(f"{where}: config {config} is not a file in {REPO}")
        seed = run.get("seed")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"{where}: seed must be an int >= 0")
        own = dict(_set_items(f"{where} set", run.get("set")))
        for key in own:
            if key in common:
                raise ValueError(f"{where}: set {key} repeats the table set")
        arm = yaml.safe_load(config_path.read_text()).get("arm")
        if "peak_lr" in run:
            if run["peak_lr"] != FROM_DECISION:
                raise ValueError(f"{where}: peak_lr must be {FROM_DECISION}")
            if "training.peak_lr" in own:
                raise ValueError(
                    f"{where}: peak_lr and set training.peak_lr both given"
                )
            if decision is None:
                raise ValueError(f"{where}: peak_lr {FROM_DECISION} needs lr_decision")
            peak_lr = decision["ntp_lr" if arm == "ntp" else "grouped_lr"]
        elif "training.peak_lr" in own:
            peak_lr = own.pop("training.peak_lr")
        else:
            raise ValueError(f"{where}: give peak_lr or set training.peak_lr")
        items = {"seed": seed, "training.peak_lr": peak_lr, **common, **own}
        items["data.bos_id"] = table["bos_id"]
        if arm in SCORE_ARMS:
            pin = table.get("scorer_identity")
            if not isinstance(pin, str):
                raise ValueError(f"{where}: arm {arm} needs scorer_identity")
            items["data.scorer_identity"] = pin
        overrides = [f"{key}={_render(key, value)}" for key, value in items.items()]

        out_dir = _below(phase_dir / name, phase_dir, "run directory")
        parsed = [parse_set_item(f"data.root={data_root}")]
        parsed += [parse_set_item(item) for item in overrides]
        cfg = load_config(config_path, overrides_from_items(parsed))
        if cfg.arm in SCORE_ARMS:  # load_config requires scorer_identity for these
            index = json.loads((data_root / SCORE_INDEX_FILE).read_text())
            if index["scorer_hash"] != cfg.data.scorer_identity:
                raise ValueError(
                    f"{where}: scorer_identity {cfg.data.scorer_identity} differs from the "
                    f"data root's scorer_hash {index['scorer_hash']}"
                )
        identity = data_identity(
            data_root, cfg.data.stream, score_signal(cfg), cfg.data.hist_pool_path
        )
        sets = [arg for item in overrides for arg in ("--set", item)]
        planned.append(
            PlannedRun(
                name=name,
                arm=cfg.arm,
                seed=cfg.seed,
                out_dir=out_dir,
                data_root=data_root,
                overrides=overrides,
                peak_lr=cfg.training.peak_lr,
                config_hash=config_hash(cfg, identity),
                sbatch_argv=[
                    "sbatch",
                    "--parsable",
                    f"--job-name=span-{phase}-{name}",
                    TRAIN_SBATCH,
                    config,
                    f"{phase}/{name}",
                    *sets,
                ],
                train_argv=[
                    "--config",
                    str(config_path),
                    "--out",
                    str(out_dir),
                    "--set",
                    f"data.root={data_root}",
                    *sets,
                ],
            )
        )
    return planned


def _dir_hash(out_dir: Path, data_root: Path) -> str | None:
    """Config hash recorded in out_dir: the manifest's, else that of config.resolved.json."""
    manifest = out_dir / MANIFEST_NAME
    if manifest.exists():
        return json.loads(manifest.read_text())["config_hash"]
    resolved = out_dir / RESOLVED_NAME
    if resolved.exists():
        cfg = load_config(resolved, {"data": {"root": str(data_root)}})
        identity = data_identity(
            data_root, cfg.data.stream, score_signal(cfg), cfg.data.hist_pool_path
        )
        return config_hash(cfg, identity)
    return None


def read_ledger(phase_dir: Path) -> list[dict]:
    path = phase_dir / LEDGER_NAME
    if not path.exists():
        return []
    entries = json.loads(path.read_text())
    if not isinstance(entries, list) or not all(
        isinstance(e, dict) and {"name", "job_id", "config_hash"} <= set(e)
        for e in entries
    ):
        raise ValueError(f"{path}: not a list of ledger entries")
    return entries


def queued_job_ids() -> set[str]:
    """Ids of this user's queued and running jobs; raises if squeue does not answer."""
    command = ["squeue", "--noheader", "--format=%i", "--me"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as error:
        raise RuntimeError(f"squeue is not available: {error}") from error
    if result.returncode != 0:
        raise RuntimeError(
            f"squeue failed ({result.returncode}): {result.stderr.strip()}"
        )
    return {line.strip() for line in result.stdout.splitlines() if line.strip()}


def run_statuses(runs: list[PlannedRun], squeue_ids: set[str] | None) -> dict[str, str]:
    """new, resume, complete-skip, or active-skip per run name.

    Raises for a run directory or active ledger job whose config hash differs from the plan.
    squeue_ids may be None only when the ledger has no entry.
    """
    if not runs:
        return {}
    phase_dir = runs[0].out_dir.parent
    latest = {entry["name"]: entry for entry in read_ledger(phase_dir)}
    if latest and squeue_ids is None:
        raise RuntimeError("the ledger has jobs but squeue gave no answer")
    statuses = {}
    for run in runs:
        recorded = _dir_hash(run.out_dir, run.data_root)
        if recorded is not None and recorded != run.config_hash:
            raise ValueError(
                f"run {run.name}: {run.out_dir} has config hash {recorded}, the plan has "
                f"{run.config_hash}"
            )
        entry = latest.get(run.name)
        active = entry is not None and entry["job_id"] in squeue_ids
        if active and entry["config_hash"] != run.config_hash:
            raise ValueError(
                f"run {run.name}: active job {entry['job_id']} has config hash "
                f"{entry['config_hash']}, the plan has {run.config_hash}"
            )
        manifest = run.out_dir / MANIFEST_NAME
        if (
            manifest.exists()
            and json.loads(manifest.read_text())["status"] == "complete"
        ):
            statuses[run.name] = "complete-skip"
        elif active:
            statuses[run.name] = "active-skip"
        elif (run.out_dir / CHECKPOINT_NAME).exists():
            statuses[run.name] = "resume"
        else:
            statuses[run.name] = "new"
    return statuses


def _submit(runs, statuses, after_ok: list[str]) -> int:
    phase_dir = runs[0].out_dir.parent
    dependency = "afterok:" + ":".join(after_ok) if after_ok else None
    entries = read_ledger(phase_dir)
    for run in runs:
        if statuses[run.name] not in ("new", "resume"):
            continue
        argv = list(run.sbatch_argv)
        if dependency:
            argv.insert(3, f"--dependency={dependency}")
        result = subprocess.run(
            argv, cwd=REPO, capture_output=True, text=True, check=False
        )
        job_id = result.stdout.strip().split(";")[0]
        if result.returncode != 0 or not JOB_ID.fullmatch(job_id):
            print(
                f"run_matrix: sbatch for {run.name} failed ({result.returncode}): "
                f"{result.stderr.strip() or result.stdout.strip()}",
                file=sys.stderr,
            )
            return 1
        entries.append(
            {
                "name": run.name,
                "job_id": job_id,
                "config_hash": run.config_hash,
                "argv": argv,
                "submitted": now(),
                "dependency": dependency,
            }
        )
        phase_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(phase_dir / LEDGER_NAME, entries)
        print(f"{run.name} job={job_id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("table", type=Path)
    parser.add_argument("--runs-root", type=Path, help="default $SPAN_RUNS")
    parser.add_argument("--data-root", type=Path, help="default $SPAN_DATA_ROOT")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--submit", action="store_true")
    parser.add_argument("--after-ok", nargs="+", default=[], metavar="JOBID")
    parser.add_argument(
        "--local", action="store_true", help="print scripts/train.py commands (dry run)"
    )
    args = parser.parse_args(argv)
    if args.local and not args.dry_run:
        parser.error("--local needs --dry-run")
    for job in args.after_ok:
        if not JOB_ID.fullmatch(job):
            parser.error(f"--after-ok: {job!r} is not a job id")
    runs_root = args.runs_root or os.environ.get("SPAN_RUNS")
    data_root = args.data_root or os.environ.get("SPAN_DATA_ROOT")
    if not runs_root or not data_root:
        parser.error(
            "give --runs-root and --data-root, or set SPAN_RUNS and SPAN_DATA_ROOT"
        )
    try:
        if args.submit:
            # train.sbatch writes below $SPAN_RUNS and reads $SPAN_DATA_ROOT, so the planned
            # config hashes in the ledger hold only for these roots.
            roots = (("runs root", runs_root, "SPAN_RUNS"),)
            roots += (("data root", data_root, "SPAN_DATA_ROOT"),)
            for what, given, var in roots:
                env = os.environ.get(var)
                if not env or Path(given).resolve() != Path(env).resolve():
                    raise ValueError(
                        f"--submit needs the {what} to be ${var}={env}, the folder "
                        f"train.sbatch uses; got {given}"
                    )
        runs = plan(args.table, runs_root, data_root)
        entries = read_ledger(runs[0].out_dir.parent)
        statuses = run_statuses(runs, queued_job_ids() if entries else None)
    except (ValueError, RuntimeError, OSError) as error:
        print(f"run_matrix: {error}", file=sys.stderr)
        return 1
    if args.submit:
        return _submit(runs, statuses, args.after_ok)
    for run in runs:
        print(
            f"{run.name} out={run.out_dir} status={statuses[run.name]} "
            f"config_hash={run.config_hash}"
        )
        if args.local:
            command = [sys.executable, str(REPO / "scripts/train.py")]
            command += [*run.train_argv, "--allow-local"]
        else:
            command = list(run.sbatch_argv)
            if args.after_ok:
                command.insert(3, "--dependency=afterok:" + ":".join(args.after_ok))
        print("  " + shlex.join(command))
    return 0


if __name__ == "__main__":
    sys.exit(main())
