"""Run manifest (SPAN.md section 12): out_dir/run_manifest.json, rewritten by each job.

Every value is read from the run (config, data identity, checkpoint, counters, environment);
none is chosen by hand. Jobs are merged by Slurm job id, so a requeued job updates its own
entry; local runs (no SLURM_JOB_ID) share the entry with id null.
"""

import dataclasses
import json
import os
import re
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow
import tokenizers
import torch

from span.data.manifests import sha256_file
from span.training.config import RunConfig
from span.training.trainer import CHECKPOINT_NAME, METRICS_NAME

MANIFEST_NAME = "run_manifest.json"
SCHEMA_VERSION = 1
STATUSES = ("complete", "incomplete")
DATA_KEYS = (
    "prepare_config_hash",
    "revision",
    "dataset_files_digest",
    "train_stream_file",
    "train_stream_sha256",
    "tokenizer_hash",
)
SCORER_KEYS = (
    "scorer_hash",
    "normalizer_hash",
    "quantile_table_sha256",
    "score_cache_index_sha256",
)
_REPO = Path(__file__).resolve().parents[2]  # holds scripts/train.py
GIT_COMMIT_ENV = "SPAN_GIT_COMMIT"
_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def login_guard(script: str, job_script: str) -> str | None:
    """The reason this process may not run training or evaluation here, or None.

    sbatch and srun set SLURM_JOB_ID and SLURMD_NODENAME on the compute node. An salloc shell
    sets only SLURM_JOB_ID and can run on the login node, so both are required.
    """
    if not os.environ.get("SLURM_JOB_ID"):
        missing = "SLURM_JOB_ID is not set"
    elif not os.environ.get("SLURMD_NODENAME"):
        missing = (
            "SLURM_JOB_ID is set but SLURMD_NODENAME is not (an salloc shell, which can be "
            "on a login node)"
        )
    else:
        return None
    return (
        f"{script}: {missing}; run through sbatch ({job_script}) or srun, or pass "
        "--allow-local on a development machine\n"
    )


def now() -> str:
    return datetime.now(UTC).isoformat()


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as handle:
        handle.write(json.dumps(obj, indent=1, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _git(*args: str) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(_REPO), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(
            f"git {' '.join(args)} failed in {_REPO}: {error}"
        ) from error
    return result.stdout


def git_state() -> dict:
    """Commit and dirty flag of the repository that holds scripts/train.py.

    A copy made by slurm/sync.sh has no .git (a repository above it is not this one); its
    commit is SPAN_GIT_COMMIT, and dirty is None because nothing can check the copy.
    """
    if (_REPO / ".git").exists():
        return {
            "commit": _git("rev-parse", "HEAD").strip(),
            "dirty": bool(_git("status", "--porcelain").strip()),
        }
    commit = os.environ.get(GIT_COMMIT_ENV, "")
    if not _COMMIT.fullmatch(commit):
        raise RuntimeError(
            f"{_REPO} has no .git and {GIT_COMMIT_ENV}={commit!r} is not a commit hash; "
            "copy the repository with slurm/sync.sh and source slurm/env.sh"
        )
    return {"commit": commit, "dirty": None}


def hardware(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"device": str(device), "gpu_name": None, "gpu_driver": None}
    index = device.index if device.index is not None else torch.cuda.current_device()
    # One driver serves every GPU of a node; CUDA ordinals need not match nvidia-smi indices.
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    )
    drivers = set(result.stdout.split())
    if len(drivers) != 1:
        raise RuntimeError(f"nvidia-smi reports driver versions {sorted(drivers)}")
    return {
        "device": f"cuda:{index}",
        "gpu_name": torch.cuda.get_device_name(index),
        "gpu_driver": drivers.pop(),
    }


def software() -> dict:
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": np.__version__,
        "tokenizers": tokenizers.__version__,
        "pyarrow": pyarrow.__version__,
    }


def _latest_periodic_eval(out_dir: Path) -> dict | None:
    path = out_dir / METRICS_NAME
    if not path.exists():
        return None
    latest = None
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["kind"] == "eval":
            latest = record
    return latest


def _split_evals(out_dir: Path) -> dict:
    return {
        path.stem.removeprefix("eval_"): json.loads(path.read_text())
        for path in sorted(out_dir.glob("eval_*.json"))
    }


def _merge_job(jobs: list[dict], job: dict) -> list[dict]:
    for i, old in enumerate(jobs):
        if old["slurm_job_id"] == job["slurm_job_id"]:
            kept = {"start": old["start"], "start_step": old["start_step"]}
            return [*jobs[:i], {**job, **kept}, *jobs[i + 1 :]]
    return [*jobs, job]


def write_run_manifest(
    out_dir,
    *,
    cfg: RunConfig,
    data_identity: Mapping[str, str],
    trainer,
    status: str,
    argv: Sequence[str],
    started: str,
    start_step: int,
    git: Mapping,
    hardware_info: Mapping,
) -> Path:
    """Write out_dir/run_manifest.json atomically (call on rank 0 after the last checkpoint).

    started, start_step, git (git_state()), and hardware_info (hardware()) describe this
    invocation; the caller reads git and hardware_info before training, so a missing value
    stops the job before its first step. Earlier jobs come from the existing file.
    """
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
    out_dir = Path(out_dir)
    path = out_dir / MANIFEST_NAME
    previous = json.loads(path.read_text()) if path.exists() else {}
    checkpoint = out_dir / CHECKPOINT_NAME
    step = trainer.budget.optimizer_steps
    scorer = None
    if "scorer_hash" in data_identity:
        cost = trainer.scorer_cost
        scorer = {key: data_identity[key] for key in SCORER_KEYS} | {
            "scorer_cost": None if cost is None else dataclasses.asdict(cost)
        }
    job = {
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
        "start": started,
        "end": now(),
        "start_step": start_step,
        "end_step": step,
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "argv": list(argv),
        "resolved_config": dataclasses.asdict(cfg),
        "config_hash": trainer.config_hash,
        "seed": cfg.seed,
        "data": {key: data_identity[key] for key in DATA_KEYS},
        "scorer": scorer,
        "checkpoint": {
            "file": CHECKPOINT_NAME,
            "sha256": sha256_file(checkpoint),
            "step": step,
        },
        "counters": trainer.budget.metrics(),
        "git": dict(git),
        "jobs": _merge_job(previous.get("jobs", []), job),
        "hardware": dict(hardware_info),
        "software": software(),
        "timestamps": {
            "started": previous.get("timestamps", {}).get("started", started),
            "finished": job["end"],
        },
        "evals": {
            "periodic": _latest_periodic_eval(out_dir),
            "splits": _split_evals(out_dir),
        },
    }
    write_json_atomic(path, manifest)
    return path


def add_split_eval(out_dir, split: str, result: dict) -> Path:
    """Record an evaluate.py result in the run manifest's evals."""
    path = Path(out_dir) / MANIFEST_NAME
    manifest = json.loads(path.read_text())
    manifest["evals"]["splits"][split] = result
    write_json_atomic(path, manifest)
    return path
