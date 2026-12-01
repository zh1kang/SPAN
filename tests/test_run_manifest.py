"""Run manifest (SPAN.md section 12) written by scripts/train.py and scripts/evaluate.py."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow
import pytest
import tokenizers
import torch
import yaml
from conftest import root_config_dict

from span.data.manifests import sha256_file
from span.data.pipeline import scorer_cost
from span.training.budget import BudgetCounters
from span.training.config import config_from_dict

REPO = Path(__file__).resolve().parents[1]
FIELDS = {
    "schema_version",
    "status",
    "argv",
    "resolved_config",
    "config_hash",
    "seed",
    "data",
    "scorer",
    "checkpoint",
    "counters",
    "git",
    "jobs",
    "hardware",
    "software",
    "timestamps",
    "evals",
}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_config(tmp_path, content) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(content))
    return path


def manifest_of(out) -> dict:
    return json.loads((out / "run_manifest.json").read_text())


@pytest.mark.parametrize("arm", ["ntp", "span_entropy"])
def test_manifest_fields(scored_root, tmp_path, monkeypatch, arm):
    monkeypatch.setenv("SLURM_JOB_ID", "4242")
    monkeypatch.setenv("SLURMD_NODENAME", "della-test")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    content = root_config_dict(
        scored_root, arm, training={"eval_compute_fractions": [0.5, 1.0]}
    )
    config = write_config(tmp_path, content)
    out = tmp_path / "run"
    argv = ["--config", str(config), "--out", str(out)]
    load_script("train").main(argv)
    m = manifest_of(out)
    assert set(m) == FIELDS
    assert m["schema_version"] == 1
    assert m["status"] == "complete"
    assert m["argv"] == argv
    cfg = config_from_dict(content)
    assert config_from_dict(m["resolved_config"]) == cfg
    assert m["seed"] == cfg.seed

    state = torch.load(out / "checkpoint.pt", weights_only=True)
    assert m["config_hash"] == state["config_hash"]
    assert m["checkpoint"] == {
        "file": "checkpoint.pt",
        "sha256": sha256_file(out / "checkpoint.pt"),
        "step": state["step"],
    }
    budget = BudgetCounters()
    budget.load_state_dict(state["budget"])
    assert m["counters"] == json.loads(json.dumps(budget.metrics()))

    prepare = json.loads((scored_root / "data/prepare_manifest.json").read_text())
    data = m["data"]
    assert data["prepare_config_hash"] == prepare["config_hash"]
    assert data["revision"] == prepare["revision"]
    assert data["tokenizer_hash"] == prepare["tokenizer_hash"]
    assert data["train_stream_file"] == "data/blocks/train_blocks.npy"
    assert data["train_stream_sha256"] == prepare["files"][data["train_stream_file"]]
    assert len(data["dataset_files_digest"]) == 64
    index = json.loads((scored_root / "scorer/score_cache/index.json").read_text())
    if arm == "ntp":
        assert m["scorer"] is None
    else:
        assert m["scorer"] == {
            "scorer_hash": index["scorer_hash"],
            "normalizer_hash": index["normalizer_hash"],
            "quantile_table_sha256": index["quantile_table_sha256"],
            "score_cache_index_sha256": sha256_file(
                scored_root / "scorer/score_cache/index.json"
            ),
            "scorer_cost": {
                "one_time_seconds": scorer_cost(index).one_time_seconds,
                "one_time_tokens": scorer_cost(index).one_time_tokens,
                "seconds_per_block": scorer_cost(index).seconds_per_block,
                "T": scorer_cost(index).T,
            },
        }

    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert m["git"]["commit"] == head
    assert isinstance(m["git"]["dirty"], bool)

    (job,) = m["jobs"]
    assert job["slurm_job_id"] == "4242"
    assert job["slurm_array_task_id"] == "3"
    assert job["node"]
    assert (job["start_step"], job["end_step"]) == (0, state["step"])
    assert job["start"] <= job["end"]
    assert m["timestamps"]["started"] == job["start"]
    assert m["timestamps"]["finished"] >= m["timestamps"]["started"]

    hardware = m["hardware"]
    assert hardware["device"] == ("cuda:0" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        assert hardware["gpu_name"] is None and hardware["gpu_driver"] is None
    assert m["software"] == {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": np.__version__,
        "tokenizers": tokenizers.__version__,
        "pyarrow": pyarrow.__version__,
    }

    records = [json.loads(line) for line in (out / "metrics.jsonl").open()]
    evals = [r for r in records if r["kind"] == "eval"]
    assert len(evals) == 2
    assert m["evals"] == {"periodic": evals[-1], "splits": {}}

    monkeypatch.setenv("SLURM_JOB_ID", "4243")
    load_script("evaluate").main(["--run", str(out), "--split", "test"])
    m = manifest_of(out)
    result = json.loads((out / "eval_test.json").read_text())
    assert m["evals"]["splits"] == {"test": result}
    assert result["checkpoint_sha256"] == m["checkpoint"]["sha256"]
    assert result["step"] == m["checkpoint"]["step"]
    assert result["config_hash"] == m["config_hash"]


def test_manifest_jobs_merge(scored_root, tmp_path, monkeypatch):
    train = load_script("train")
    config = write_config(tmp_path, root_config_dict(scored_root, "ntp"))
    out = tmp_path / "run"
    argv = ["--config", str(config), "--out", str(out), "--max-steps"]

    monkeypatch.setenv("SLURM_JOB_ID", "1")
    monkeypatch.setenv("SLURMD_NODENAME", "della-test")
    train.main([*argv, "2"])
    m = manifest_of(out)
    assert m["status"] == "incomplete"
    assert [(j["slurm_job_id"], j["start_step"], j["end_step"]) for j in m["jobs"]] == [
        ("1", 0, 2)
    ]
    started = m["timestamps"]["started"]

    monkeypatch.setenv("SLURM_JOB_ID", "2")
    train.main([*argv, "2"])
    monkeypatch.setenv("SLURM_JOB_ID", "2")  # requeue of the same job
    train.main([*argv, "1"])
    m = manifest_of(out)
    assert [(j["slurm_job_id"], j["start_step"], j["end_step"]) for j in m["jobs"]] == [
        ("1", 0, 2),
        ("2", 2, 5),
    ]
    assert m["timestamps"]["started"] == started
    assert m["checkpoint"]["step"] == 5
    assert m["status"] == "incomplete"

    monkeypatch.setenv("SLURM_JOB_ID", "3")
    train.main(argv[:-1])
    m = manifest_of(out)
    assert m["status"] == "complete"
    assert [j["slurm_job_id"] for j in m["jobs"]] == ["1", "2", "3"]


def test_manifest_written_at_each_checkpoint(scored_root, tmp_path, monkeypatch):
    # A job stopped at its time limit never returns from train(); its job entry and the last
    # checkpoint must already be in the manifest.
    from span.training.trainer import Trainer

    monkeypatch.setenv("SLURM_JOB_ID", "9")
    monkeypatch.setenv("SLURMD_NODENAME", "della-test")
    content = root_config_dict(
        scored_root, "ntp", training={"checkpoint_interval_steps": 2}
    )
    out = tmp_path / "run"
    real_step = Trainer.step
    calls = []

    def step(self):
        calls.append(1)
        if len(calls) == 6:
            raise KeyboardInterrupt("time limit")
        return real_step(self)

    monkeypatch.setattr(Trainer, "step", step)
    with pytest.raises(KeyboardInterrupt):
        load_script("train").main(
            ["--config", str(write_config(tmp_path, content)), "--out", str(out)]
        )
    m = manifest_of(out)
    assert m["status"] == "incomplete"
    assert m["checkpoint"]["step"] == 4
    assert m["checkpoint"]["sha256"] == sha256_file(out / "checkpoint.pt")
    assert m["counters"]["optimizer_steps"] == 4
    assert [(j["slurm_job_id"], j["start_step"], j["end_step"]) for j in m["jobs"]] == [
        ("9", 0, 4)
    ]
