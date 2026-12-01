"""End-to-end smoke (SPAN.md section 13) through the command-line scripts.

tiny corpus -> prepare -> fit_scorer.py -> train.py (interrupted, resumed) -> evaluate.py ->
generation -> aggregate. On CPU, resumed runs must equal uninterrupted runs. With
SPAN_SMOKE_REQUIRE_CUDA=1 (slurm/smoke.sbatch) the runs use CUDA and bf16; GPU kernels are not
bit-deterministic, so they must complete with finite losses instead.
"""

import importlib.util
import json
import math
import os
import shutil
from pathlib import Path

import data_fixtures
import numpy as np
import pytest
import torch
import yaml
from conftest import root_config_dict

from span.analysis import aggregate
from span.data.corpus import ROOT_ENV_VARS
from span.data.pipeline import prepare
from span.data.tokenizer import BOS_ID
from span.evaluation.language_modeling import greedy_generate
from span.model import Transformer
from span.training.config import load_config

REPO = Path(__file__).resolve().parents[1]
REQUIRE_CUDA = os.environ.get("SPAN_SMOKE_REQUIRE_CUDA") == "1"
EXACT = not REQUIRE_CUDA
# Measured times and memory differ between runs; every other field must match.
MEASURED = {
    "wall_time_s",
    "eval_seconds",
    "input_time_s",
    "peak_memory_allocated",
    "peak_memory_reserved",
}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module", autouse=True)
def device_check():
    if REQUIRE_CUDA and not torch.cuda.is_available():
        pytest.fail("SPAN_SMOKE_REQUIRE_CUDA=1 but CUDA is not available")


@pytest.fixture(scope="module")
def cli_root(tmp_path_factory):
    """A prepared root whose scorer and score cache come from scripts/fit_scorer.py."""
    root = tmp_path_factory.mktemp("cli") / "root"
    with pytest.MonkeyPatch.context() as mp:
        # fit_scorer.py points these under root; the monkeypatch context restores them.
        for var, sub in ROOT_ENV_VARS.items():
            mp.setenv(var, str(root / sub))
        mp.setenv("HF_HUB_OFFLINE", "1")
        mp.setenv("HF_DATASETS_OFFLINE", "1")
        data_fixtures.fake_download(root, data_fixtures.tiny_corpus(), 3, mp)
        assert prepare(root, data_fixtures.tiny_config())["capacity"]["pass"]
        assert (
            load_script("fit_scorer").main(
                ["--root", str(root), "--shard-blocks", "64"]
            )
            == 0
        )
    return root


@pytest.fixture(autouse=True)
def slurm_job(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "900")
    monkeypatch.setenv("SLURMD_NODENAME", "della-test")


def config_file(tmp_path, root, arm, name="run.yaml") -> Path:
    precision = "bf16" if REQUIRE_CUDA else "fp32"
    content = root_config_dict(
        root,
        arm,
        training={"precision": precision, "eval_compute_fractions": [0.5, 1.0]},
    )
    path = tmp_path / name
    path.write_text(yaml.safe_dump(content))
    return path


def train(config, out, *extra):
    load_script("train").main(["--config", str(config), "--out", str(out), *extra])


def records(out, kind):
    lines = (out / "metrics.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["kind"] == kind]


def comparable(rows):
    return [{k: v for k, v in r.items() if k not in MEASURED} for r in rows]


def checkpoint(out):
    return torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)


def assert_same_run(a, b):
    assert comparable(records(a, "train")) == comparable(records(b, "train"))
    sa, sb = checkpoint(a), checkpoint(b)
    assert sa["stream"] == sb["stream"]
    assert sa["config_hash"] == sb["config_hash"]
    for name, tensor in sa["model"].items():
        assert torch.equal(tensor, sb["model"][name]), name


@pytest.mark.parametrize("arm", ["ntp", "span_entropy"])
def test_cli_prepare_score_train_resume_eval_aggregate(cli_root, tmp_path, arm):
    config = config_file(tmp_path, cli_root, arm)
    runs = tmp_path / "runs"
    whole, resumed = runs / f"{arm}-whole", runs / f"{arm}-resumed"

    train(config, whole)
    train(config, resumed, "--max-steps", "2")
    first = json.loads((resumed / "run_manifest.json").read_text())
    assert first["status"] == "incomplete" and first["checkpoint"]["step"] == 2
    train(config, resumed)

    for out in (whole, resumed):
        manifest = json.loads((out / "run_manifest.json").read_text())
        assert manifest["status"] == "complete"
        train_rows = records(out, "train")
        assert all(math.isfinite(r["loss"]) for r in train_rows)
        phases = {r["phase"] for r in train_rows}
        assert phases == ({"singleton"} if arm == "ntp" else {"grouped", "singleton"})
        assert len(records(out, "eval")) == 2
        if arm == "span_entropy":
            assert manifest["counters"]["scorer_amortized_tokens"] > 0
    if EXACT:
        assert_same_run(whole, resumed)
        assert comparable(records(whole, "eval")) == comparable(
            records(resumed, "eval")
        )

    load_script("evaluate").main(["--run", str(resumed), "--split", "test"])
    result = json.loads((resumed / "eval_test.json").read_text())
    for stream in ("filtered", "unfiltered"):
        stats = result[stream]
        assert math.isfinite(stats["nll"]) and stats["nll"] > 0
        assert stats["nll_ci"][0] <= stats["nll"] <= stats["nll_ci"][1]
    assert result["unfiltered"]["target_tokens"] >= result["filtered"]["target_tokens"]

    cfg = load_config(resumed / "config.resolved.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Transformer(cfg.model).to(device)
    model.load_state_dict(checkpoint(resumed)["model"])
    prompt = torch.tensor([BOS_ID, 5, 6], device=device)
    ids = greedy_generate(model, prompt, max_new_tokens=8)
    assert ids.shape == (11,) and int(ids.max()) < cfg.model.vocab_size

    summary = tmp_path / "summary"
    assert aggregate.main([str(runs), "--out", str(summary)]) == 0
    rows = json.loads(summary.with_suffix(".json").read_text())
    assert [r["run"] for r in rows] == [resumed.name, whole.name]
    assert rows[0]["test_filtered_nll"] == result["filtered"]["nll"]
    assert rows[1]["test_filtered_nll"] is None
    assert all(r["status"] == "complete" and r["arm"] == arm for r in rows)


def test_resume_after_moving_root(cli_root, tmp_path):
    whole = tmp_path / "whole"
    train(config_file(tmp_path, cli_root, "span_entropy", "whole.yaml"), whole)

    place_a, place_b = tmp_path / "a" / "root", tmp_path / "b" / "elsewhere" / "root"
    shutil.copytree(cli_root, place_a)
    out = tmp_path / "moved"
    config_a = config_file(tmp_path, place_a, "span_entropy", "a.yaml")
    train(config_a, out, "--max-steps", "2")
    place_b.parent.mkdir(parents=True)
    shutil.move(place_a, place_b)
    assert not place_a.exists()
    train(config_a, out, "--set", f"data.root={place_b}")
    assert json.loads((out / "config.resolved.json").read_text())["data"][
        "root"
    ] == str(place_b)
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["status"] == "complete"
    if EXACT:
        assert_same_run(whole, out)


def test_same_config_seed_reproduces(cli_root, tmp_path):
    if not EXACT:
        pytest.skip("GPU kernels are not bit-deterministic; CPU check only")
    config = config_file(tmp_path, cli_root, "span_entropy")
    train(config, tmp_path / "one")
    train(config, tmp_path / "two")
    one, two = records(tmp_path / "one", "train"), records(tmp_path / "two", "train")
    assert comparable(one) == comparable(two)
    assert comparable(records(tmp_path / "one", "eval")) == comparable(
        records(tmp_path / "two", "eval")
    )
    assert np.isfinite([r["loss"] for r in one]).all()
