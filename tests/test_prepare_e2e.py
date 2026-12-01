import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from data_fixtures import fake_download, tiny_config, tiny_corpus, write_config

import span.grouping.scores as scores_module
from span.data.blocks import open_blocks
from span.data.corpus import ROOT_ENV_VARS, SPLITS, doc_key
from span.data.manifests import SplitManifest, check_all_disjoint, sha256_file
from span.data.pipeline import fit_scorer_cache, prepare
from span.grouping import FEEDBACK_GAIN
from span.grouping.scores import blocks_digest, load_score_cache, load_scorer

REPO = Path(__file__).resolve().parents[1]
T = tiny_config().block_size
SHARD = 7


def script_env():
    env = {k: v for k, v in os.environ.items() if k not in ROOT_ENV_VARS}
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    return env


def run_script(name, *args):
    return subprocess.run(
        [sys.executable, str(REPO / "scripts" / name), *map(str, args)],
        env=script_env(),
        capture_output=True,
        check=False,
        text=True,
    )


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def walk(path):
    out = {}
    for dirpath, _, files in os.walk(path):
        for f in files:
            p = Path(dirpath) / f
            out[p] = p.stat().st_mtime_ns
    return out


def data_hashes(root):
    return {
        str(p.relative_to(root)): sha256_file(p)
        for p in sorted((root / "data").rglob("*"))
        if p.is_file()
    }


def download(root, docs=None, cfg=None):
    with pytest.MonkeyPatch.context() as mp:
        fake_download(root, docs or tiny_corpus(), 3, mp)
    return write_config(root.parent / f"{root.name}.json", cfg or tiny_config())


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    root = base / "root"
    cfg_path = download(root)
    watched = base.parent
    before = walk(watched)
    result = run_script(
        "prepare_data.py", "prepare", "--root", root, "--config", cfg_path
    )
    after = walk(watched)
    changed = [p for p, m in after.items() if before.get(p) != m]
    return root, cfg_path, result, changed


@pytest.fixture(scope="module")
def scored(prepared):
    root = prepared[0]
    result = run_script("fit_scorer.py", "--root", root, "--shard-blocks", SHARD)
    assert result.returncode == 0, result.stderr
    return root


def load_manifests(root):
    return {
        s: SplitManifest.load_json(root / "data" / "splits" / f"{s}.json")
        for s in SPLITS
    }


def test_prepare_end_to_end(prepared):
    root, _, result, changed = prepared
    assert result.returncode == 0, result.stderr
    assert changed and all(p.resolve().is_relative_to(root.resolve()) for p in changed)
    manifest = json.loads((root / "data" / "prepare_manifest.json").read_text())
    assert manifest["config_hash"] == tiny_config().config_hash()
    for rel, digest in manifest["files"].items():
        assert sha256_file(root / rel) == digest, rel
    manifests = load_manifests(root)
    check_all_disjoint(manifests)
    for split in SPLITS:
        info = manifest["splits"][split]
        assert info["manifest_digest"] == manifests[split].digest()
        report = info["block_report"]
        assert report["tokens"] == manifests[split].total_tokens
        assert (
            report["block_tokens"]
            + report["excluded_short_doc_tokens"]
            + report["excluded_tail_tokens"]
            == report["tokens"]
        )
    train_blocks = open_blocks(root / "data" / "blocks" / "train_blocks.npy")
    assert train_blocks.shape[1] == T
    assert (
        train_blocks.size == manifest["splits"]["train"]["block_report"]["block_tokens"]
    )
    assert manifest["capacity"]["pass"] is True
    assert manifest["packed"]["eos_packing_assumption"]
    assert manifest["packed"]["tokens"] == (
        manifests["train"].total_tokens + len(manifests["train"])
    )
    for split in ("dev", "test"):
        assert manifest["eval"][split]["utf8_bytes"] == sum(manifests[split].utf8_bytes)


def test_prepare_rerun_idempotent(prepared, tmp_path):
    root, cfg_path, _, _ = prepared
    before = data_hashes(root)
    result = run_script(
        "prepare_data.py", "prepare", "--root", root, "--config", cfg_path
    )
    assert result.returncode == 0, result.stderr
    assert data_hashes(root) == before
    other = write_config(tmp_path / "other.json", tiny_config(data_seed=1))
    result = run_script("prepare_data.py", "prepare", "--root", root, "--config", other)
    assert result.returncode != 0 and "config" in result.stderr
    assert data_hashes(root) == before


def test_prepare_capacity_check_fails(tmp_path):
    root = tmp_path / "root"
    cfg_path = download(root, cfg=tiny_config(required_train_tokens=10**9))
    result = run_script(
        "prepare_data.py", "prepare", "--root", root, "--config", cfg_path
    )
    assert result.returncode != 0
    manifest = json.loads((root / "data" / "prepare_manifest.json").read_text())
    capacity = manifest["capacity"]
    assert capacity["pass"] is False and capacity["required_train_tokens"] == 10**9
    assert capacity["train_block_tokens"] < 10**9


def test_fit_scorer_end_to_end(scored):
    root = scored
    index = json.loads((root / "scorer" / "score_cache" / "index.json").read_text())
    scorer = load_scorer(root / "scorer" / "scorer.npz")
    assert index["scorer_hash"] == scorer.scorer_hash
    assert index["normalizer_hash"] == scorer.normalizer_hash is not None
    assert sha256_file(root / "scorer" / "scorer.npz") == index["scorer_file_sha256"]
    manifests = load_manifests(root)
    assert scorer.fit_manifest == manifests["scorer"].docs
    assert scorer.normalizer.calibration == manifests["calibration"].docs
    blocks_path = root / "data" / "blocks" / "train_blocks.npy"
    assert index["train_blocks_sha256"] == sha256_file(blocks_path)
    blocks = open_blocks(blocks_path)
    covered = 0
    for shard in index["shards"]:
        start, stop = shard["rows"]
        assert start == covered and stop - start <= SHARD
        covered = stop
        path = root / "scorer" / "score_cache" / shard["file"]
        assert sha256_file(path) == shard["sha256"]
        cached = load_score_cache(
            path,
            scorer_hash=scorer.scorer_hash,
            blocks_digest=blocks_digest(np.asarray(blocks[start:stop])),
        )
        assert cached.entropy.shape == (stop - start, T)
    assert covered == len(blocks)
    table = root / "scorer" / "quantile_table.npy"
    assert sha256_file(table) == index["quantile_table_sha256"]
    levels = np.load(table)
    assert levels.ndim == 1 and (np.diff(levels) >= 0).all()
    cost = index["scorer_cost"]
    assert cost["fit_tokens"] == scorer.fit_token_count
    assert cost["train_scored_tokens"] == len(blocks) * T


def test_fit_scorer_receives_all_excludes(prepared, tmp_path, monkeypatch):
    root = tmp_path / "copy"
    source = prepared[0]
    shutil.copytree(
        source,
        root,
        ignore=lambda d, names: ["scorer", "reports"] if Path(d) == source else [],
    )
    for var in ROOT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)
    captured = {}
    original = scores_module.fit_scorer

    def spy(sequences, manifest, *, exclude, **kwargs):
        captured["manifest"] = manifest
        captured["exclude"] = tuple(exclude)
        return original(sequences, manifest, exclude=captured["exclude"], **kwargs)

    monkeypatch.setattr(scores_module, "fit_scorer", spy)
    assert (
        load_script("fit_scorer").main(["--root", str(root), "--num-blocks", "5"]) == 0
    )
    manifests = load_manifests(root)
    assert captured["manifest"] == manifests["scorer"].docs
    assert captured["exclude"] == tuple(
        manifests[s].docs for s in ("train", "calibration", "dev", "test")
    )
    index = json.loads((root / "scorer" / "score_cache" / "index.json").read_text())
    assert index["shards"][-1]["rows"][1] == 5


def test_scorer_independent_of_train_docs(scored, tmp_path):
    root = scored
    docs = tiny_corpus()
    sample = set(
        json.loads((root / "data" / "tokenizer" / "sample.json").read_text())["doc_ids"]
    )
    train = load_manifests(root)["train"].docs.doc_ids
    target = max((d for d in train if d not in sample), key=doc_key)
    changed = [(d, t + " changed tail words" if d == target else t) for d, t in docs]
    assert changed != docs
    new = tmp_path / "new"
    download(new, docs=changed)
    prepare(new, tiny_config())
    fit_scorer_cache(new, num_blocks=None, shard_blocks=SHARD)
    assert (
        load_manifests(new)["train"].digest() != load_manifests(root)["train"].digest()
    )
    old_bytes = (root / "scorer" / "scorer.npz").read_bytes()
    assert (new / "scorer" / "scorer.npz").read_bytes() == old_bytes
    assert (
        load_scorer(new / "scorer" / "scorer.npz").scorer_hash
        == load_scorer(root / "scorer" / "scorer.npz").scorer_hash
    )


def test_partition_diagnostics_end_to_end(scored):
    root = scored
    K = T // 4
    result = run_script(
        "partition_diagnostics.py", "--root", root, "--K", K, "--smax", 8, "--bins", 4
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(
        (root / "reports" / "partition_diagnostics_train.json").read_text()
    )
    n = len(open_blocks(root / "data" / "blocks" / "train_blocks.npy"))
    index = json.loads((root / "scorer" / "score_cache" / "index.json").read_text())
    assert report["split"] == "train" and report["num_blocks"] == n
    assert report["signal"] == "entropy"
    assert report["scorer_hash"] == index["scorer_hash"]
    assert report["blocks_sha256"] == index["train_blocks_sha256"]
    assert report["quantile_table_sha256"] == index["quantile_table_sha256"]
    assert [(r["rule"], r["gain"]) for r in report["runs"]] == [
        ("feedback", FEEDBACK_GAIN),
        ("budget", None),
        ("fixed", None),
    ]
    for run in report["runs"]:
        d = run["diagnostics"]
        assert d["K"] == K and d["T"] == T and d["blocks"] == n and d["bins"] == 4
        assert sum(d["size_histogram"]) == n * K
        assert d["exact_k"] is True
        assert 0.0 <= d["forced_rate"] <= 1.0
        assert d["forced_count"] == round(d["forced_rate"] * n * (T - 1))
        gate = run["gate"]
        assert set(gate) >= {"values", "thresholds", "pass"}
        assert gate["values"]["forced_rate"] == d["forced_rate"]
    assert "feedback" in result.stdout and "budget" in result.stdout


def calibration_entropy(root):
    blocks = np.asarray(
        open_blocks(root / "data" / "blocks" / "calibration_blocks.npy")
    )
    scorer = load_scorer(root / "scorer" / "scorer.npz")
    entropy = scores_module.score_blocks(scorer, blocks).entropy
    return entropy.astype(np.float16).astype(np.float64)


def test_partition_diagnostics_calibration_split(scored, tmp_path):
    from span.evaluation.diagnostics import (
        partition_diagnostics,
        run_partition_diagnostics,
    )
    from span.grouping import QuantileTable, causal_partition

    root = scored
    K = T // 4
    result = run_script(
        "partition_diagnostics.py",
        "--root",
        root,
        "--split",
        "calibration",
        "--rule",
        "feedback",
        "--gain",
        0.5,
        1.0,
        "--num-blocks",
        2,
        "--K",
        K,
        "--bins",
        4,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(
        (root / "reports" / "partition_diagnostics_calibration.json").read_text()
    )
    manifest = json.loads((root / "data" / "prepare_manifest.json").read_text())
    index = json.loads((root / "scorer" / "score_cache" / "index.json").read_text())
    assert report["split"] == "calibration" and report["num_blocks"] == 2
    assert (
        report["blocks_sha256"]
        == (manifest["files"]["data/blocks/calibration_blocks.npy"])
    )
    assert report["quantile_table_sha256"] == index["quantile_table_sha256"]
    assert report["scorer_hash"] == index["scorer_hash"]
    assert [(r["rule"], r["gain"]) for r in report["runs"]] == [
        ("feedback", 0.5),
        ("feedback", 1.0),
    ]
    entropy = calibration_entropy(root)
    table = QuantileTable(np.load(root / "scorer" / "quantile_table.npy"))
    np.testing.assert_array_equal(QuantileTable.fit(entropy).levels, table.levels)
    for run in report["runs"]:
        assert run["diagnostics"]["blocks"] == 2
        p = causal_partition(entropy[:2], K, 8, table, "feedback", run["gain"])
        assert run["diagnostics"] == json.loads(
            json.dumps(partition_diagnostics(p, T, 4, 8))
        )
        assert "pass" in run["gate"]

    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    scorer_path = copy / "scorer" / "scorer.npz"
    original = scorer_path.read_bytes()
    scorer_path.write_bytes(original + b"\0")
    with pytest.raises(ValueError, match="scorer"):
        run_partition_diagnostics(copy, num_blocks=2, K=K, bins=4, split="calibration")
    scorer_path.write_bytes(original)
    blocks_path = copy / "data" / "blocks" / "calibration_blocks.npy"
    data = bytearray(blocks_path.read_bytes())
    data[-1] ^= 1
    blocks_path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="calibration"):
        run_partition_diagnostics(copy, num_blocks=2, K=K, bins=4, split="calibration")
    with pytest.raises(ValueError, match="num_blocks"):
        run_partition_diagnostics(root, num_blocks=10**9, K=K, split="calibration")


@pytest.mark.parametrize(
    "args",
    [
        ["--rule", "learned"],
        ["--split", "dev"],
        ["--gain", "-1"],
        ["--gain", "nan"],
    ],
)
def test_partition_diagnostics_bad_args(scored, args):
    result = run_script(
        "partition_diagnostics.py", "--root", scored, "--K", T // 4, *args
    )
    assert result.returncode != 0
    assert not (scored / "reports" / "partition_diagnostics_dev.json").exists()


def test_reproducible_prepare(prepared, tmp_path):
    root = prepared[0]
    other = tmp_path / "other"
    download(other)
    prepare(other, tiny_config())

    def strip(path):
        data = json.loads(path.read_text())
        data.pop("created")
        data.pop("root")
        return data

    a = strip(root / "data" / "prepare_manifest.json")
    b = strip(other / "data" / "prepare_manifest.json")
    assert a == b
