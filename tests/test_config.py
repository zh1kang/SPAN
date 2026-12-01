import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from conftest import config_dict, merge, tiny_config

from span.training.config import (
    ARMS,
    config_from_dict,
    config_hash,
    dump_resolved,
    load_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))
RUN_DATA = {
    "data": {
        "blocks_path": "/data/blocks.npy",
        "bos_id": 1,
        "scores_path": "/data/scores.npy",
        "quantile_table_path": "/data/table.npy",
        "scorer_identity": "scorer-hash",
    }
}
EXPECTED = {
    "ntp": ("ntp", 0.0),
    "tst_fixed": ("tst", 0.3),
    "random_exact": ("random_exact", 0.3),
    "span_shuffled": ("span_shuffled", 0.3),
    "span_entropy": ("span_entropy", 0.3),
}


def load_train_script():
    spec = importlib.util.spec_from_file_location("train", ROOT / "scripts/train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shipped_configs_present():
    assert [p.stem for p in CONFIGS] == sorted(EXPECTED)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_load_each_shipped_config(path):
    with pytest.raises(ValueError, match="data.blocks_path"):
        load_config(path)
    cfg = load_config(path, overrides=RUN_DATA)
    arm, fraction = EXPECTED[path.stem]
    assert cfg.arm == arm
    assert cfg.span.grouped_compute_fraction == fraction
    assert (cfg.span.mean_group_size, cfg.span.max_group_size) == (4, 8)
    assert cfg.span.threshold == "budget"
    assert cfg.span.boundary_policy == "causal_ngram_entropy"
    assert cfg.span.pooling == "mean"
    assert cfg.span.loss_weighting == "source_token"
    assert cfg.span.position_mode == "latent"
    training = cfg.training
    assert training.betas == (0.9, 0.95)
    assert training.weight_decay == 0.1
    assert training.grad_clip == 1.0
    assert training.warmup_compute_fraction == 0.02
    assert training.min_lr_ratio == 0.1
    assert training.peak_lr == 6e-4
    assert training.precision == "bf16"
    assert training.source_block_size == 1024
    assert training.reference_source_tokens == 1_000_000_000
    assert cfg.model.max_context == 1024
    assert (cfg.model.vocab_size, cfg.model.n_layers, cfg.model.d_model) == (
        16384,
        8,
        512,
    )
    assert (cfg.model.n_heads, cfg.model.d_ff) == (8, 1536)


def test_yaml_json_equivalent(tmp_path):
    content = config_dict("span_entropy")
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(content))
    (tmp_path / "run.json").write_text(json.dumps(content))
    a = load_config(tmp_path / "run.yaml")
    b = load_config(tmp_path / "run.json")
    assert a == b
    assert config_hash(a) == config_hash(b)
    with pytest.raises(ValueError, match="suffix"):
        load_config(tmp_path / "run.toml")


@pytest.mark.parametrize(
    "update, path",
    [
        ({"learning_rate": 1.0}, "learning_rate"),
        ({"training": {"lr": 1.0}}, "training.lr"),
        ({"span": {"mean_size": 4}}, "span.mean_size"),
        ({"data": {"blocks": "x"}}, "data.blocks"),
    ],
)
def test_unknown_key_raises(update, path):
    with pytest.raises(ValueError, match=f"unknown key {path}"):
        config_from_dict(_merge(update))


def _merge(update):
    return merge(config_dict(), update)


@pytest.mark.parametrize(
    "update, path",
    [
        ({"seed": "zero"}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": -1}, "seed"),
        ({"arm": "bpe"}, "arm"),
        ({"training": {"peak_lr": "fast"}}, "training.peak_lr"),
        ({"training": {"peak_lr": 0.0}}, "training.peak_lr"),
        ({"training": {"betas": [0.9]}}, "training.betas"),
        ({"training": {"betas": [0.9, 1.5]}}, "training.betas"),
        ({"training": {"precision": "fp8"}}, "training.precision"),
        (
            {"training": {"ntp_blocks_per_microbatch": 3}},
            "training.ntp_blocks_per_microbatch",
        ),
        (
            {"training": {"warmup_compute_fraction": 1.0}},
            "training.warmup_compute_fraction",
        ),
        ({"training": {"source_block_size": 14}}, "span.mean_group_size"),
        ({"training": {"source_block_size": 32}}, "training.source_block_size"),
        (
            {"training": {"eval_compute_fractions": [0.0]}},
            "training.eval_compute_fractions",
        ),
        ({"span": {"max_group_size": 2}}, "span.max_group_size"),
        ({"span": {"grouped_compute_fraction": 1.5}}, "span.grouped_compute_fraction"),
        ({"span": {"grouped_compute_fraction": 0.0}}, "span.grouped_compute_fraction"),
        ({"span": {"threshold": "budget_quantile"}}, "span.threshold"),
        ({"span": {"pooling": "max"}}, "span.pooling"),
        ({"span": {"loss_weighting": "uniform"}}, "span.loss_weighting"),
        ({"span": {"position_mode": "absolute"}}, "span.position_mode"),
        ({"model": {"n_heads": 5}}, "model"),
        ({"model": {"d_model": "wide"}}, "model.d_model"),
        ({"data": {"bos_id": 64}}, "data.bos_id"),
        ({"training": "fast"}, "training"),
    ],
)
def test_bad_value_raises(update, path):
    with pytest.raises(ValueError, match=f"^{path}[:. ]"):
        config_from_dict(_merge(update))


def test_arm_specific_requirements():
    ntp = config_dict("ntp")
    ntp["span"]["grouped_compute_fraction"] = 0.3
    with pytest.raises(ValueError, match="^span.grouped_compute_fraction"):
        config_from_dict(ntp)
    for arm in ("span_entropy", "span_shuffled"):
        content = config_dict(arm)
        del content["data"]["scores_path"]
        with pytest.raises(ValueError, match="^data.scores_path"):
            config_from_dict(content)
    content = config_dict("random_hist")
    del content["data"]["hist_pool_path"]
    with pytest.raises(ValueError, match="^data.hist_pool_path"):
        config_from_dict(content)
    content = config_dict("span_surprise")
    content["span"]["boundary_policy"] = "causal_ngram_entropy"
    with pytest.raises(ValueError, match="^span.boundary_policy"):
        config_from_dict(content)
    for key in ("arm", "seed"):
        content = config_dict()
        del content[key]
        with pytest.raises(ValueError, match=f"^{key}: required"):
            config_from_dict(content)
    content = config_dict()
    del content["training"]["ntp_blocks_per_update"]
    with pytest.raises(ValueError, match="^training.ntp_blocks_per_update: required"):
        config_from_dict(content)
    for arm in ARMS:
        assert tiny_config(arm).arm == arm


def test_resolved_dump_roundtrip(tmp_path):
    cfg = tiny_config("random_exact")
    path = dump_resolved(cfg, tmp_path)
    assert path == tmp_path / "config.resolved.json"
    again = load_config(path)
    assert again == cfg
    assert config_hash(again) == config_hash(cfg)
    resolved = json.loads(path.read_text())
    assert resolved["training"]["betas"] == [0.9, 0.95]
    assert resolved["model"]["max_context"] == 16


def _leaf_paths(value, prefix=()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _leaf_paths(child, prefix + (key,))
    else:
        yield prefix, value


# Valid replacements where the generic change below would be rejected by validation.
ALTERNATIVES = {
    ("arm",): "span_shuffled",
    ("training", "source_block_size"): 8,
    ("training", "precision"): "bf16",
    ("model", "d_model"): 64,
    ("model", "n_heads"): 8,
    ("span", "mean_group_size"): 2,
    ("span", "threshold"): "fixed",
    ("span", "pooling"): "sqrt",
    ("span", "loss_weighting"): "equal_group",
    ("span", "position_mode"): "end",
}
# span_entropy accepts only one boundary policy, so that field cannot change on its own.
FIXED_BY_ARM = {("span", "boundary_policy")}


def _changed(path, value):
    if path in ALTERNATIVES:
        return ALTERNATIVES[path]
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value * 0.5 + 0.01
    if isinstance(value, str):
        return value + "x"
    if isinstance(value, list | tuple):
        return [v * 0.5 for v in value] if value else [0.5]
    if value is None:
        return 1
    raise AssertionError(value)


def test_hash_changes_with_any_field():
    cfg = tiny_config("span_entropy")
    base = json.loads(json.dumps(dataclasses.asdict(cfg)))
    base_hash = config_hash(cfg)
    assert config_hash(tiny_config("span_entropy")) == base_hash
    leaves = [path for path, _ in _leaf_paths(base) if path not in FIXED_BY_ARM]
    assert len(leaves) == 37
    for path, value in _leaf_paths(base):
        if path in FIXED_BY_ARM:
            continue
        content = json.loads(json.dumps(base))
        node = content
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = _changed(path, value)
        assert config_hash(config_from_dict(content)) != base_hash, path


def test_train_cli_tiny(tmp_path, capsys):
    train = load_train_script()
    blocks = np.random.default_rng(0).integers(2, 64, size=(200, 16), dtype=np.int64)
    np.save(tmp_path / "blocks.npy", blocks)
    content = config_dict("tst")
    content["data"]["blocks_path"] = str(tmp_path / "blocks.npy")
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(content))
    out = tmp_path / "out"

    train.main(["--config", str(config), "--out", str(out)])
    assert (out / "config.resolved.json").exists()
    assert (out / "checkpoint.pt").exists()
    lines = (out / "metrics.jsonl").read_text().splitlines()
    assert lines
    records = [json.loads(line) for line in lines]
    assert {r["phase"] for r in records} == {"grouped", "singleton"}
    assert load_config(out / "config.resolved.json") == load_config(config)

    train.main(["--config", str(config), "--out", str(out)])
    assert (out / "metrics.jsonl").read_text().splitlines() == lines

    with pytest.raises(SystemExit):
        train.main(["--config", str(config)])
    with pytest.raises(SystemExit):
        train.main(["--out", str(out)])
    capsys.readouterr()


def test_train_cli_set_overrides(tmp_path):
    train = load_train_script()
    np.save(
        tmp_path / "blocks.npy",
        np.random.default_rng(0).integers(2, 64, size=(200, 16), dtype=np.int64),
    )
    content = config_dict("tst")
    del content["data"]["blocks_path"]
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(content))
    out = tmp_path / "out"
    train.main(
        [
            "--config",
            str(config),
            "--out",
            str(out),
            "--set",
            f"data.blocks_path={tmp_path / 'blocks.npy'}",
            "--set",
            "seed=3",
        ]
    )
    resolved = load_config(out / "config.resolved.json")
    assert resolved.seed == 3
    assert resolved.data.blocks_path == str(tmp_path / "blocks.npy")
    with pytest.raises(SystemExit):
        train.main(["--config", str(config), "--out", str(out), "--set", "seed"])
