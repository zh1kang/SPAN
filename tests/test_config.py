import dataclasses
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest
import yaml
from conftest import config_dict, merge, root_config_dict, tiny_config

from span.data.pipeline import data_identity
from span.grouping import FEEDBACK_GAIN
from span.training.config import (
    ARMS,
    SpanConfig,
    config_from_dict,
    config_hash,
    dump_resolved,
    load_config,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs").glob("*.yaml"))
RUN_DATA = {
    "data": {"root": "/data/root", "bos_id": 1, "scorer_identity": "scorer-hash"}
}
EXPECTED = {
    "ntp": ("ntp", 0.0),
    "tst_fixed": ("tst", 0.3),
    "random_exact": ("random_exact", 0.3),
    "span_shuffled": ("span_shuffled", 0.3),
    "span_entropy": ("span_entropy", 0.3),
}


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_train_script():
    return load_script("train")


def test_span_defaults():
    assert SpanConfig().threshold == "feedback"
    assert SpanConfig().feedback_gain == FEEDBACK_GAIN
    cfg = config_from_dict(_merge({"span": {"feedback_gain": "2.5"}}))
    assert cfg.span.feedback_gain == 2.5
    assert (
        config_from_dict(_merge({"span": {"feedback_gain": 0}})).span.feedback_gain
        == 0.0
    )


def test_span_arms_share_partition_rule():
    """Span-shuffled must use the same rule and gain as Span-entropy (SPAN.md 9)."""
    loaded = {
        arm: load_config(ROOT / "configs" / f"{arm}.yaml", overrides=RUN_DATA).span
        for arm in ("span_entropy", "span_shuffled")
    }
    for span in loaded.values():
        assert span.threshold == "feedback"
    assert loaded["span_entropy"].feedback_gain == loaded["span_shuffled"].feedback_gain
    raw = {
        arm: yaml.safe_load((ROOT / "configs" / f"{arm}.yaml").read_text())["span"]
        for arm in loaded
    }
    assert raw["span_entropy"]["threshold"] == raw["span_shuffled"]["threshold"]
    assert raw["span_entropy"].get("feedback_gain") == raw["span_shuffled"].get(
        "feedback_gain"
    )


def test_shipped_configs_present():
    assert [p.stem for p in CONFIGS] == sorted(EXPECTED)


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_load_each_shipped_config(path):
    with pytest.raises(ValueError, match="data.root"):
        load_config(path)
    cfg = load_config(path, overrides=RUN_DATA)
    arm, fraction = EXPECTED[path.stem]
    assert cfg.arm == arm
    assert cfg.span.grouped_compute_fraction == fraction
    assert (cfg.span.mean_group_size, cfg.span.max_group_size) == (4, 8)
    assert cfg.span.threshold == "feedback"
    assert cfg.span.feedback_gain == FEEDBACK_GAIN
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
    assert training.peak_lr == 0.0006
    assert training.eval_compute_fractions == (0.25, 0.5, 0.75, 1.0)
    assert training.loss_chunk_size == 128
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
        ({"data": {"blocks_path": "x"}}, "data.blocks_path"),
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
        ({"span": {"feedback_gain": -1.0}}, "span.feedback_gain"),
        ({"span": {"feedback_gain": "abc"}}, "span.feedback_gain"),
        ({"span": {"feedback_gain": ".nan"}}, "span.feedback_gain"),
        ({"span": {"feedback_gain": float("nan")}}, "span.feedback_gain"),
        ({"span": {"feedback_gain": float("inf")}}, "span.feedback_gain"),
        ({"span": {"feedback_gain": True}}, "span.feedback_gain"),
        ({"span": {"pooling": "max"}}, "span.pooling"),
        ({"span": {"loss_weighting": "uniform"}}, "span.loss_weighting"),
        ({"span": {"position_mode": "absolute"}}, "span.position_mode"),
        ({"model": {"n_heads": 5}}, "model"),
        ({"model": {"d_model": "wide"}}, "model.d_model"),
        ({"data": {"bos_id": 64}}, "data.bos_id"),
        ({"data": {"stream": "docs"}}, "data.stream"),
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
        del content["data"]["scorer_identity"]
        with pytest.raises(ValueError, match="^data.scorer_identity"):
            config_from_dict(content)
        # W5: score rows are indexed by train block row, so score arms need the block stream.
        content = config_dict(arm, data={"stream": "packed"})
        with pytest.raises(ValueError, match="^data.stream"):
            config_from_dict(content)
    assert tiny_config("tst", data={"stream": "packed"}).data.stream == "packed"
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
    ("span", "feedback_gain"): 0.5,
    ("span", "pooling"): "sqrt",
    ("span", "loss_weighting"): "equal_group",
    ("span", "position_mode"): "end",
}
# span_entropy accepts only one boundary policy and only the block stream, so those fields
# cannot change on their own; data.stream is checked on a tst config below.
FIXED_BY_ARM = {("span", "boundary_policy"), ("data", "stream")}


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


# Prepared-data locations; they never enter the hash (data identity hashes stand in for them).
PATH_LEAVES = {("data", "root"), ("data", "hist_pool_path")}


def _set_leaf(base, path, value):
    content = json.loads(json.dumps(base))
    node = content
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return content


def test_hash_changes_with_any_field():
    cfg = tiny_config("span_entropy")
    base = json.loads(json.dumps(dataclasses.asdict(cfg)))
    base_hash = config_hash(cfg)
    assert config_hash(tiny_config("span_entropy")) == base_hash
    leaves = [
        path for path, _ in _leaf_paths(base) if path not in FIXED_BY_ARM | PATH_LEAVES
    ]
    assert len(leaves) == 34
    for path, value in _leaf_paths(base):
        if path in FIXED_BY_ARM:
            continue
        changed = config_hash(
            config_from_dict(_set_leaf(base, path, _changed(path, value)))
        )
        if path in PATH_LEAVES:
            assert changed == base_hash, path
        else:
            assert changed != base_hash, path
    # span_entropy needs the block stream, so data.stream changes on a tst config.
    tst = json.loads(json.dumps(dataclasses.asdict(tiny_config("tst"))))
    assert config_hash(
        config_from_dict(_set_leaf(tst, ("data", "stream"), "packed"))
    ) != (config_hash(config_from_dict(tst)))


def test_hash_includes_data_identity():
    cfg = tiny_config("span_entropy")
    identity = {"train_stream_sha256": "a" * 64, "tokenizer_hash": "b" * 64}
    assert config_hash(cfg, identity) != config_hash(cfg)
    assert config_hash(cfg, identity) == config_hash(
        cfg, dict(reversed(identity.items()))
    )
    for key in identity:
        assert config_hash(cfg, {**identity, key: "c" * 64}) != config_hash(
            cfg, identity
        )


def test_config_hash_path_independent(scored_root, tmp_path):
    copy_a = tmp_path / "a" / "root"
    copy_b = tmp_path / "elsewhere" / "deeper" / "root"
    shutil.copytree(scored_root, copy_a)
    shutil.copytree(scored_root, copy_b)
    hashes = []
    for root in (copy_a, copy_b):
        cfg = config_from_dict(root_config_dict(root, "span_entropy"))
        identity = data_identity(root, cfg.data.stream, "entropy")
        hashes.append((config_hash(cfg, identity), identity))
    (hash_a, identity), (hash_b, _) = hashes
    assert hash_a == hash_b
    cfg = config_from_dict(root_config_dict(copy_a, "span_entropy"))
    for key in ("scorer_hash", "train_stream_sha256", "tokenizer_hash"):
        assert key in identity
        assert config_hash(cfg, {**identity, key: "0" * 64}) != hash_a, key


def test_yaml_exponent_floats(tmp_path):
    for text, expected in [
        ("6e-4", 0.0006),
        ("6.0e-4", 0.0006),
        ("1E-3", 0.001),
        ("-2.5e+1", None),
    ]:
        content = yaml.safe_dump(config_dict("tst"))
        content = content.replace("peak_lr: 0.003", f"peak_lr: {text}")
        assert f"peak_lr: {text}" in content
        path = tmp_path / "run.yaml"
        path.write_text(content)
        if expected is None:  # parses, then fails the > 0 check
            with pytest.raises(ValueError, match="^training.peak_lr: must be > 0"):
                load_config(path)
            continue
        peak_lr = load_config(path).training.peak_lr
        assert type(peak_lr) is float and peak_lr == expected
    train = load_train_script()
    overrides = train._overrides([train._parse_set("training.peak_lr=6e-4")])
    cfg = config_from_dict(merge(config_dict("tst"), overrides))
    assert type(cfg.training.peak_lr) is float and cfg.training.peak_lr == 0.0006


@pytest.mark.parametrize("value", ["abc", "nan", "inf", "-inf", "", "1e999", "6e-4x"])
def test_yaml_bad_float_strings_rejected(value):
    with pytest.raises(ValueError, match="^training.peak_lr"):
        config_from_dict(_merge({"training": {"peak_lr": value}}))


@pytest.mark.parametrize("value", ["1e3", 1e3, "64", 2.0])
def test_int_fields_reject_float_forms(value):
    with pytest.raises(ValueError, match="^training.ntp_blocks_per_update"):
        config_from_dict(_merge({"training": {"ntp_blocks_per_update": value}}))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_committed_configs_plain_decimals(path):
    text = path.read_text()
    assert not re.search(r"\d[eE][+-]?\d", text), path
    cfg = load_config(path, overrides=RUN_DATA)
    assert cfg.data.root == "/data/root"


def _write_config(tmp_path, content) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(content))
    return path


def test_train_cli_tiny(scored_root, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    monkeypatch.setenv("SLURMD_NODENAME", "della-test")
    train = load_train_script()
    config = _write_config(tmp_path, root_config_dict(scored_root, "tst"))
    out = tmp_path / "out"

    train.main(["--config", str(config), "--out", str(out)])
    assert (out / "config.resolved.json").exists()
    assert (out / "checkpoint.pt").exists()
    lines = (out / "metrics.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    train_records = [r for r in records if r["kind"] == "train"]
    assert {r["phase"] for r in train_records} == {"grouped", "singleton"}
    assert load_config(out / "config.resolved.json") == load_config(config)

    train.main(["--config", str(config), "--out", str(out)])
    assert (out / "metrics.jsonl").read_text().splitlines() == lines

    with pytest.raises(SystemExit):
        train.main(["--config", str(config)])
    with pytest.raises(SystemExit):
        train.main(["--out", str(out)])
    capsys.readouterr()


def test_train_cli_set_overrides(scored_root, tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    monkeypatch.setenv("SLURMD_NODENAME", "della-test")
    train = load_train_script()
    content = root_config_dict(scored_root, "tst")
    del content["data"]["root"]
    config = _write_config(tmp_path, content)
    out = tmp_path / "out"
    train.main(
        [
            "--config",
            str(config),
            "--out",
            str(out),
            "--set",
            f"data.root={scored_root}",
            "--set",
            "seed=3",
        ]
    )
    resolved = load_config(out / "config.resolved.json")
    assert resolved.seed == 3
    assert resolved.data.root == str(scored_root)
    with pytest.raises(SystemExit):
        train.main(["--config", str(config), "--out", str(out), "--set", "seed"])


def test_login_guard_train(scored_root, tmp_path, monkeypatch, capsys):
    train = load_train_script()
    config = _write_config(tmp_path, root_config_dict(scored_root, "ntp"))
    out = tmp_path / "runs" / "guarded"
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(SystemExit) as error:
        train.main(["--config", str(config), "--out", str(out)])
    assert error.value.code != 0
    assert "SLURM_JOB_ID" in capsys.readouterr().err
    assert not out.exists() and not out.parent.exists()

    # An salloc shell sets SLURM_JOB_ID but not SLURMD_NODENAME, and may run on a login node;
    # sbatch and srun set both on the compute node.
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("SLURMD_NODENAME", raising=False)
    with pytest.raises(SystemExit) as error:
        train.main(["--config", str(config), "--out", str(out)])
    assert error.value.code != 0
    assert "SLURMD_NODENAME" in capsys.readouterr().err
    assert not out.exists() and not out.parent.exists()

    monkeypatch.setenv("SLURMD_NODENAME", "della-test")
    train.main(["--config", str(config), "--out", str(out), "--max-steps", "1"])
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert [job["slurm_job_id"] for job in manifest["jobs"]] == ["123"]


def test_login_guard_evaluate(scored_root, tmp_path, monkeypatch, capsys):
    train = load_train_script()
    evaluate = load_script("evaluate")
    config = _write_config(tmp_path, root_config_dict(scored_root, "ntp"))
    out = tmp_path / "run"
    train.main(
        [
            "--config",
            str(config),
            "--out",
            str(out),
            "--max-steps",
            "1",
            "--allow-local",
        ]
    )
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--run", str(out), "--split", "dev"])
    assert error.value.code != 0
    assert "SLURM_JOB_ID" in capsys.readouterr().err
    assert not (out / "eval_dev.json").exists()

    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.delenv("SLURMD_NODENAME", raising=False)
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--run", str(out), "--split", "dev"])
    assert error.value.code != 0
    assert "SLURMD_NODENAME" in capsys.readouterr().err
    assert not (out / "eval_dev.json").exists()

    monkeypatch.setenv("SLURMD_NODENAME", "della-test")
    evaluate.main(["--run", str(out), "--split", "dev"])
    assert (out / "eval_dev.json").exists()


@pytest.mark.parametrize(
    "items",
    [
        ["data.root=/a", "data={root: /b}"],
        ["data={root: /a}", "data={bos_id: 0}"],
        ["data.root=/a", "data=1"],
    ],
)
def test_train_cli_set_refuses_replacing_a_section(items):
    # A later --set of a whole section would drop the keys set before it, such as the
    # data.root a job script sets.
    train = load_train_script()
    with pytest.raises(ValueError, match="conflicts with another --set"):
        train._overrides([train._parse_set(item) for item in items])


def test_train_cli_set_merges_keys():
    train = load_train_script()
    items = ["data={root: /a}", "data.bos_id=0", "seed=1", "seed=2"]
    overrides = train._overrides([train._parse_set(item) for item in items])
    assert overrides == {"data": {"root": "/a", "bos_id": 0}, "seed": 2}
