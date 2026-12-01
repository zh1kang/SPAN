"""Run-time data wiring: verified streams, score caches, scorer cost, data identity."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from conftest import root_config_dict, tiny_model

from span.data import BlockIterator, PackedIterator, SplitTokens, open_blocks
from span.data.manifests import sha256_file
from span.data.pipeline import (
    check_tokenizer,
    data_identity,
    load_train_scores,
    open_eval_split,
    open_train_stream,
    scorer_cost,
)
from span.data.tokenizer import BOS_ID
from span.grouping import QuantileTable
from span.grouping.scores import load_scorer, score_blocks
from span.training.budget import ScorerCost
from span.training.config import config_from_dict, score_signal
from span.training.trainer import CHECKPOINT_NAME, BlockScores, Trainer

REPO = Path(__file__).resolve().parents[1]
TRAIN_BLOCKS = "data/blocks/train_blocks.npy"
TRAIN_PACKED = "data/blocks/train_packed.npy"
T = 16
TIMING = ("wall_time_s", "input_time_s")


def manifest(root) -> dict:
    return json.loads((root / "data" / "prepare_manifest.json").read_text())


def index_of(root) -> dict:
    return json.loads((root / "scorer" / "score_cache" / "index.json").read_text())


def copy_root(root, tmp_path) -> Path:
    out = tmp_path / "root"
    shutil.copytree(root, out)
    return out


def flip_byte(path: Path, offset: int = -1) -> None:
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))


def test_open_train_stream_verifies_hash(scored_root):
    stream = open_train_stream(scored_root, "blocks", T)
    assert isinstance(stream, BlockIterator)
    expected = manifest(scored_root)["files"][TRAIN_BLOCKS]
    assert stream.state_dict() == {"cursor": 0, "file_hash": expected}
    indices, tokens = stream.next_blocks(3)
    rows = np.asarray(open_blocks(scored_root / TRAIN_BLOCKS)[:3])
    np.testing.assert_array_equal(indices, [0, 1, 2])
    np.testing.assert_array_equal(tokens, rows)
    with pytest.raises(ValueError, match="window"):
        open_train_stream(scored_root, "blocks", T * 2)
    with pytest.raises(ValueError, match="stream"):
        open_train_stream(scored_root, "docs", T)


def test_open_train_stream_refuses_tampered_blocks(scored_root, tmp_path):
    root = copy_root(scored_root, tmp_path)
    flip_byte(root / TRAIN_BLOCKS)
    with pytest.raises(ValueError, match="train_blocks.npy.*prepare_manifest.json"):
        open_train_stream(root, "blocks", T)


def test_open_train_stream_packed(scored_root, tmp_path):
    stream = open_train_stream(scored_root, "packed", T)
    assert isinstance(stream, PackedIterator)
    assert (
        stream.state_dict()["file_hash"] == manifest(scored_root)["files"][TRAIN_PACKED]
    )
    _, tokens = stream.next_blocks(4)
    assert tokens.shape == (4, T)
    packed = np.load(scored_root / TRAIN_PACKED)
    np.testing.assert_array_equal(tokens.reshape(-1), packed[: 4 * T])

    root = copy_root(scored_root, tmp_path)
    flip_byte(root / TRAIN_PACKED)
    with pytest.raises(ValueError, match="train_packed.npy.*prepare_manifest.json"):
        open_train_stream(root, "packed", T)


def test_load_train_scores_matches_rows(scored_root):
    index = index_of(scored_root)
    array, levels, loaded = load_train_scores(
        scored_root, "entropy", index["scorer_hash"]
    )
    blocks = np.asarray(open_blocks(scored_root / TRAIN_BLOCKS))
    assert loaded == index
    assert array.shape == blocks.shape and array.dtype == np.float16
    np.testing.assert_array_equal(
        levels, np.load(scored_root / "scorer" / "quantile_table.npy")
    )
    scorer = load_scorer(scored_root / "scorer" / "scorer.npz")
    for i in (0, 6, 7, len(blocks) - 1):  # rows on both sides of a shard edge
        expected = score_blocks(scorer, blocks[i : i + 1]).entropy.astype(np.float16)
        np.testing.assert_array_equal(array[i], expected[0])


def _write_config(tmp_path, content) -> Path:
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(content))
    return path


def test_score_arm_requires_matching_scorer_hash(scored_root, tmp_path):
    with pytest.raises(ValueError, match="scorer_hash"):
        load_train_scores(scored_root, "entropy", "other")

    content = root_config_dict(scored_root, "span_entropy")
    content["data"]["scorer_identity"] = "other"
    config = _write_config(tmp_path, content)
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "train.py")]
        + ["--config", str(config), "--out", str(out), "--allow-local"],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    assert result.returncode != 0
    assert "scorer_hash" in result.stderr
    assert not (out / CHECKPOINT_NAME).exists()


def _rewrite_index(root, **changes):
    path = root / "scorer" / "score_cache" / "index.json"
    index = json.loads(path.read_text())
    index.update(changes)
    path.write_text(json.dumps(index))
    return index


@pytest.mark.parametrize(
    "tamper, message",
    [
        ("shard", "sha256"),
        ("table", "quantile_table"),
        ("train_blocks_sha256", "train_blocks_sha256"),
        ("tokenizer_hash", "tokenizer_hash"),
        ("gap", "rows"),
        ("overlap", "rows"),
        ("blocks", "train_blocks.npy"),
    ],
)
def test_score_cache_tamper_refused(scored_root, tmp_path, tamper, message):
    root = copy_root(scored_root, tmp_path)
    cache = root / "scorer" / "score_cache"
    index = index_of(root)
    if tamper == "shard":
        flip_byte(cache / index["shards"][1]["file"], 100)
    elif tamper == "table":
        flip_byte(root / "scorer" / "quantile_table.npy")
    elif tamper in ("train_blocks_sha256", "tokenizer_hash"):
        _rewrite_index(root, **{tamper: "0" * 64})
    elif tamper == "gap":
        _rewrite_index(root, shards=index["shards"][:1] + index["shards"][2:])
    elif tamper == "overlap":
        shards = [dict(s) for s in index["shards"]]
        shards[1]["rows"] = [shards[1]["rows"][0] - 1, shards[1]["rows"][1]]
        _rewrite_index(root, shards=shards)
    else:
        flip_byte(root / TRAIN_BLOCKS)
    with pytest.raises(ValueError, match=message):
        load_train_scores(root, "entropy", index["scorer_hash"])


def test_partial_score_cache_refused(scored_root, tmp_path):
    # fit_scorer --num-blocks writes a cache of the first rows (for diagnostics); a score arm
    # may read any train row, so training needs every row before the first step.
    from span.data.pipeline import fit_scorer_cache

    root = copy_root(scored_root, tmp_path)
    rows = len(open_blocks(root / TRAIN_BLOCKS))
    shutil.rmtree(root / "scorer")
    fit_scorer_cache(root, num_blocks=rows - 3, shard_blocks=7)
    index = index_of(root)
    with pytest.raises(ValueError, match=f"covers {rows - 3} of {rows} train rows"):
        load_train_scores(root, "entropy", index["scorer_hash"])

    content = root_config_dict(root, "span_entropy")
    content["data"]["scorer_identity"] = index["scorer_hash"]
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "train.py")]
        + ["--config", str(_write_config(tmp_path, content)), "--out", str(out)]
        + ["--allow-local"],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(REPO)},
    )
    assert result.returncode != 0
    assert "train rows" in result.stderr
    assert not out.exists()


@pytest.mark.parametrize("arm", ["span_surprise", "span_repetition"])
def test_surprise_and_repetition_refused(scored_root, arm):
    cfg = config_from_dict(root_config_dict(scored_root, arm))
    signal = score_signal(cfg)
    assert signal in ("lagged_surprise", "novelty")
    with pytest.raises(ValueError, match="no quantile table for signal"):
        load_train_scores(scored_root, signal, cfg.data.scorer_identity)


def test_bos_and_vocab_checked(scored_root, tmp_path):
    check_tokenizer(scored_root, BOS_ID, 300)
    with pytest.raises(ValueError, match="data.bos_id"):
        check_tokenizer(scored_root, BOS_ID + 1, 300)
    with pytest.raises(ValueError, match="model.vocab_size"):
        check_tokenizer(scored_root, BOS_ID, 301)

    import importlib.util

    spec = importlib.util.spec_from_file_location("train", REPO / "scripts/train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    for section, key, value in [("data", "bos_id", 2), ("model", "vocab_size", 299)]:
        content = root_config_dict(scored_root, "ntp")
        content[section][key] = value
        out = tmp_path / f"{key}_out"
        with pytest.raises(ValueError, match=f"{section}.{key}"):
            train.main(
                ["--config", str(_write_config(tmp_path, content)), "--out", str(out)]
                + ["--allow-local"]
            )
        assert not out.exists()


def test_data_identity_fields(scored_root, tmp_path):
    m = manifest(scored_root)
    ntp = data_identity(scored_root, "blocks", None)
    assert ntp["train_stream_file"] == TRAIN_BLOCKS
    assert ntp["train_stream_sha256"] == m["files"][TRAIN_BLOCKS]
    assert ntp["tokenizer_hash"] == m["tokenizer_hash"]
    assert ntp["prepare_config_hash"] == m["config_hash"]
    assert ntp["revision"] == m["revision"]
    assert "scorer_hash" not in ntp
    packed = data_identity(scored_root, "packed", None)
    assert packed["train_stream_sha256"] == m["files"][TRAIN_PACKED]

    index = index_of(scored_root)
    scored = data_identity(scored_root, "blocks", "entropy")
    assert scored["scorer_hash"] == index["scorer_hash"]
    assert scored["normalizer_hash"] == index["normalizer_hash"]
    assert scored["quantile_table_sha256"] == index["quantile_table_sha256"]
    assert scored["score_cache_index_sha256"] == sha256_file(
        scored_root / "scorer" / "score_cache" / "index.json"
    )
    pool = tmp_path / "pool.npy"
    np.save(pool, np.full((4, 4), 4, dtype=np.int64))
    hist = data_identity(scored_root, "blocks", None, hist_pool_path=pool)
    assert hist["hist_pool_sha256"] == sha256_file(pool)


def test_open_eval_split(scored_root, tmp_path):
    tokens, byte_lengths = open_eval_split(scored_root, "test")
    assert isinstance(tokens, SplitTokens)
    assert byte_lengths.shape == (300,) and byte_lengths[BOS_ID] == 0
    assert tokens.num_docs == len(
        json.loads((scored_root / "data/splits/test.json").read_text())["doc_ids"]
    )
    with pytest.raises(ValueError, match="split"):
        open_eval_split(scored_root, "train")
    root = copy_root(scored_root, tmp_path)
    flip_byte(root / "data/blocks/test/tokens.u16")
    with pytest.raises(ValueError, match="tokens.u16.*prepare_manifest.json"):
        open_eval_split(root, "test")


def _run_inputs(root, cfg, with_cost=True):
    signal = score_signal(cfg)
    kwargs = {"data_identity": data_identity(root, cfg.data.stream, signal)}
    if signal is not None:
        array, levels, index = load_train_scores(root, signal, cfg.data.scorer_identity)
        kwargs["scores"] = BlockScores(
            array, QuantileTable(levels), index["scorer_hash"]
        )
        if with_cost:
            kwargs["scorer_cost"] = scorer_cost(index)
    stream = open_train_stream(root, cfg.data.stream, T)
    return stream, kwargs


def test_scorer_cost_from_index(scored_root):
    index = index_of(scored_root)
    cost = scorer_cost(index)
    raw = index["scorer_cost"]
    assert cost == ScorerCost(
        one_time_seconds=raw["fit_seconds"] + raw["calibration_seconds"],
        one_time_tokens=raw["fit_tokens"] + raw["calibration_scored_tokens"],
        seconds_per_block=raw["train_seconds"] / index["num_blocks"],
        T=T,
    )


def test_scorer_cost_recorded(scored_root, tmp_path):
    cfg = config_from_dict(root_config_dict(scored_root, "span_entropy"))
    cost = scorer_cost(index_of(scored_root))
    stream, kwargs = _run_inputs(scored_root, cfg)
    charged = Trainer(cfg, tiny_model(cfg), stream, tmp_path / "a", **kwargs)
    assert charged.budget.scorer_one_time_seconds == cost.one_time_seconds
    assert charged.budget.scorer_one_time_tokens == cost.one_time_tokens
    assert charged.budget.scorer_amortized_tokens == 0
    steps = [charged.step() for _ in range(3)]
    assert [m.phase for m in steps] == ["grouped"] * 3
    n_update = steps[0].update_blocks
    assert n_update == 8
    budget = charged.budget
    assert budget.scorer_one_time_seconds == cost.one_time_seconds
    assert budget.scorer_one_time_tokens == cost.one_time_tokens
    assert budget.scorer_amortized_seconds == pytest.approx(
        3 * n_update * cost.seconds_per_block, rel=1e-12
    )
    assert budget.scorer_amortized_tokens == 3 * n_update * T

    stream, kwargs = _run_inputs(scored_root, cfg, with_cost=False)
    plain = Trainer(cfg, tiny_model(cfg), stream, tmp_path / "b", **kwargs)
    for _ in range(3):
        plain.step()
    assert plain.budget.compute_flops == budget.compute_flops
    assert plain.budget.scorer_one_time_seconds == 0.0

    # The singleton phase reads no scores and adds no amortized scorer cost.
    rest = charged.train()
    grouped_blocks = sum(m.update_blocks for m in steps + rest if m.phase == "grouped")
    assert any(m.phase == "singleton" for m in rest)
    assert charged.budget.scorer_amortized_tokens == grouped_blocks * T

    ntp_cfg = config_from_dict(root_config_dict(scored_root, "ntp"))
    stream, kwargs = _run_inputs(scored_root, ntp_cfg)
    ntp = Trainer(ntp_cfg, tiny_model(ntp_cfg), stream, tmp_path / "c", **kwargs)
    ntp.train()
    for name in (
        "scorer_one_time_seconds",
        "scorer_one_time_tokens",
        "scorer_amortized_seconds",
        "scorer_amortized_tokens",
    ):
        assert getattr(ntp.budget, name) == 0, name
    with pytest.raises(ValueError, match="scorer_cost"):
        Trainer(
            ntp_cfg,
            tiny_model(ntp_cfg),
            stream,
            tmp_path / "d",
            **kwargs,
            scorer_cost=cost,
        )


def test_scorer_cost_not_double_counted_on_resume(scored_root, tmp_path):
    cfg = config_from_dict(root_config_dict(scored_root, "span_entropy"))
    stream, kwargs = _run_inputs(scored_root, cfg)
    uninterrupted = Trainer(cfg, tiny_model(cfg), stream, tmp_path / "a", **kwargs)
    for _ in range(3):
        uninterrupted.step()

    stream, kwargs = _run_inputs(scored_root, cfg)
    first = Trainer(cfg, tiny_model(cfg), stream, tmp_path / "b", **kwargs)
    for _ in range(2):
        first.step()
    first.save_checkpoint()
    stream, kwargs = _run_inputs(scored_root, cfg)
    resumed = Trainer.resume(cfg, tiny_model(cfg, 99), stream, tmp_path / "b", **kwargs)
    resumed.step()
    a, b = uninterrupted.budget.state_dict(), resumed.budget.state_dict()
    for key in TIMING:
        a.pop(key), b.pop(key)
    assert a == b
    for p, q in zip(uninterrupted.model.parameters(), resumed.model.parameters()):
        assert torch.equal(p, q)


def test_trainer_rejects_identity_of_another_stream(scored_root, tmp_path):
    cfg = config_from_dict(root_config_dict(scored_root, "ntp"))
    stream = open_train_stream(scored_root, "blocks", T)
    identity = data_identity(scored_root, "packed", None)
    with pytest.raises(ValueError, match="train_stream_sha256"):
        Trainer(cfg, tiny_model(cfg), stream, tmp_path, data_identity=identity)
    with pytest.raises(ValueError, match="data_identity"):
        Trainer(cfg, tiny_model(cfg), stream, tmp_path)
