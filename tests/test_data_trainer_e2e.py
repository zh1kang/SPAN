"""Tiny parquet -> prepare -> scorer cache -> trainer via BlockIterator -> resume."""

import json

import data_fixtures
import numpy as np
import pytest
import torch
from conftest import config_dict, tiny_model

from span.data import BlockIterator, open_blocks
from span.data.pipeline import fit_scorer_cache, prepare
from span.data.tokenizer import BOS_ID
from span.grouping import QuantileTable
from span.grouping.scores import blocks_digest, load_score_cache
from span.training.config import config_from_dict
from span.training.trainer import BlockScores, Trainer

TRAIN_BLOCKS = "data/blocks/train_blocks.npy"


@pytest.fixture(scope="module")
def scored_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data_trainer") / "root"
    with pytest.MonkeyPatch.context() as mp:
        data_fixtures.fake_download(root, data_fixtures.tiny_corpus(), 3, mp)
    manifest = prepare(root, data_fixtures.tiny_config())
    assert manifest["capacity"]["pass"]
    fit_scorer_cache(root, shard_blocks=7)
    return root


def open_stream(root) -> BlockIterator:
    manifest = json.loads((root / "data" / "prepare_manifest.json").read_text())
    return BlockIterator(
        open_blocks(root / TRAIN_BLOCKS), manifest["files"][TRAIN_BLOCKS]
    )


def load_scores(root) -> BlockScores:
    """Verified float16 entropy rows of every cached train block, by global block index."""
    index = json.loads((root / "scorer" / "score_cache" / "index.json").read_text())
    blocks = open_blocks(root / TRAIN_BLOCKS)
    rows = []
    for shard in index["shards"]:
        start, stop = shard["rows"]
        cached = load_score_cache(
            root / "scorer" / "score_cache" / shard["file"],
            scorer_hash=index["scorer_hash"],
            blocks_digest=blocks_digest(np.asarray(blocks[start:stop])),
        )
        rows.append(cached.entropy)
    array = np.concatenate(rows)
    assert array.shape == blocks.shape
    table = QuantileTable(np.load(root / "scorer" / "quantile_table.npy"))
    return BlockScores(array=array, table=table, identity=index["scorer_hash"])


def run_config(root, arm):
    cfg = data_fixtures.tiny_config()
    data = {
        "blocks_path": str(root / TRAIN_BLOCKS),
        "bos_id": BOS_ID,
        "scores_path": None,
        "quantile_table_path": None,
        "scorer_identity": None,
        "hist_pool_path": None,
    }
    if arm == "span_entropy":
        data.update(
            scores_path=str(root / "scorer" / "score_cache"),
            quantile_table_path=str(root / "scorer" / "quantile_table.npy"),
            scorer_identity=load_scores(root).identity,
        )
    raw = config_dict(arm, data=data)
    raw["model"].update(vocab_size=cfg.vocab_size, max_context=cfg.block_size)
    raw["training"]["source_block_size"] = cfg.block_size
    return config_from_dict(raw)


def make(root, cfg, model_seed=0):
    scores = load_scores(root) if cfg.arm == "span_entropy" else None
    model = tiny_model(cfg, model_seed)
    return model, open_stream(root), scores


@pytest.mark.parametrize("arm", ["ntp", "span_entropy"])
def test_prepared_data_trains_and_resumes(scored_root, arm, tmp_path):
    root = scored_root
    cfg = run_config(root, arm)
    model, stream, scores = make(root, cfg)
    uninterrupted = Trainer(cfg, model, stream, tmp_path / "a", scores)
    expected = [uninterrupted.step() for _ in range(3)]
    assert all(np.isfinite(m.loss) for m in expected)
    if arm == "span_entropy":
        assert [m.phase for m in expected] == ["grouped"] * 3

    model, stream, scores = make(root, cfg)
    first = Trainer(cfg, model, stream, tmp_path / "b", scores)
    head = [first.step() for _ in range(2)]
    first.save_checkpoint()
    state = first.stream.state_dict()
    file_hash = json.loads((root / "data" / "prepare_manifest.json").read_text())[
        "files"
    ][TRAIN_BLOCKS]
    assert state["file_hash"] == file_hash and state["cursor"] > 0
    del first

    model, stream, scores = make(root, cfg, model_seed=99)
    resumed = Trainer.resume(cfg, model, stream, tmp_path / "b", scores)
    assert resumed.stream.state_dict() == state
    tail = resumed.step()
    for a, b in zip(expected, [*head, tail]):
        assert a.loss == b.loss and a.lr == b.lr and a.grad_norm == b.grad_norm
    assert resumed.stream.state_dict() == uninterrupted.stream.state_dict()
    for p, q in zip(resumed.model.parameters(), uninterrupted.model.parameters()):
        assert torch.equal(p, q)
