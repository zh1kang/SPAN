"""Tiny parquet -> prepare -> scorer cache -> trainer via the library loaders -> resume."""

import json

import numpy as np
import pytest
import torch
from conftest import root_config_dict, tiny_model

from span.data.pipeline import (
    data_identity,
    load_train_scores,
    open_train_stream,
    scorer_cost,
)
from span.grouping import QuantileTable
from span.training.config import config_from_dict, score_signal
from span.training.trainer import BlockScores, Trainer

TRAIN_BLOCKS = "data/blocks/train_blocks.npy"


def make(root, cfg, model_seed=0):
    """Model, verified stream, and trainer keywords of a run on the prepared root."""
    signal = score_signal(cfg)
    kwargs = {"data_identity": data_identity(root, cfg.data.stream, signal)}
    if signal is not None:
        array, levels, index = load_train_scores(root, signal, cfg.data.scorer_identity)
        kwargs["scores"] = BlockScores(
            array=array, table=QuantileTable(levels), identity=index["scorer_hash"]
        )
        kwargs["scorer_cost"] = scorer_cost(index)
    stream = open_train_stream(root, cfg.data.stream, cfg.training.source_block_size)
    return tiny_model(cfg, model_seed), stream, kwargs


@pytest.mark.parametrize("arm", ["ntp", "span_entropy"])
def test_prepared_data_trains_and_resumes(scored_root, arm, tmp_path):
    root = scored_root
    cfg = config_from_dict(root_config_dict(root, arm))
    model, stream, kwargs = make(root, cfg)
    uninterrupted = Trainer(cfg, model, stream, tmp_path / "a", **kwargs)
    expected = [uninterrupted.step() for _ in range(3)]
    assert all(np.isfinite(m.loss) for m in expected)
    if arm == "span_entropy":
        assert [m.phase for m in expected] == ["grouped"] * 3

    model, stream, kwargs = make(root, cfg)
    first = Trainer(cfg, model, stream, tmp_path / "b", **kwargs)
    head = [first.step() for _ in range(2)]
    first.save_checkpoint()
    state = first.stream.state_dict()
    file_hash = json.loads((root / "data" / "prepare_manifest.json").read_text())[
        "files"
    ][TRAIN_BLOCKS]
    assert state["file_hash"] == file_hash and state["cursor"] > 0
    del first

    model, stream, kwargs = make(root, cfg, model_seed=99)
    resumed = Trainer.resume(cfg, model, stream, tmp_path / "b", **kwargs)
    assert resumed.stream.state_dict() == state
    tail = resumed.step()
    for a, b in zip(expected, [*head, tail]):
        assert a.loss == b.loss and a.lr == b.lr and a.grad_norm == b.grad_norm
    assert resumed.stream.state_dict() == uninterrupted.stream.state_dict()
    for p, q in zip(resumed.model.parameters(), uninterrupted.model.parameters()):
        assert torch.equal(p, q)
