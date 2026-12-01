import math
import random

import numpy as np
import pytest
import torch
from conftest import arm_inputs, block_tokens, make_trainer, tiny_config, tiny_model

from span.data import ArrayBlockStream
from span.training.budget import train_flops_per_sequence
from span.training.trainer import CHECKPOINT_NAME, Trainer


def grouped_steps(trainer):
    cost = 8 * train_flops_per_sequence(trainer.cfg.model, 4)
    return math.ceil(0.5 * trainer.total_compute / cost)


def optimizer_tensors(trainer):
    return [
        value
        for group in trainer.optimizer.param_groups
        for p in group["params"]
        for value in trainer.optimizer.state[p].values()
    ]


def comparable_budget(trainer):
    state = trainer.budget.state_dict()
    state.pop("wall_time_s")
    state.pop("input_time_s")
    return state


def resume(cfg, out_dir, **kwargs):
    model = tiny_model(cfg, seed=99)  # a different init; resume must overwrite it
    stream = ArrayBlockStream(block_tokens())
    return Trainer.resume(
        cfg, model, stream, out_dir, **{**arm_inputs(cfg.arm), **kwargs}
    )


@pytest.mark.parametrize("arm", ["random_exact", "span_entropy"])
@pytest.mark.parametrize("where", ["inside_grouped", "at_switch"])
def test_resume_bit_identical(arm, where, tmp_path):
    cfg = tiny_config(arm)
    uninterrupted = make_trainer(cfg, tmp_path / "a")
    g = grouped_steps(uninterrupted)
    n = g - 3 if where == "inside_grouped" else g
    assert n >= 1
    a_metrics = [uninterrupted.step() for _ in range(n + 2)]

    first = make_trainer(cfg, tmp_path / "b")
    for _ in range(n):
        first.step()
    first.save_checkpoint()
    del first

    resumed = resume(cfg, tmp_path / "b")
    assert resumed.budget.optimizer_steps == n
    b_metrics = [resumed.step() for _ in range(2)]
    expected_phases = (
        ["grouped", "grouped"] if where == "inside_grouped" else ["singleton"] * 2
    )
    assert [m.phase for m in b_metrics] == expected_phases
    for a, b in zip(a_metrics[n:], b_metrics):
        assert a.loss == b.loss
        assert a.lr == b.lr and a.grad_norm == b.grad_norm
    assert resumed.stream.state_dict() == uninterrupted.stream.state_dict()
    assert comparable_budget(resumed) == comparable_budget(uninterrupted)
    for p, q in zip(resumed.model.parameters(), uninterrupted.model.parameters()):
        assert torch.equal(p, q)
    for p, q in zip(optimizer_tensors(resumed), optimizer_tensors(uninterrupted)):
        assert torch.equal(p, q)


def draws():
    return (random.random(), float(np.random.random()), torch.rand(3).tolist())


def seed_globals():
    random.seed(5)
    np.random.seed(5)
    torch.manual_seed(5)


def test_rng_state_restored(tmp_path):
    cfg = tiny_config("random_exact")
    seed_globals()
    uninterrupted = make_trainer(cfg, tmp_path / "a")
    seed_globals()
    for _ in range(3):
        uninterrupted.step()
    expected = draws()

    seed_globals()
    first = make_trainer(cfg, tmp_path / "b")
    seed_globals()
    for _ in range(3):
        first.step()
    first.save_checkpoint()
    draws()  # move every generator away from the saved state
    draws()
    resume(cfg, tmp_path / "b")
    assert draws() == expected


def test_resume_rejects_mismatch(tmp_path):
    cfg = tiny_config("span_entropy")
    trainer = make_trainer(cfg, tmp_path)
    trainer.step()
    trainer.save_checkpoint()

    changed = tiny_config("span_entropy", training={"peak_lr": 1e-3})
    with pytest.raises(ValueError, match="config hash"):
        resume(changed, tmp_path)
    scores = arm_inputs("span_entropy")["scores"]
    other = type(scores)(scores.array, scores.table, "another-scorer")
    with pytest.raises(ValueError, match="scorer identity"):
        resume(cfg, tmp_path, scores=other)
    assert resume(cfg, tmp_path).budget.optimizer_steps == 1


def test_checkpoint_atomic(tmp_path, monkeypatch):
    cfg = tiny_config("tst")
    trainer = make_trainer(cfg, tmp_path)
    trainer.step()
    trainer.save_checkpoint()
    trainer.step()

    def failing_save(obj, handle, *args, **kwargs):
        handle.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        trainer.save_checkpoint()
    monkeypatch.undo()

    assert sorted(p.name for p in tmp_path.iterdir() if "checkpoint" in p.name) == [
        CHECKPOINT_NAME
    ]
    restored = resume(cfg, tmp_path)
    assert restored.budget.optimizer_steps == 1
    assert restored.stream.state_dict()["cursor"] == 8
