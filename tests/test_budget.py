import io

import numpy as np
import pytest
import torch
from conftest import make_trainer, tiny_config

from span.model import TransformerConfig
from span.training.budget import (
    BudgetCounters,
    forward_flops,
    total_compute,
    train_flops_per_sequence,
)

DEFAULT = TransformerConfig()
DEFAULT_ARGS = (8, 512, 1536, 16384)
TINY = TransformerConfig(
    vocab_size=64, n_layers=2, d_model=32, n_heads=4, d_ff=64, max_context=16
)


def test_forward_flops_default_numbers():
    linear_1024 = 73_014_444_032
    linear_256 = 18_253_611_008
    assert forward_flops(*DEFAULT_ARGS, 1024, attention="full") == (
        linear_1024 + 17_179_869_184
    )
    assert forward_flops(*DEFAULT_ARGS, 1024, attention="causal") == (
        linear_1024 + 8_589_934_592
    )
    assert forward_flops(*DEFAULT_ARGS, 1024) == 81_604_378_624
    assert forward_flops(*DEFAULT_ARGS, 256, attention="full") == (
        linear_256 + 1_073_741_824
    )
    assert forward_flops(*DEFAULT_ARGS, 256, attention="causal") == (
        linear_256 + 536_870_912
    )

    train_1024 = train_flops_per_sequence(DEFAULT, 1024)
    assert train_1024 == 244_813_135_872
    assert isinstance(train_1024, int)
    assert train_1024 // 1024 == 239_075_328 and train_1024 % 1024 == 0
    assert train_flops_per_sequence(DEFAULT, 256) == 56_371_445_760
    assert train_flops_per_sequence(DEFAULT, 1024, attention="full") == 3 * (
        linear_1024 + 17_179_869_184
    )


def test_flops_hand_formula_tiny():
    # linear 1*4*(8*2^2 + 6*2*3) + 2*4*2*5 = 352; full attention 4*1*4^2*2 = 128.
    assert forward_flops(1, 2, 3, 5, 4, attention="full") == 352 + 128
    assert forward_flops(1, 2, 3, 5, 4, attention="causal") == 352 + 64
    with pytest.raises(ValueError, match="attention"):
        forward_flops(1, 2, 3, 5, 4, attention="sparse")
    with pytest.raises(ValueError, match="positions"):
        forward_flops(1, 2, 3, 5, 0)


def test_total_compute_pilot_budget():
    assert total_compute(DEFAULT, 200_000_000, 1024) == pytest.approx(
        4.78150656e16, rel=1e-12
    )


def test_counters_hand_checked_ntp_batch():
    counters = BudgetCounters()
    counters.record_microbatch(
        TINY,
        batch_size=3,
        positions=8,
        valid_positions=24,
        target_tokens=24,
        source_tokens=24,
        block_indices=np.array([0, 1, 2]),
        phase="singleton",
    )
    assert counters.source_tokens == 24
    assert counters.unique_source_tokens == 24
    assert counters.blocks == 3
    assert counters.executed_positions == 24
    assert counters.valid_positions == 24
    assert counters.padding_positions == 0
    assert counters.target_tokens == 24
    assert counters.microbatches == 1
    assert counters.compute_flops == 3 * train_flops_per_sequence(TINY, 8)
    assert counters.singleton_source_tokens == 24
    assert counters.grouped_source_tokens == 0


def test_counters_hand_checked_grouped_batch():
    counters = BudgetCounters()
    counters.record_microbatch(
        TINY,
        batch_size=3,
        positions=2,
        valid_positions=6,
        target_tokens=24,
        source_tokens=24,
        block_indices=np.array([5, 6, 7]),
        phase="grouped",
    )
    assert counters.executed_positions == 6
    assert counters.valid_positions == 6
    assert counters.padding_positions == 0
    assert counters.target_tokens == 24
    assert counters.source_tokens == 24
    assert counters.compute_flops == 3 * train_flops_per_sequence(TINY, 2)
    assert counters.grouped_source_tokens == 24
    assert counters.singleton_source_tokens == 0


def test_padding_counter():
    counters = BudgetCounters()
    counters.record_microbatch(
        TINY,
        batch_size=2,
        positions=5,
        valid_positions=7,
        target_tokens=7,
        source_tokens=16,
        block_indices=np.array([0, 1]),
        phase="grouped",
    )
    assert counters.executed_positions == 10
    assert counters.valid_positions == 7
    assert counters.padding_positions == 3


def test_record_microbatch_rejects_inconsistent_inputs():
    counters = BudgetCounters()
    good = {
        "batch_size": 2,
        "positions": 4,
        "valid_positions": 8,
        "target_tokens": 16,
        "source_tokens": 16,
        "block_indices": np.array([0, 1]),
        "phase": "grouped",
    }
    for key, value in [
        ("valid_positions", 9),
        ("source_tokens", 15),
        ("block_indices", np.array([0])),
        ("block_indices", np.array([-1, 0])),
        ("phase", "mixed"),
    ]:
        with pytest.raises(ValueError):
            counters.record_microbatch(TINY, **{**good, key: value})
    assert counters == BudgetCounters()


def test_unique_tokens_with_repeat():
    counters = BudgetCounters()
    for indices in ([0, 1], [1, 2]):
        counters.record_microbatch(
            TINY,
            batch_size=2,
            positions=8,
            valid_positions=16,
            target_tokens=16,
            source_tokens=16,
            block_indices=np.array(indices),
            phase="singleton",
        )
    assert counters.source_tokens == 4 * 8
    assert counters.unique_source_tokens == 3 * 8


def test_steps_and_microbatches():
    counters = BudgetCounters()
    for step, phase in enumerate(["grouped", "singleton"]):
        for micro in range(3):
            counters.record_microbatch(
                TINY,
                batch_size=1,
                positions=4,
                valid_positions=4,
                target_tokens=16,
                source_tokens=16,
                block_indices=np.array([3 * step + micro]),
                phase=phase,
            )
        counters.record_step(phase)
    assert counters.optimizer_steps == 2
    assert counters.microbatches == 6
    assert counters.grouped_optimizer_steps == 1
    assert counters.singleton_optimizer_steps == 1


def test_scorer_cost_excluded(tmp_path):
    counters = BudgetCounters()
    counters.record_microbatch(
        TINY,
        batch_size=1,
        positions=16,
        valid_positions=16,
        target_tokens=16,
        source_tokens=16,
        block_indices=np.array([0]),
        phase="singleton",
    )
    before = (counters.compute_flops, counters.compute_fraction(1e9))
    counters.record_scorer_cost(12.5, 4000, 0.75, 2048)
    counters.record_scorer_cost(0.0, 0, 0.25, 1024)
    assert (counters.compute_flops, counters.compute_fraction(1e9)) == before
    assert counters.scorer_one_time_seconds == 12.5
    assert counters.scorer_one_time_tokens == 4000
    assert counters.scorer_amortized_seconds == 1.0
    assert counters.scorer_amortized_tokens == 3072
    assert not any("scorer_flops" in name for name in counters.metrics())
    for bad in [(-1.0, 0, 0.0, 0), (0.0, -1, 0.0, 0), (0.0, 0, -1.0, 0)]:
        with pytest.raises(ValueError, match=">= 0"):
            counters.record_scorer_cost(*bad)
    with pytest.raises(TypeError):
        counters.record_scorer_cost(0.0, 1.5, 0.0, 0)

    cfg = tiny_config("span_entropy")
    plain = make_trainer(cfg, tmp_path / "a")
    charged = make_trainer(cfg, tmp_path / "b")
    for _ in range(5):
        plain.step()
        charged.step()
    charged.budget.record_scorer_cost(1e6, 10**12, 1e3, 10**9)
    for _ in range(3):
        a, b = plain.step(), charged.step()
        assert (a.phase, a.K, a.lr, a.progress) == (b.phase, b.K, b.lr, b.progress)
        assert a.loss == b.loss
    assert plain.budget.compute_flops == charged.budget.compute_flops


def test_counter_state_roundtrip():
    counters = BudgetCounters()
    counters.record_microbatch(
        TINY,
        batch_size=3,
        positions=4,
        valid_positions=12,
        target_tokens=48,
        source_tokens=48,
        block_indices=np.array([0, 9, 1000]),
        phase="grouped",
    )
    counters.record_step("grouped")
    counters.record_scorer_cost(7.25, 3, 0.5, 16)
    counters.wall_time_s = 1.5
    counters.input_time_s = 0.25

    buffer = io.BytesIO()
    torch.save(counters.state_dict(), buffer)
    buffer.seek(0)
    restored = BudgetCounters()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    assert restored == counters
    assert restored.state_dict() == counters.state_dict()

    restored.record_microbatch(
        TINY,
        batch_size=2,
        positions=4,
        valid_positions=8,
        target_tokens=32,
        source_tokens=32,
        block_indices=np.array([1000, 1001]),
        phase="grouped",
    )
    assert restored.unique_source_tokens == 4 * 16

    with pytest.raises(ValueError, match="unknown"):
        BudgetCounters().load_state_dict({**counters.state_dict(), "extra": 1})
