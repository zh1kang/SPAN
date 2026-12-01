import math
from itertools import pairwise

import numpy as np
import pytest
from conftest import make_trainer, tiny_config

from span.training.budget import train_flops_per_sequence
from span.training.resolution import ResolutionSchedule, cosine_lr, wsd_lr


def test_switch_exact_at_fraction():
    schedule = ResolutionSchedule(0.3, 4, 8)
    assert schedule.phase(0.0) == "grouped"
    assert schedule.phase(0.3 - 1e-12) == "grouped"
    assert schedule.phase(0.3) == "singleton"
    assert schedule.phase(1.0) == "singleton"


def test_group_count_values():
    size4 = ResolutionSchedule(0.3, 4, 8)
    assert size4.group_count(0.0, 1024) == (256, 8)
    assert size4.group_count(0.5, 1024) == (1024, 1)
    size2 = ResolutionSchedule(0.3, 2, 4)
    assert size2.group_count(0.1, 1024) == (512, 4)
    assert size2.group_count(0.3, 1024) == (1024, 1)


def test_ntp_never_grouped():
    schedule = ResolutionSchedule(0.0, 4, 8)
    for c in np.linspace(0.0, 1.0, 101):
        assert schedule.phase(float(c)) == "singleton"
        assert schedule.group_count(float(c), 1024) == (1024, 1)


def test_step_unit_variant():
    schedule = ResolutionSchedule(0.3, 4, 8, unit="steps", total_steps=10)
    phases = [
        schedule.phase(schedule.progress(compute_fraction=0.99, step_index=i))
        for i in range(10)
    ]
    assert phases == ["grouped"] * 3 + ["singleton"] * 7
    compute = ResolutionSchedule(0.3, 4, 8)
    assert compute.progress(compute_fraction=0.25, step_index=7) == 0.25


def test_invalid_schedule_raises():
    with pytest.raises(ValueError, match="divisible"):
        ResolutionSchedule(0.3, 4, 8).group_count(0.0, 1022)
    with pytest.raises(ValueError, match="max_group_size"):
        ResolutionSchedule(0.3, 4, 3)  # K * smax = 256 * 3 < 1024
    with pytest.raises(ValueError, match="grouped_fraction"):
        ResolutionSchedule(-0.1, 4, 8)
    with pytest.raises(ValueError, match="grouped_fraction"):
        ResolutionSchedule(1.1, 4, 8)
    with pytest.raises(ValueError, match="mean_group_size"):
        ResolutionSchedule(0.3, 0, 8)
    with pytest.raises(ValueError, match="total_steps"):
        ResolutionSchedule(0.3, 4, 8, unit="steps")
    with pytest.raises(ValueError, match="total_steps"):
        ResolutionSchedule(0.3, 4, 8, unit="steps", total_steps=0)
    with pytest.raises(ValueError, match="unit"):
        ResolutionSchedule(0.3, 4, 8, unit="tokens")
    with pytest.raises(ValueError, match="progress"):
        ResolutionSchedule(0.3, 4, 8).phase(-0.5)


def test_cosine_lr_anchors():
    peak, warmup, ratio = 6e-4, 0.02, 0.1
    assert cosine_lr(0.0, peak, warmup, ratio) >= 0.0
    assert cosine_lr(1e-6, peak, warmup, ratio) > 0.0
    assert cosine_lr(warmup, peak, warmup, ratio) == pytest.approx(peak, rel=1e-12)
    assert cosine_lr(1.0, peak, warmup, ratio) == pytest.approx(peak * ratio, rel=1e-12)
    assert cosine_lr(1.7, peak, warmup, ratio) == cosine_lr(1.0, peak, warmup, ratio)

    ramp = [cosine_lr(c, peak, warmup, ratio) for c in np.linspace(0, warmup, 50)]
    assert all(b > a for a, b in pairwise(ramp))
    decay = [cosine_lr(c, peak, warmup, ratio) for c in np.linspace(warmup, 1, 500)]
    assert all(b <= a for a, b in pairwise(decay))
    assert min(decay) == pytest.approx(peak * ratio, rel=1e-12)

    # No warmup: the first evaluation point already gets the peak.
    assert cosine_lr(0.0, peak, 0.0, ratio) == pytest.approx(peak, rel=1e-12)
    with pytest.raises(ValueError):
        cosine_lr(0.5, peak, 1.0, ratio)
    with pytest.raises(ValueError):
        cosine_lr(-0.1, peak, warmup, ratio)


def test_wsd_lr_anchors():
    peak, total, warmup, ratio = 1e-3, 100, 10, 0.1

    def lr(step):
        return wsd_lr(step, total, peak, warmup, decay_fraction=0.1, min_lr_ratio=ratio)

    assert lr(0) == pytest.approx(peak / warmup) and lr(0) > 0
    ramp = [lr(s) for s in range(warmup)]
    assert all(b > a for a, b in pairwise(ramp))
    assert lr(warmup - 1) == pytest.approx(peak)
    assert all(lr(s) == peak for s in range(warmup, 90))
    # The lr of step s is evaluated at s + 1 completed steps; decay starts at 0.9 * total.
    assert lr(89) == peak
    assert lr(90) < peak
    decay = [lr(s) for s in range(89, total)]
    assert all(b < a for a, b in pairwise(decay))
    assert lr(total - 1) == pytest.approx(peak * ratio)
    assert lr(total + 50) == pytest.approx(peak * ratio)
    with pytest.raises(ValueError):
        wsd_lr(0, total, peak, 95, decay_fraction=0.1, min_lr_ratio=ratio)
    with pytest.raises(ValueError):
        wsd_lr(-1, total, peak, warmup)


def test_trainer_switch_step(tmp_path):
    cfg = tiny_config(
        "tst",
        training={"reference_source_tokens": 30 * 2 * 16},
        span={"grouped_compute_fraction": 0.3},
    )
    trainer = make_trainer(cfg, tmp_path)
    metrics = trainer.train()

    phases = [m.phase for m in metrics]
    first_singleton = phases.index("singleton")
    assert set(phases[:first_singleton]) == {"grouped"}
    assert set(phases[first_singleton:]) == {"singleton"}
    assert all(m.progress < 0.3 for m in metrics[:first_singleton])
    assert metrics[first_singleton].progress >= 0.3

    grouped_step_cost = 8 * train_flops_per_sequence(cfg.model, 4)
    assert first_singleton == math.ceil(0.3 * trainer.total_compute / grouped_step_cost)
    assert trainer.budget.grouped_optimizer_steps == first_singleton
    # Invariant 5: stop before a step that starts at fraction >= 1; overshoot < one step.
    assert metrics[-1].progress < 1.0
    assert trainer.budget.compute_fraction(trainer.total_compute) >= 1.0
    ntp_step_cost = 2 * train_flops_per_sequence(cfg.model, 16)
    assert trainer.budget.compute_flops < trainer.total_compute + ntp_step_cost
