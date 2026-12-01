import json

import numpy as np
import pytest

from span.evaluation.diagnostics import gate, partition_diagnostics
from span.grouping.partition import RULES, Partition, QuantileTable, causal_partition


def hand_partition():
    forced = np.zeros((2, 8), dtype=bool)
    forced[0, 7] = True
    forced[1, [1, 6, 7]] = True
    return Partition(lengths=np.array([[4, 4], [1, 7]]), forced=forced)


def test_partition_diagnostics_hand_checked():
    d = partition_diagnostics(hand_partition(), T=8, bins=4, smax=8)
    assert d["blocks"] == 2 and d["K"] == 2 and d["T"] == 8 and d["bins"] == 4
    assert d["first_half_group_fraction"] == pytest.approx(0.75)
    assert d["forced_rate"] == pytest.approx(4 / 14)
    assert d["forced_rate_by_bin"] == pytest.approx([0.5, 0.0, 0.0, 0.75])
    assert d["mean_group_size_by_bin"] == [4.0, None, 4.0, None]
    assert d["boundary_density_by_bin"] == pytest.approx([0.75, 0.0, 0.25, 0.0])
    assert d["size_histogram"] == [1, 0, 0, 2, 0, 0, 1, 0]
    # Forced decisions: block 0 at t=7 (append; starts 0, 4), block 1 at t=1 (split; starts
    # 0, 1), t=6 and t=7 (appends).
    assert d["forced_count"] == 4
    assert d["forced_count_by_bin"] == [1, 0, 0, 3]
    assert d["forced_split_count"] == 1 and d["forced_append_count"] == 3
    assert d["forced_split_count_by_bin"] == [1, 0, 0, 0]
    assert d["forced_append_count_by_bin"] == [0, 0, 0, 3]
    json.dumps(d)

    default = partition_diagnostics(hand_partition(), T=8, bins=4)
    assert default["size_histogram"] == [1, 0, 0, 2, 0, 0, 1]


def test_partition_diagnostics_validation_and_no_forced():
    p = Partition(lengths=np.array([[2, 2, 2, 2]]), forced=None)
    d = partition_diagnostics(p, T=8, bins=4)
    assert d["forced_rate"] is None and d["forced_rate_by_bin"] is None
    for key in (
        "forced_count",
        "forced_count_by_bin",
        "forced_split_count",
        "forced_append_count",
        "forced_split_count_by_bin",
        "forced_append_count_by_bin",
    ):
        assert d[key] is None, key
    assert d["first_half_group_fraction"] == 0.5
    with pytest.raises(ValueError, match="sum"):
        partition_diagnostics(p, T=9, bins=4)
    with pytest.raises(ValueError, match="bins"):
        partition_diagnostics(p, T=8, bins=8)


@pytest.mark.parametrize("rule", RULES)
def test_partition_diagnostics_matches_causal_partition(rule):
    rng = np.random.default_rng(0)
    scores = rng.random((50, 64))
    table = QuantileTable.fit(rng.random((20, 64)))
    p = causal_partition(scores, 16, 8, table, rule=rule)
    d = partition_diagnostics(p, T=64, bins=16, smax=8)
    assert d["forced_rate"] == pytest.approx(p.forced.sum() / (50 * 63))
    assert sum(d["size_histogram"]) == 50 * 16
    starts = p.starts
    assert d["first_half_group_fraction"] == pytest.approx((starts < 32).mean())
    assert d["forced_count"] == p.forced.sum() > 0
    assert d["forced_split_count"] + d["forced_append_count"] == d["forced_count"]
    assert sum(d["forced_count_by_bin"]) == d["forced_count"]
    is_start = np.zeros(p.forced.shape, bool)
    np.put_along_axis(is_start, starts, True, axis=1)
    assert d["forced_split_count"] == (p.forced & is_start).sum()
    position_bin = np.arange(64) * 16 // 64
    np.testing.assert_array_equal(
        d["forced_split_count_by_bin"],
        np.bincount(position_bin, (p.forced & is_start).sum(0), minlength=16),
    )
    np.testing.assert_array_equal(
        np.add(d["forced_split_count_by_bin"], d["forced_append_count_by_bin"]),
        d["forced_count_by_bin"],
    )
    assert all(isinstance(x, int) for x in d["forced_count_by_bin"])


def test_gate_thresholds():
    def diag(first_half, forced):
        return {"first_half_group_fraction": first_half, "forced_rate": forced}

    assert gate(diag(0.55, 0.15))["pass"] is True
    assert gate(diag(0.5, 0.1))["pass"] is True
    assert gate(diag(0.5501, 0.1))["pass"] is False
    assert gate(diag(0.5, 0.1501))["pass"] is False
    result = gate(diag(0.6, 0.2), first_half_max=0.7, forced_max=0.25)
    assert result["pass"] is True
    assert result["thresholds"] == {"first_half_max": 0.7, "forced_max": 0.25}
    assert result["values"] == {"first_half_group_fraction": 0.6, "forced_rate": 0.2}
    assert result["checks"] == {"first_half": True, "forced": True}
