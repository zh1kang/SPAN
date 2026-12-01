import json

import numpy as np
import pytest

from span.evaluation.diagnostics import gate, partition_diagnostics
from span.grouping.partition import Partition, QuantileTable, causal_partition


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
    json.dumps(d)

    default = partition_diagnostics(hand_partition(), T=8, bins=4)
    assert default["size_histogram"] == [1, 0, 0, 2, 0, 0, 1]


def test_partition_diagnostics_validation_and_no_forced():
    p = Partition(lengths=np.array([[2, 2, 2, 2]]), forced=None)
    d = partition_diagnostics(p, T=8, bins=4)
    assert d["forced_rate"] is None and d["forced_rate_by_bin"] is None
    assert d["first_half_group_fraction"] == 0.5
    with pytest.raises(ValueError, match="sum"):
        partition_diagnostics(p, T=9, bins=4)
    with pytest.raises(ValueError, match="bins"):
        partition_diagnostics(p, T=8, bins=8)


def test_partition_diagnostics_matches_causal_partition():
    rng = np.random.default_rng(0)
    scores = rng.random((50, 64))
    table = QuantileTable.fit(rng.random((20, 64)))
    p = causal_partition(scores, 16, 8, table, rule="budget")
    d = partition_diagnostics(p, T=64, bins=16, smax=8)
    assert d["forced_rate"] == pytest.approx(p.forced.sum() / (50 * 63))
    assert sum(d["size_histogram"]) == 50 * 16
    starts = p.starts
    assert d["first_half_group_fraction"] == pytest.approx((starts < 32).mean())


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
