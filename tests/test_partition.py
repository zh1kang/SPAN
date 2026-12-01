import inspect
import itertools
from functools import cache

import numpy as np
import pytest
import torch

from span.grouping import (
    FEEDBACK_GAIN,
    P_MIN,
    RULES,
    Partition,
    QuantileTable,
    causal_partition,
    derangement,
    fixed_partition,
    group_ids_from_lengths,
    random_exact_partition,
    random_hist_partition,
    span_shuffled_partition,
)
from span.training import build_group_batch

BOS = 1
V = 64


def ref_partition_causal(scores, K, max_size, quantile, rate_fn=None):
    """SPAN.md 5.3 pseudo-code as written; also returns the per-position forced flags.

    rate_fn(t, b) replaces the budget rate (K - b) / (T - t) for the feedback rule; the rates
    used at each decision are returned too.
    """
    T = len(scores)
    assert 1 <= K <= T <= K * max_size
    starts, forced, rates = [0], [False], [None]
    b, s = 1, 1

    def feasible(b_new, s_new, remaining):
        g = K - b_new
        return (
            0 <= g
            and 1 <= s_new <= max_size
            and g <= remaining <= max_size - s_new + g * max_size
        )

    for t in range(1, T):
        remaining = T - t - 1
        can_append = feasible(b, s + 1, remaining)
        can_split = feasible(b + 1, 1, remaining)
        assert can_append or can_split
        forced.append(not (can_append and can_split))
        rate = (K - b) / (T - t) if rate_fn is None else rate_fn(t, b)
        rates.append(rate)
        prefer_split = max(scores[t], scores[t - 1]) >= quantile(rate)
        if can_split and (prefer_split or not can_append):
            starts.append(t)
            b, s = b + 1, 1
        else:
            s += 1
    assert len(starts) == K
    lengths = np.diff(np.array(starts + [T]))
    return lengths, np.array(forced), rates


def feedback_rate(t, b, K, T, gain):
    """SPAN.md 5.3 feedback rate, one decision at a time; f_t = 0."""
    base = (K - b) / (T - t)
    e = b - K * t / T
    return min(max(base * np.exp(-gain * e / np.sqrt(K)), P_MIN), 1.0)


def ref_rows(scores, K, smax, table, rule, gain=FEEDBACK_GAIN):
    T = scores.shape[1]
    rate_fn = None
    if rule == "feedback":
        rate_fn = lambda t, b: feedback_rate(t, b, K, T, gain)
    elif rule == "fixed":
        rate_fn = lambda t, b: K / T
    quantile = lambda rate: table.threshold(rate)
    return [
        ref_partition_causal(list(row), K, smax, quantile, rate_fn) for row in scores
    ]


def ref_batch(scores, K, smax, table, rule, gain=FEEDBACK_GAIN):
    rows = ref_rows(scores, K, smax, table, rule, gain)
    return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])


def check_invariants(p, T, K, smax):
    assert isinstance(p, Partition)
    assert p.lengths.dtype == np.int64 and p.lengths.ndim == 2
    assert p.lengths.shape[1] == K
    assert (p.lengths >= 1).all() and (p.lengths <= smax).all()
    assert (p.lengths.sum(1) == T).all()
    starts = p.starts
    assert starts.dtype == np.int64 and starts.shape == p.lengths.shape
    assert (starts[:, 0] == 0).all()
    assert (np.diff(starts, axis=1) > 0).all()
    assert (starts[:, 1:] == starts[:, :-1] + p.lengths[:, :-1]).all()
    if p.forced is not None:
        assert p.forced.dtype == np.bool_ and p.forced.shape == (len(p.lengths), T)
        assert not p.forced[:, 0].any()
        assert (p.forced_count == p.forced.sum(1)).all()


def fit_table(rng, n=512, T=256, num_levels=4097):
    return QuantileTable.fit(rng.random((n, T)), num_levels)


@pytest.fixture(scope="module")
def uniform_table():
    return fit_table(np.random.default_rng(100), n=1024, T=1024)


@cache
def valid_vectors(T, K, smax):
    return [v for v in itertools.product(range(1, smax + 1), repeat=K) if sum(v) == T]


@cache
def feasible_prefixes(T, K, smax):
    """Set of (t, starts <= t) over all valid length vectors."""
    out = set()
    for v in valid_vectors(T, K, smax):
        starts = np.concatenate([[0], np.cumsum(v)[:-1]]).tolist()
        for t in range(T):
            out.add((t, frozenset(x for x in starts if x <= t)))
    return out


def oracle_check(lengths, forced, T, K, smax):
    """Brute force: action feasible iff some valid vector extends the prefix with it."""
    prefixes = feasible_prefixes(T, K, smax)
    for row, frow in zip(lengths, forced):
        starts = set(np.concatenate([[0], np.cumsum(row)[:-1]]).tolist())
        count = 0
        for t in range(1, T):
            before = frozenset(x for x in starts if x < t)
            can_append = (t, before) in prefixes
            can_split = (t, before | {t}) in prefixes
            assert can_append or can_split
            assert frow[t] == (not (can_append and can_split))
            count += not (can_append and can_split)
            chosen = (t, before | {t}) if t in starts else (t, before)
            assert chosen in prefixes
        assert frow.sum() == count


def small_grid():
    for T in range(1, 13):
        for K in range(1, 7):
            for smax in range(1, 6):
                if K <= T <= K * smax:
                    yield T, K, smax


def structured_scores(T, rng):
    rows = [rng.random(T) for _ in range(8)]
    rows += [
        np.full(T, 0.5),
        np.linspace(0, 1, T),
        np.linspace(1, 0, T),
        (np.arange(T) % 2).astype(float),
    ]
    return np.stack(rows)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("T,K,smax", [(1024, 256, 8), (1024, 512, 4), (37, 9, 5)])
def test_matches_spec_reference(rule, T, K, smax, uniform_table):
    scores = np.random.default_rng(1).random((64, T))
    p = causal_partition(scores, K, smax, uniform_table, rule)
    check_invariants(p, T, K, smax)
    lengths, forced = ref_batch(scores, K, smax, uniform_table, rule)
    np.testing.assert_array_equal(p.lengths, lengths)
    np.testing.assert_array_equal(p.forced, forced)


@pytest.mark.parametrize("rule", RULES)
def test_exhaustive_small_grid(rule):
    rng = np.random.default_rng(2)
    table = fit_table(rng, n=64, T=64, num_levels=257)
    cases = 0
    for T, K, smax in small_grid():
        scores = structured_scores(T, rng)
        p = causal_partition(scores, K, smax, table, rule)
        check_invariants(p, T, K, smax)
        lengths, forced = ref_batch(scores, K, smax, table, rule)
        np.testing.assert_array_equal(p.lengths, lengths)
        np.testing.assert_array_equal(p.forced, forced)
        oracle_check(p.lengths, p.forced, T, K, smax)
        cases += 1
    assert cases > 100


BINARY_TABLES = [
    QuantileTable(np.array([0.0] + [1.0] * 8)),
    QuantileTable(np.array([0.0] * 4 + [1.0] * 5)),
]


@pytest.mark.parametrize("table", BINARY_TABLES)
def test_exhaustive_binary_scores(table):
    for T in range(1, 8):
        scores = np.array(list(itertools.product([0.0, 1.0], repeat=T)))
        for K in range(1, T + 1):
            for smax in range(1, T + 1):
                if T > K * smax:
                    continue
                for rule in RULES:
                    p = causal_partition(scores, K, smax, table, rule)
                    check_invariants(p, T, K, smax)
                    lengths, forced = ref_batch(scores, K, smax, table, rule)
                    np.testing.assert_array_equal(p.lengths, lengths)
                    np.testing.assert_array_equal(p.forced, forced)


@pytest.mark.parametrize("rule", RULES)
def test_edge_cases(rule, uniform_table):
    rng = np.random.default_rng(3)
    for T in (1, 2, 7, 64):
        for smax in (1, 3, 8):
            p = causal_partition(rng.random((5, T)), T, smax, uniform_table, rule)
            np.testing.assert_array_equal(p.lengths, np.ones((5, T)))
            assert p.forced[:, 1:].all()
        for smax in (T, T + 3):
            p = causal_partition(rng.random((5, T)), 1, smax, uniform_table, rule)
            np.testing.assert_array_equal(p.lengths, np.full((5, 1), T))
            assert p.forced[:, 1:].all()
            assert (p.forced_count == T - 1).all()
    p = causal_partition(rng.random((2, 1)), 1, 1, uniform_table, rule)
    np.testing.assert_array_equal(p.lengths, [[1], [1]])
    assert p.forced_count.tolist() == [0, 0]

    f = fixed_partition(8, 4, 3)
    np.testing.assert_array_equal(f.lengths, [[4, 4]] * 3)
    assert f.lengths.dtype == np.int64 and f.forced is None
    np.testing.assert_array_equal(f.starts, [[0, 4]] * 3)
    with pytest.raises(ValueError):
        _ = f.forced_count


@pytest.mark.parametrize("rule", RULES)
def test_random_large_cases(rule, uniform_table):
    rng = np.random.default_rng(4)
    for i in range(200):
        K = int(rng.integers(1, 257))
        smax = int(rng.integers(1, 9))
        T = [K * smax, K, int(rng.integers(K, K * smax + 1))][i % 3]
        assert T <= 2048
        p = causal_partition(rng.random((4, T)), K, smax, uniform_table, rule)
        check_invariants(p, T, K, smax)


@pytest.mark.parametrize("rule", RULES)
def test_prefix_invariance(rule, uniform_table):
    rng = np.random.default_rng(5)
    T, K, smax, B = 256, 64, 8, 32
    scores = rng.random((B, T))
    base = causal_partition(scores, K, smax, uniform_table, rule)
    base_starts = base.starts
    for t in [0, 1, 2, 5, 31, 64, 127, 128, 200, 254, 255]:
        variants = [
            rng.random((B, T - t - 1)),
            np.full((B, T - t - 1), 0.99),
            scores[:, t + 1 :][:, rng.permutation(T - t - 1)],
        ]
        for suffix in variants:
            changed = scores.copy()
            changed[:, t + 1 :] = suffix
            p = causal_partition(changed, K, smax, uniform_table, rule)
            for b in range(B):
                np.testing.assert_array_equal(
                    p.starts[b][p.starts[b] <= t], base_starts[b][base_starts[b] <= t]
                )
            np.testing.assert_array_equal(p.forced[:, : t + 1], base.forced[:, : t + 1])

    # Positive control: changing scores[:, t] itself does change the decision at t.
    hits = 0
    for t in range(1, T):
        for value in (0.0, 1.0):
            changed = scores.copy()
            changed[:, t] = value
            p = causal_partition(changed, K, smax, uniform_table, rule)
            hits += int(((p.starts == t).any(1) != (base_starts == t).any(1)).any())
    assert hits > 0


def test_scores_only_input():
    params = list(inspect.signature(causal_partition).parameters)
    assert params == ["scores", "K", "smax", "table", "rule", "gain"]
    assert inspect.signature(causal_partition).parameters["rule"].default == "feedback"
    assert RULES == ("feedback", "budget", "fixed")
    assert 0 < P_MIN <= 256 / 1024


def test_quantile_table():
    data = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [10.0, 0.0, 0.0, 0.0, 0.0]])
    table = QuantileTable.fit(data, num_levels=5)
    c = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(
        table.levels, np.quantile(c, np.linspace(0, 1, 5), method="inverted_cdf")
    )
    assert table.levels.dtype == np.float64 and not table.levels.flags.writeable
    assert table.threshold(1.0) == c.min() and table.threshold(0.0) == c.max()

    # A large value at the end of block 0 must not enter c at the start of block 1.
    blocks = np.array([[0.0, 0.0, 0.0, 100.0], [0.0, 0.0, 0.0, 0.0]])
    inside = np.array([0.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    across = np.maximum(blocks.ravel()[1:], blocks.ravel()[:-1])
    grid = np.linspace(0, 1, 101)
    levels = QuantileTable.fit(blocks, num_levels=101).levels
    np.testing.assert_array_equal(
        levels, np.quantile(inside, grid, method="inverted_cdf")
    )
    assert not np.array_equal(levels, np.quantile(across, grid, method="inverted_cdf"))

    rng = np.random.default_rng(6)
    big = QuantileTable.fit(rng.random((2048, 256)))
    assert big.levels.shape == (4097,)
    assert (np.diff(big.levels) >= 0).all()
    rates = np.linspace(0, 1, 1001)
    thr = big.threshold(rates)
    assert thr.dtype == np.float64 and thr.shape == rates.shape
    assert (np.diff(thr) <= 0).all()
    np.testing.assert_array_equal(
        thr, big.levels[np.floor((1 - rates) * 4096).astype(int)]
    )
    a = rng.random((8, 16))
    np.testing.assert_array_equal(
        QuantileTable.fit(a).levels, QuantileTable.fit(a).levels
    )

    for bad in ([0.0], [0.0, np.nan], [1.0, 0.0], [0.0, np.inf], [[0.0, 1.0]]):
        with pytest.raises(ValueError):
            QuantileTable(np.array(bad))
    for rate in (-0.01, 1.01, np.nan):
        with pytest.raises(ValueError):
            big.threshold(rate)
    with pytest.raises(ValueError):
        big.threshold(np.array([0.5, 1.5]))

    T = 1024
    calib = QuantileTable.fit(rng.random((4096, T)))
    fresh = rng.random((1024, T))
    c_fresh = np.maximum(fresh[:, 1:], fresh[:, :-1])
    for K in (256, 512):
        frac = (c_fresh >= calib.threshold(K / T)).mean()
        assert abs(frac - K / T) <= 0.005, frac


GATE_T, GATE_K, GATE_SMAX = 1024, 256, 8
PROCESSES = ("iid", "ar1")
GAIN_GRID = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def synthetic_scores(process, rng, n, T=GATE_T):
    """iid uniform, or stationary Gaussian AR(1) with rho = 0.9."""
    if process == "iid":
        return rng.random((n, T))
    rho = 0.9
    x = np.empty((n, T))
    x[:, 0] = rng.standard_normal(n)
    noise = rng.standard_normal((n, T)) * np.sqrt(1 - rho**2)
    for t in range(1, T):
        x[:, t] = rho * x[:, t - 1] + noise[:, t]
    return x


@cache
def synthetic_case(process, seed=12):
    """Frozen table fit on a calibration draw, and separate scores of the same process."""
    rng = np.random.default_rng([seed, PROCESSES.index(process)])
    table = QuantileTable.fit(synthetic_scores(process, rng, 2048))
    return table, synthetic_scores(process, rng, 512)


def spread(p, T, K):
    """first-half group fraction, forced rate, size-1 share, size-8 share."""
    hist = np.bincount(p.lengths.ravel(), minlength=9)[1:] / p.lengths.size
    return {
        "first_half": float((p.starts < T // 2).mean()),
        "forced": float(p.forced[:, 1:].mean()),
        "size1": float(hist[0]),
        "size8": float(hist[7]),
    }


def passes_gate(values):
    return abs(values["first_half"] - 0.5) <= 0.03 and values["forced"] <= 0.10


@pytest.mark.parametrize("process", PROCESSES)
def test_feedback_synthetic_gate(process, record_property):
    table, scores = synthetic_case(process)
    T, K, smax = GATE_T, GATE_K, GATE_SMAX
    values = {}
    for rule in RULES:
        p = causal_partition(scores, K, smax, table, rule)
        check_invariants(p, T, K, smax)
        values[rule] = spread(p, T, K)
        is_start = np.zeros(scores.shape, bool)
        np.put_along_axis(is_start, p.starts, True, axis=1)
        density = is_start.reshape(len(scores), 16, T // 16).sum(2).mean(0) / (K / 16)
        assert (density > 0).all()
        record_property(
            f"{process}_{rule}",
            {k: round(v, 4) for k, v in values[rule].items()}
            | {"density_by_bin": np.round(density, 3).tolist()},
        )
    print(process, values)
    assert passes_gate(values["feedback"]), values["feedback"]
    budget = values["budget"]
    assert budget["first_half"] > 0.53 or budget["forced"] > 0.10, budget
    if process == "iid":
        # The synthetic case reproduces the real-score failure of the budget rule.
        assert 0.35 <= budget["size1"] <= 0.50, budget
        assert 0.25 <= budget["size8"] <= 0.37, budget


def test_feedback_default_gain_selected(record_property):
    """FEEDBACK_GAIN is the smallest gain in GAIN_GRID that passes the synthetic gate on both
    processes; smaller gains keep the threshold closer to the content-driven budget rule."""
    results = {}
    for gain in GAIN_GRID:
        results[gain] = {
            process: spread(
                causal_partition(
                    synthetic_case(process)[1],
                    GATE_K,
                    GATE_SMAX,
                    synthetic_case(process)[0],
                    "feedback",
                    gain,
                ),
                GATE_T,
                GATE_K,
            )
            for process in PROCESSES
        }
    record_property("gain_sweep", results)
    passing = [g for g in GAIN_GRID if all(map(passes_gate, results[g].values()))]
    assert passing and passing[0] == FEEDBACK_GAIN, results


@pytest.mark.parametrize("gain", [0.0, 0.5, FEEDBACK_GAIN, 4.0])
@pytest.mark.parametrize("T,K,smax", [(1024, 256, 8), (1024, 512, 4), (37, 9, 5)])
def test_feedback_reference_gain_grid(gain, T, K, smax, uniform_table):
    scores = np.random.default_rng(13).random((32, T))
    p = causal_partition(scores, K, smax, uniform_table, "feedback", gain)
    check_invariants(p, T, K, smax)
    lengths, forced = ref_batch(scores, K, smax, uniform_table, "feedback", gain)
    np.testing.assert_array_equal(p.lengths, lengths)
    np.testing.assert_array_equal(p.forced, forced)


def test_feedback_reduces_to_budget(uniform_table):
    rng = np.random.default_rng(14)
    for T, K, smax in [(1024, 256, 8), (1024, 512, 4), (37, 9, 5), (5000, 1250, 8)]:
        scores = rng.random((16, T))
        a = causal_partition(scores, K, smax, uniform_table, "feedback", 0.0)
        b = causal_partition(scores, K, smax, uniform_table, "budget")
        np.testing.assert_array_equal(a.lengths, b.lengths)
        np.testing.assert_array_equal(a.forced, b.forced)
    table = fit_table(rng, n=64, T=64, num_levels=257)
    for T, K, smax in small_grid():
        scores = structured_scores(T, rng)
        a = causal_partition(scores, K, smax, table, "feedback", 0.0)
        b = causal_partition(scores, K, smax, table, "budget")
        np.testing.assert_array_equal(a.lengths, b.lengths)
        np.testing.assert_array_equal(a.forced, b.forced)
    # Positive control: the default gain changes some decision.
    scores = rng.random((16, 1024))
    a = causal_partition(scores, 256, 8, uniform_table, "feedback")
    b = causal_partition(scores, 256, 8, uniform_table, "budget")
    assert not np.array_equal(a.lengths, b.lengths)


@pytest.mark.parametrize("rule", RULES)
def test_feedback_threshold_rate_in_range(rule, uniform_table):
    T, K, smax = 1024, 256, 8
    low, high = uniform_table.levels[0], uniform_table.levels[-1]
    adversarial = np.stack(
        [
            np.full(T, low),
            np.full(T, high),
            np.where(np.arange(T) < T // 2, high, low),
            np.where(np.arange(T) < T // 2, low, high),
        ]
    )
    for gain in (0.0, FEEDBACK_GAIN, 64.0):
        p = causal_partition(adversarial, K, smax, uniform_table, rule, gain)
        check_invariants(p, T, K, smax)
        lengths, forced = ref_batch(adversarial, K, smax, uniform_table, rule, gain)
        np.testing.assert_array_equal(p.lengths, lengths)
        np.testing.assert_array_equal(p.forced, forced)
        if rule == "feedback":
            for row in ref_rows(adversarial, K, smax, uniform_table, rule, gain):
                rates = np.array(row[2][1:])
                assert ((rates >= P_MIN) & (rates <= 1.0)).all()
                assert gain == 0.0 or rates.min() == P_MIN or rates.max() == 1.0


def test_feedback_uses_no_block_score_in_rate(uniform_table):
    """Every free decision equals c_t >= Q(1 - p_t) with p_t computed from earlier decisions only."""
    rng = np.random.default_rng(15)
    T, K, smax = 1024, 256, 8
    scores = np.concatenate(
        [rng.random((8, T)), synthetic_scores("ar1", rng, 8) * 0.2 + 0.5]
    )
    p = causal_partition(scores, K, smax, uniform_table, "feedback")
    is_start = np.zeros((len(scores), T), bool)
    np.put_along_axis(is_start, p.starts, True, axis=1)
    b = np.cumsum(is_start, 1) - is_start  # groups started before t
    rate = np.array(
        [
            [feedback_rate(t, b[i, t], K, T, FEEDBACK_GAIN) for t in range(1, T)]
            for i in range(len(scores))
        ]
    )
    c = np.maximum(scores[:, 1:], scores[:, :-1])
    free = ~p.forced[:, 1:]
    expected = c >= uniform_table.threshold(rate)
    np.testing.assert_array_equal(is_start[:, 1:][free], expected[free])

    # Two blocks with the same decisions before t but different scores at and after t have the
    # same rate at t; only the c_t comparison can differ.
    t = 300
    changed = scores.copy()
    changed[:, t:] = rng.random((len(scores), T - t))
    q = causal_partition(changed, K, smax, uniform_table, "feedback")
    q_start = np.zeros_like(is_start)
    np.put_along_axis(q_start, q.starts, True, axis=1)
    np.testing.assert_array_equal(q_start[:, :t], is_start[:, :t])
    rates_q = [
        feedback_rate(t, int(q_start[i, :t].sum()), K, T, FEEDBACK_GAIN)
        for i in range(len(scores))
    ]
    np.testing.assert_array_equal(rates_q, rate[:, t - 1])
    c_q = np.maximum(changed[:, t], changed[:, t - 1])
    free_t = ~q.forced[:, t]
    np.testing.assert_array_equal(
        q_start[free_t, t], (c_q >= uniform_table.threshold(rate[:, t - 1]))[free_t]
    )


def test_validation(uniform_table):
    rng = np.random.default_rng(9)
    good = rng.random((2, 16))
    causal_partition(good, 4, 4, uniform_table)
    bad_calls = [
        (good, 2, 4, "budget"),  # T > K * smax
        (good, 17, 4, "budget"),  # K > T
        (good, 0, 4, "budget"),
        (good, 4, 0, "budget"),
        (good[0], 4, 4, "budget"),
        (good[None], 4, 4, "budget"),
        (np.where(good > 0.5, np.nan, good), 4, 4, "budget"),
        (np.where(good > 0.5, np.inf, good), 4, 4, "budget"),
        ((good * 10).astype(np.int64), 4, 4, "budget"),
        (good > 0.5, 4, 4, "budget"),
        (good, 4, 4, "learned"),
    ]
    for scores, K, smax, rule in bad_calls:
        with pytest.raises(ValueError):
            causal_partition(scores, K, smax, uniform_table, rule)
    for rule in RULES:
        for gain in (-1.0, np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError, match="gain"):
                causal_partition(good, 4, 4, uniform_table, rule, gain)
    for gain in ("1", None, True):
        with pytest.raises((TypeError, ValueError), match="gain"):
            causal_partition(good, 4, 4, uniform_table, "feedback", gain)
    for args in [(10, 4, 1), (8, 0, 1), (8, 4, 0)]:
        with pytest.raises(ValueError):
            fixed_partition(*args)


def test_determinism_and_no_global_rng(uniform_table):
    scores = np.random.default_rng(10).random((16, 512))
    np.random.seed(123)
    state = np.random.get_state()
    pool = np.full((3, 128), 4, dtype=np.int64)
    outputs = []
    for _ in range(2):
        outputs.append(
            [
                causal_partition(scores, 128, 8, uniform_table, "feedback"),
                causal_partition(scores, 128, 8, uniform_table, "feedback", 1.5),
                causal_partition(scores, 128, 8, uniform_table, "budget"),
                causal_partition(scores, 128, 8, uniform_table, "fixed"),
                random_exact_partition(512, 128, 8, 0, np.arange(16)),
                random_hist_partition(pool, np.arange(16), 0, 8),
                span_shuffled_partition(
                    scores, np.arange(16), derangement(16, 0), 128, 8, uniform_table
                ),
                span_shuffled_partition(
                    scores,
                    np.arange(16),
                    derangement(16, 0),
                    128,
                    8,
                    uniform_table,
                    "feedback",
                    1.5,
                ),
            ]
        )
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1])
    assert state[2:] == after[2:]
    for a, b in zip(*outputs):
        np.testing.assert_array_equal(a.lengths, b.lengths)
        if a.forced is not None:
            np.testing.assert_array_equal(a.forced, b.forced)


def test_pooling_compatibility(uniform_table):
    rng = np.random.default_rng(11)
    T, K, smax, B = 64, 16, 8, 6
    scores = rng.random((B, T))
    pool = causal_partition(rng.random((10, T)), K, smax, uniform_table).lengths
    parts = [
        causal_partition(scores, K, smax, uniform_table, "feedback"),
        causal_partition(scores, K, smax, uniform_table, "budget"),
        causal_partition(scores, K, smax, uniform_table, "fixed"),
        fixed_partition(T, 4, B),
        random_exact_partition(T, K, smax, 0, np.arange(B)),
        span_shuffled_partition(
            rng.random((12, T)),
            np.arange(B),
            derangement(12, 1),
            K,
            smax,
            uniform_table,
        ),
        random_hist_partition(pool, np.arange(B), 0, smax),
    ]
    tokens = torch.randint(2, V, (B, T))
    for p in parts:
        lengths = torch.from_numpy(p.lengths)
        ids, mask = group_ids_from_lengths(tokens, lengths, smax)
        concat = [ids[b][mask[b]].tolist() for b in range(B)]
        assert concat == tokens.tolist()
        batch = build_group_batch(tokens, lengths, BOS, smax)
        assert batch is not None
