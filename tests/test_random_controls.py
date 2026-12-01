import inspect
import itertools
import math
from collections import Counter

import numpy as np
import pytest
from test_partition import check_invariants

from span.grouping import (
    FEEDBACK_GAIN,
    RULES,
    QuantileTable,
    causal_partition,
    derangement,
    log_count_table,
    random_controls,
    random_exact_partition,
    random_hist_partition,
    span_shuffled_partition,
)

SMALL_CASES = [(8, 3, 4), (10, 4, 3), (12, 5, 5), (9, 3, 5)]


def exact_counts(T, K, smax):
    N = [[0] * (K + 1) for _ in range(T + 1)]
    N[0][0] = 1
    for k in range(1, K + 1):
        for n in range(T + 1):
            N[n][k] = sum(N[n - s][k - 1] for s in range(1, smax + 1) if n - s >= 0)
    return N


def enumerate_vectors(T, K, smax):
    return [v for v in itertools.product(range(1, smax + 1), repeat=K) if sum(v) == T]


@pytest.fixture(scope="module")
def table():
    return QuantileTable.fit(np.random.default_rng(200).random((512, 256)))


def test_log_counts_match_exact():
    cases = [(T, K, smax) for T in range(13) for K in range(7) for smax in range(1, 6)]
    cases += [(1024, 256, 8), (1024, 512, 4)]
    for T, K, smax in cases:
        L = log_count_table(T, K, smax)
        assert L.shape == (T + 1, K + 1) and L.dtype == np.float64
        assert not L.flags.writeable
        N = exact_counts(T, K, smax)
        for n in range(T + 1):
            for k in range(K + 1):
                if N[n][k] == 0:
                    assert L[n, k] == -np.inf
                else:
                    assert math.isclose(
                        L[n, k], math.log(N[n][k]), rel_tol=1e-12, abs_tol=1e-300
                    )
        if T <= 12 and 1 <= K <= T <= K * smax:
            assert N[T][K] == len(enumerate_vectors(T, K, smax))
    assert log_count_table(10, 4, 3) is log_count_table(10, 4, 3)


def vector_probability(v, T, K, smax):
    """Product of the sampler's conditional step probabilities along v."""
    L = log_count_table(T, K, smax)
    prob, n = 1.0, T
    for j, s in enumerate(v):
        k = K - j
        p = random_controls._step_probabilities(L, np.array([n]), k, smax)[0]
        assert p.shape == (smax,)
        assert math.isclose(p.sum(), 1.0, abs_tol=1e-12)
        prob *= p[s - 1]
        n -= s
    return prob


@pytest.mark.parametrize("T,K,smax", SMALL_CASES)
def test_random_exact_exact_probabilities(T, K, smax):
    vectors = enumerate_vectors(T, K, smax)
    for v in vectors:
        assert abs(vector_probability(v, T, K, smax) - 1 / len(vectors)) <= 1e-12


@pytest.mark.parametrize("T,K,smax", SMALL_CASES)
def test_random_exact_uniform_frequencies(T, K, smax):
    vectors = enumerate_vectors(T, K, smax)
    n_vectors = len(vectors)
    draws = 400 * n_vectors
    p = random_exact_partition(T, K, smax, seed=7, block_indices=np.arange(draws))
    check_invariants(p, T, K, smax)
    counts = Counter(map(tuple, p.lengths.tolist()))
    assert set(counts) == set(vectors)
    mean = draws / n_vectors
    sd = math.sqrt(draws * (1 / n_vectors) * (1 - 1 / n_vectors))
    chi2 = sum((counts[v] - mean) ** 2 / mean for v in vectors)
    df = n_vectors - 1
    assert chi2 <= df + 5 * math.sqrt(2 * df), (chi2, df)
    assert all(abs(counts[v] - mean) <= 5 * sd for v in vectors)


def test_random_exact_invariants_and_edges():
    p = random_exact_partition(1024, 256, 8, 0, np.arange(64))
    check_invariants(p, 1024, 256, 8)
    assert p.forced is None
    np.testing.assert_array_equal(
        random_exact_partition(16, 16, 4, 0, np.arange(3)).lengths, np.ones((3, 16))
    )
    np.testing.assert_array_equal(
        random_exact_partition(5, 1, 8, 0, np.arange(3)).lengths, [[5]] * 3
    )
    np.testing.assert_array_equal(
        random_exact_partition(32, 8, 4, 0, np.arange(3)).lengths, np.full((3, 8), 4)
    )
    for T, K, smax in [(33, 8, 4), (7, 8, 4), (8, 0, 4), (8, 4, 0)]:
        with pytest.raises(ValueError):
            random_exact_partition(T, K, smax, 0, np.arange(3))
    with pytest.raises(ValueError):
        random_exact_partition(16, 4, 4, 0, np.array([0, -1]))
    with pytest.raises(ValueError):
        random_exact_partition(16, 4, 4, 0, np.array([0.0, 1.0]))


def test_random_exact_determinism():
    idx = np.arange(40)
    full = random_exact_partition(1024, 256, 8, 3, idx).lengths
    order = np.random.default_rng(0).permutation(40)
    shuffled = random_exact_partition(1024, 256, 8, 3, idx[order]).lengths
    np.testing.assert_array_equal(shuffled, full[order])
    for i in (0, 17, 39):
        single = random_exact_partition(1024, 256, 8, 3, idx[i : i + 1]).lengths
        np.testing.assert_array_equal(single[0], full[i])
    other_seed = random_exact_partition(1024, 256, 8, 4, idx).lengths
    assert not np.array_equal(other_seed, full)
    assert len({tuple(row) for row in full.tolist()}) == 40


def test_derangement():
    for n in (2, 3, 10, 1000):
        d = derangement(n, 5)
        assert d.dtype == np.int64 and d.shape == (n,)
        assert np.array_equal(np.sort(d), np.arange(n))
        assert (d != np.arange(n)).all()
        np.testing.assert_array_equal(d, derangement(n, 5))
    assert not np.array_equal(derangement(1000, 5), derangement(1000, 6))
    for n in (0, 1):
        with pytest.raises(ValueError):
            derangement(n, 0)


@pytest.mark.parametrize("rule", RULES)
def test_span_shuffled_ignores_current_block(rule, table):
    rng = np.random.default_rng(201)
    N, T, K, smax = 16, 128, 32, 8
    block_scores = rng.random((N, T))
    donor_of = derangement(N, 9)
    idx = np.array([0, 3, 5, 11])
    expected = causal_partition(block_scores[donor_of[idx]], K, smax, table, rule)

    # Requested rows that are not anyone's donor among the requested set.
    own = np.setdiff1d(idx, donor_of[idx])
    assert len(own) > 0
    for fill in (np.nan, None):
        changed = block_scores.copy()
        changed[own] = np.nan if fill is not None else rng.random((len(own), T)) * 50
        p = span_shuffled_partition(changed, idx, donor_of, K, smax, table, rule)
        np.testing.assert_array_equal(p.lengths, expected.lengths)
        np.testing.assert_array_equal(p.forced, expected.forced)

    # A row's partition never depends on its own scores.
    for i in own:
        changed = block_scores.copy()
        changed[i] = rng.random(T)
        p = span_shuffled_partition(changed, idx, donor_of, K, smax, table, rule)
        np.testing.assert_array_equal(p.lengths, expected.lengths)
    one = span_shuffled_partition(
        np.where(np.arange(N)[:, None] == 3, np.nan, block_scores),
        np.array([3]),
        donor_of,
        K,
        smax,
        table,
        rule,
    )
    np.testing.assert_array_equal(
        one.lengths,
        causal_partition(block_scores[[donor_of[3]]], K, smax, table, rule).lengths,
    )

    bad = donor_of.copy()
    bad[3] = 3
    with pytest.raises(ValueError):
        span_shuffled_partition(block_scores, np.array([3]), bad, K, smax, table, rule)
    with pytest.raises(ValueError):
        span_shuffled_partition(
            block_scores, np.array([N]), donor_of, K, smax, table, rule
        )
    with pytest.raises(ValueError):
        span_shuffled_partition(
            block_scores, np.array([-1]), donor_of, K, smax, table, rule
        )
    with pytest.raises(ValueError):
        span_shuffled_partition(block_scores, idx, np.full(N, N), K, smax, table, rule)


@pytest.mark.parametrize("gain", [FEEDBACK_GAIN, 0.5])
@pytest.mark.parametrize("rule", RULES)
def test_span_shuffled_matches_partitioner(rule, gain, table):
    rng = np.random.default_rng(202)
    N, T, K, smax = 64, 256, 64, 8
    block_scores = rng.random((N, T))
    donor_of = derangement(N, 11)
    np.testing.assert_array_equal(donor_of, derangement(N, 11))
    idx = rng.permutation(N)[:20]
    p = span_shuffled_partition(block_scores, idx, donor_of, K, smax, table, rule, gain)
    check_invariants(p, T, K, smax)
    q = causal_partition(block_scores[donor_of[idx]], K, smax, table, rule, gain)
    np.testing.assert_array_equal(p.lengths, q.lengths)
    np.testing.assert_array_equal(p.forced, q.forced)
    if rule == "feedback" and gain != FEEDBACK_GAIN:
        default = span_shuffled_partition(block_scores, idx, donor_of, K, smax, table)
        assert not np.array_equal(default.lengths, p.lengths)
    with pytest.raises(ValueError, match="gain"):
        span_shuffled_partition(block_scores, idx, donor_of, K, smax, table, rule, -1.0)


def test_span_shuffled_defaults():
    params = inspect.signature(span_shuffled_partition).parameters
    assert params["rule"].default == "feedback"
    assert params["gain"].default == FEEDBACK_GAIN


def test_random_hist():
    rng = np.random.default_rng(203)
    T, K, smax = 64, 16, 8
    pool = random_exact_partition(T, K, smax, 1, np.arange(30)).lengths
    idx = np.arange(100)
    p = random_hist_partition(pool, idx, 4, smax)
    check_invariants(p, T, K, smax)
    assert p.forced is None
    sorted_pool = {tuple(sorted(row)) for row in pool.tolist()}
    assert all(tuple(sorted(row)) in sorted_pool for row in p.lengths.tolist())
    np.testing.assert_array_equal(
        p.lengths, random_hist_partition(pool, idx, 4, smax).lengths
    )
    order = rng.permutation(100)
    np.testing.assert_array_equal(
        random_hist_partition(pool, idx[order], 4, smax).lengths, p.lengths[order]
    )
    assert not np.array_equal(
        random_hist_partition(pool, idx, 5, smax).lengths, p.lengths
    )

    one_row = pool[:1]
    q = random_hist_partition(one_row, idx, 4, smax)
    assert all(sorted(row) == sorted(one_row[0]) for row in q.lengths.tolist())
    assert len({tuple(row) for row in q.lengths.tolist()}) > 1

    bad_pools = [
        np.array([[4, 4], [4, 3]]),
        np.array([[0, 8], [4, 4]]),
        np.array([[9, 1], [5, 5]]),
        np.array([[4.0, 4.0]]),
        np.zeros((0, 2), dtype=np.int64),
        np.array([4, 4]),
    ]
    for bad in bad_pools:
        with pytest.raises(ValueError):
            random_hist_partition(bad, idx, 4, 8)
    with pytest.raises(ValueError):
        random_hist_partition(pool, np.array([-1]), 4, smax)
    params = set(inspect.signature(random_hist_partition).parameters)
    assert params == {"pool", "block_indices", "seed", "smax"}


def test_streams_independent():
    assert isinstance(random_controls.RANDOM_EXACT_STREAM, int)
    assert isinstance(random_controls.RANDOM_HIST_STREAM, int)
    assert random_controls.RANDOM_EXACT_STREAM != random_controls.RANDOM_HIST_STREAM
    T, K, smax = 64, 16, 8
    idx = np.arange(50)
    exact = random_exact_partition(T, K, smax, 0, idx).lengths
    # A pool that holds every random-exact row: if both arms shared one stream and one
    # draw order, random-hist would reproduce structure; check the outputs differ.
    hist = random_hist_partition(exact, idx, 0, smax).lengths
    assert not np.array_equal(exact, hist)
