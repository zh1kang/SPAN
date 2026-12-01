from functools import lru_cache

import numpy as np

from span.grouping.partition import (
    FEEDBACK_GAIN,
    Partition,
    QuantileTable,
    _check_int,
    _readonly,
    causal_partition,
    check_budget,
)

# Last SeedSequence word per arm, so arms that share a run seed and block index never share draws.
RANDOM_EXACT_STREAM = 1
RANDOM_HIST_STREAM = 2
_DERANGEMENT_STREAM = 3


def _check_indices(block_indices: np.ndarray, upper: int | None = None) -> np.ndarray:
    indices = np.asarray(block_indices)
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(
            f"block_indices must be integer [B], got {indices.dtype} {indices.shape}"
        )
    if (indices < 0).any() or (upper is not None and (indices >= upper).any()):
        raise ValueError(f"block_indices must be in [0, {upper})")
    return indices.astype(np.int64)


@lru_cache(maxsize=32)
def _log_counts(T: int, K: int, smax: int) -> np.ndarray:
    log_n = np.full((T + 1, K + 1), -np.inf)
    log_n[0, 0] = 0.0
    for k in range(1, K + 1):
        terms = np.full((smax, T + 1), -np.inf)
        for s in range(1, min(smax, T) + 1):
            terms[s - 1, s:] = log_n[: T + 1 - s, k - 1]
        log_n[:, k] = np.logaddexp.reduce(terms, axis=0)
    return _readonly(log_n)


def log_count_table(T: int, K: int, smax: int) -> np.ndarray:
    """log N(n, k) for n <= T, k <= K: N counts k parts in [1, smax] summing to n; -inf if 0."""
    return _log_counts(
        _check_int("T", T, 0), _check_int("K", K, 0), _check_int("smax", smax, 1)
    )


def _step_probabilities(
    log_counts: np.ndarray, n: np.ndarray, k: int, smax: int
) -> np.ndarray:
    """P(next part = s) = N(n - s, k - 1) / N(n, k) for s = 1..smax; rows [len(n), smax]."""
    sizes = np.arange(1, smax + 1)
    rest = n[:, None] - sizes
    log_p = np.where(
        rest >= 0,
        log_counts[np.maximum(rest, 0), k - 1] - log_counts[n, k][:, None],
        -np.inf,
    )
    return np.exp(log_p)


def random_exact_partition(
    T: int, K: int, smax: int, seed: int, block_indices: np.ndarray
) -> Partition:
    """Uniform draw over all length vectors with K parts in [1, smax] summing to T (SPAN.md 9).

    Row b uses default_rng([seed, block_indices[b], RANDOM_EXACT_STREAM]) only, so it does not
    depend on the batch composition.
    """
    T, K, smax = check_budget(T, K, smax)
    seed = _check_int("seed", seed, 0)
    indices = _check_indices(block_indices)
    log_counts = log_count_table(T, K, smax)

    uniforms = np.stack(
        [
            np.random.default_rng([seed, int(i), RANDOM_EXACT_STREAM]).random(K)
            for i in indices
        ]
    ).reshape(len(indices), K)
    lengths = np.empty((len(indices), K), dtype=np.int64)
    n = np.full(len(indices), T, dtype=np.int64)
    for j in range(K):
        cumulative = np.cumsum(_step_probabilities(log_counts, n, K - j, smax), axis=1)
        target = uniforms[:, j : j + 1] * cumulative[:, -1:]
        lengths[:, j] = 1 + (cumulative <= target).sum(axis=1)
        n -= lengths[:, j]
    if (n != 0).any():
        raise AssertionError("random-exact draw did not sum to T")
    return Partition(lengths=lengths, forced=None)


def derangement(n: int, seed: int) -> np.ndarray:
    """Seeded permutation of range(n) with no fixed point: one n-cycle (Sattolo's algorithm)."""
    n = _check_int("n", n, 2)
    seed = _check_int("seed", seed, 0)
    rng = np.random.default_rng([seed, _DERANGEMENT_STREAM])
    swaps = rng.integers(0, np.arange(n - 1, 0, -1)).tolist()
    perm = list(range(n))
    for i, j in zip(range(n - 1, 0, -1), swaps):
        perm[i], perm[j] = perm[j], perm[i]
    return np.array(perm, dtype=np.int64)


def span_shuffled_partition(
    block_scores: np.ndarray,
    block_indices: np.ndarray,
    donor_of: np.ndarray,
    K: int,
    smax: int,
    table: QuantileTable,
    rule: str = "feedback",
    gain: float = FEEDBACK_GAIN,
) -> Partition:
    """Partition block i with the scores of block donor_of[i]; never reads block i's own row.

    block_scores [N, T] may be a memmap: only the donor rows are read and validated.
    """
    if np.ndim(block_scores) != 2:
        raise ValueError(f"block_scores must be [N, T], got {np.shape(block_scores)}")
    num_blocks = block_scores.shape[0]
    indices = _check_indices(block_indices, num_blocks)
    donor_of = np.asarray(donor_of)
    if donor_of.shape != (num_blocks,) or not np.issubdtype(donor_of.dtype, np.integer):
        raise ValueError(f"donor_of must be integer [{num_blocks}]")
    donors = donor_of[indices].astype(np.int64)
    if ((donors < 0) | (donors >= num_blocks)).any():
        raise ValueError(f"donor_of values must be in [0, {num_blocks})")
    if (donors == indices).any():
        raise ValueError("donor_of has a fixed point at a requested block")
    return causal_partition(block_scores[donors], K, smax, table, rule, gain)


def random_hist_partition(
    pool: np.ndarray, block_indices: np.ndarray, seed: int, smax: int
) -> Partition:
    """Random permutation of a length vector drawn uniformly from an independent pool [M, K].

    Row b uses default_rng([seed, block_indices[b], RANDOM_HIST_STREAM]) only.
    """
    smax = _check_int("smax", smax, 1)
    seed = _check_int("seed", seed, 0)
    indices = _check_indices(block_indices)
    pool = np.asarray(pool)
    if (
        pool.ndim != 2
        or pool.shape[0] < 1
        or pool.shape[1] < 1
        or not np.issubdtype(pool.dtype, np.integer)
    ):
        raise ValueError(
            f"pool must be integer [M >= 1, K >= 1], got {pool.dtype} {pool.shape}"
        )
    if pool.min() < 1 or pool.max() > smax:
        raise ValueError(f"pool lengths must be in [1, {smax}]")
    sums = pool.sum(axis=1)
    if (sums != sums[0]).any():
        raise ValueError("every pool row must sum to the same T")

    lengths = np.empty((len(indices), pool.shape[1]), dtype=np.int64)
    for row, i in enumerate(indices):
        rng = np.random.default_rng([seed, int(i), RANDOM_HIST_STREAM])
        lengths[row] = rng.permutation(pool[rng.integers(pool.shape[0])])
    return Partition(lengths=lengths, forced=None)
