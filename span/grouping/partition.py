import math
from dataclasses import dataclass

import numpy as np

RULES = ("feedback", "budget", "fixed")
# Smallest gain in (0, 0.5, 1, 2, 4, 8, 16) that passes the synthetic iid and AR(1) gate
# (tests/test_partition.py::test_feedback_default_gain_selected); the run value is chosen on the
# calibration shard (SPAN.md 5.3).
FEEDBACK_GAIN = 4.0
# Floor of the feedback rate: 1/4096 is the step of the default 4097-level table, so every rate
# in (0, P_MIN] selects the same level and the floor changes no threshold of that table.
P_MIN = 2.0**-12


def _readonly(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


@dataclass(frozen=True)
class QuantileTable:
    """Frozen quantile table of c_t = max(a_t, a_{t-1}): levels[i] is the i/(M-1) quantile."""

    levels: np.ndarray

    def __post_init__(self):
        levels = np.array(self.levels, dtype=np.float64)
        if levels.ndim != 1 or len(levels) < 2:
            raise ValueError(f"levels must be 1-D with M >= 2, got {levels.shape}")
        if not np.isfinite(levels).all():
            raise ValueError("levels must be finite")
        if (np.diff(levels) < 0).any():
            raise ValueError("levels must be nondecreasing")
        object.__setattr__(self, "levels", _readonly(levels))

    @classmethod
    def fit(
        cls, calibration_scores: np.ndarray, num_levels: int = 4097
    ) -> "QuantileTable":
        """Fit on calibration blocks [N, T]; the pair max never crosses a block edge."""
        scores = _check_scores(calibration_scores)
        if scores.shape[1] < 2:
            raise ValueError("calibration blocks need T >= 2")
        c = np.maximum(scores[:, 1:], scores[:, :-1]).ravel()
        grid = np.linspace(0.0, 1.0, num_levels)
        return cls(np.quantile(c, grid, method="inverted_cdf"))

    def threshold(self, rate) -> np.ndarray:
        """The calibrated (1 - rate)-quantile; rate in [0, 1], scalar or array."""
        rate = np.asarray(rate, dtype=np.float64)
        if not ((rate >= 0) & (rate <= 1)).all():
            raise ValueError("rate must be in [0, 1]")
        index = np.floor((1.0 - rate) * (len(self.levels) - 1)).astype(np.int64)
        return self.levels[index]


@dataclass(frozen=True)
class Partition:
    """Group lengths [B, K]; forced [B, T] marks decisions with one feasible action.

    forced is None for arms without causal decisions (fixed size, random controls).
    """

    lengths: np.ndarray
    forced: np.ndarray | None

    @property
    def starts(self) -> np.ndarray:
        return np.cumsum(self.lengths, axis=1) - self.lengths

    @property
    def forced_count(self) -> np.ndarray:
        if self.forced is None:
            raise ValueError("this partition has no causal decisions")
        return self.forced.sum(axis=1, dtype=np.int64)


def _check_int(name: str, value, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < low:
        raise ValueError(f"{name} must be >= {low}, got {value}")
    return int(value)


def _check_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim != 2 or not np.issubdtype(scores.dtype, np.floating):
        raise ValueError(
            f"scores must be float [B, T], got {scores.dtype} {scores.shape}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    return scores


def check_budget(T: int, K: int, smax: int) -> tuple[int, int, int]:
    """Validate 1 <= K <= T <= K * smax with smax >= 1."""
    K = _check_int("K", K, 1)
    smax = _check_int("smax", smax, 1)
    T = _check_int("T", T, 1)
    if not K <= T <= K * smax:
        raise ValueError(f"need K <= T <= K * smax, got T={T}, K={K}, smax={smax}")
    return T, K, smax


def _feasible(K, smax, b_new, s_new, remaining):
    g = K - b_new
    return (
        (g >= 0)
        & (s_new >= 1)
        & (s_new <= smax)
        & (g <= remaining)
        & (remaining <= smax - s_new + g * smax)
    )


def _check_gain(gain) -> float:
    if isinstance(gain, bool) or not isinstance(
        gain, int | float | np.integer | np.floating
    ):
        raise TypeError(f"gain must be a number, got {gain!r}")
    if not (math.isfinite(gain) and gain >= 0):
        raise ValueError(f"gain must be finite and >= 0, got {gain}")
    return float(gain)


def causal_partition(
    scores: np.ndarray,
    K: int,
    smax: int,
    table: QuantileTable,
    rule: str = "feedback",
    gain: float = FEEDBACK_GAIN,
) -> Partition:
    """Exact-K causal partition (SPAN.md 5.3) of each row of scores [B, T].

    scores[:, t] must depend only on x_<t. The decision before x_t reads scores[:, :t+1], the
    public T, K, smax, the frozen table, gain, and earlier decisions; there is no RNG and no
    tie-break. gain is used only by the feedback rule.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    gain = _check_gain(gain)
    scores = _check_scores(scores)
    batch, T = scores.shape
    T, K, smax = check_budget(T, K, smax)

    is_start = np.zeros((batch, T), dtype=bool)
    is_start[:, 0] = True
    forced = np.zeros((batch, T), dtype=bool)
    b = np.ones(batch, dtype=np.int64)  # groups started
    s = np.ones(batch, dtype=np.int64)  # current group length
    fixed_threshold = table.threshold(K / T)
    for t in range(1, T):
        remaining = T - t - 1
        can_append = _feasible(K, smax, b, s + 1, remaining)
        can_split = _feasible(K, smax, b + 1, 1, remaining)
        forced[:, t] = ~(can_append & can_split)
        if rule == "fixed":
            threshold = fixed_threshold
        else:
            rate = (K - b) / (T - t)
            if rule == "feedback":
                deviation = b - K * t / T  # groups started minus the schedule K t / T
                rate = np.clip(
                    rate * np.exp(-gain * deviation / np.sqrt(K)), P_MIN, 1.0
                )
            threshold = table.threshold(rate)
        prefer = np.maximum(scores[:, t], scores[:, t - 1]) >= threshold
        split = can_split & (prefer | ~can_append)
        is_start[:, t] = split
        b += split
        s = np.where(split, 1, s + 1)
    if (b != K).any():
        raise AssertionError("partition did not reach exactly K groups")

    _, positions = np.nonzero(is_start)
    starts = positions.reshape(batch, K).astype(np.int64)
    ends = np.concatenate([starts[:, 1:], np.full((batch, 1), T)], axis=1)
    return Partition(lengths=ends - starts, forced=forced)


def fixed_partition(T: int, s: int, batch_size: int) -> Partition:
    """Fixed-size groups of s tokens (TST-s); T must be divisible by s."""
    T = _check_int("T", T, 1)
    s = _check_int("s", s, 1)
    batch_size = _check_int("batch_size", batch_size, 1)
    if T % s:
        raise ValueError(f"T={T} is not divisible by s={s}")
    return Partition(
        lengths=np.full((batch_size, T // s), s, dtype=np.int64), forced=None
    )
