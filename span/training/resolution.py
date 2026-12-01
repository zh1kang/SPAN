"""Training resolution schedule and learning-rate functions (SPAN.md sections 6, 6.1, 8)."""

import math
from dataclasses import dataclass

UNITS = ("compute", "steps")


@dataclass(frozen=True)
class ResolutionSchedule:
    """Grouped resolution while progress < grouped_fraction, then singletons to the end.

    progress is c = compute_used / compute_total at the start of the step (unit 'compute', the
    main arms) or step_index / total_steps (unit 'steps', the faithful TST arm). The same rule
    serves every arm; NTP uses grouped_fraction = 0. The switch does not touch the optimizer.
    """

    grouped_fraction: float
    mean_group_size: int
    max_group_size: int
    unit: str = "compute"
    total_steps: int | None = None

    def __post_init__(self):
        if not 0.0 <= self.grouped_fraction <= 1.0:
            raise ValueError(
                f"grouped_fraction must be in [0, 1], got {self.grouped_fraction}"
            )
        if self.mean_group_size < 1:
            raise ValueError(
                f"mean_group_size must be >= 1, got {self.mean_group_size}"
            )
        if self.max_group_size < self.mean_group_size:
            raise ValueError(
                f"max_group_size {self.max_group_size} must be >= mean_group_size "
                f"{self.mean_group_size}, so that K * smax >= T"
            )
        if self.unit not in UNITS:
            raise ValueError(f"unit must be one of {UNITS}, got {self.unit!r}")
        if self.unit == "steps" and (self.total_steps is None or self.total_steps < 1):
            raise ValueError(
                f"unit 'steps' needs total_steps >= 1, got {self.total_steps}"
            )

    def progress(self, compute_fraction: float, step_index: int) -> float:
        """Progress at the start of step step_index (0-based)."""
        if self.unit == "compute":
            return compute_fraction
        return step_index / self.total_steps

    def phase(self, progress: float) -> str:
        if progress < 0:
            raise ValueError(f"progress must be >= 0, got {progress}")
        return "grouped" if progress < self.grouped_fraction else "singleton"

    def group_count(self, progress: float, T: int) -> tuple[int, int]:
        """(K, smax) for a block of T tokens: (T // mean, max) grouped, (T, 1) singleton."""
        if self.phase(progress) == "singleton":
            return T, 1
        if T % self.mean_group_size:
            raise ValueError(
                f"T={T} is not divisible by mean_group_size={self.mean_group_size}"
            )
        K = T // self.mean_group_size
        if K * self.max_group_size < T:
            raise ValueError(f"K * smax = {K * self.max_group_size} < T = {T}")
        return K, self.max_group_size


def cosine_lr(
    c: float, peak: float, warmup_fraction: float, min_lr_ratio: float
) -> float:
    """Linear warmup to peak at c = warmup_fraction, then cosine decay to peak * min_lr_ratio at
    c = 1, constant after.

    c is a compute fraction. The trainer passes c at the END of the step (compute counted after
    the step's own work), so the first step gets lr > 0 even when warmup starts at 0.
    """
    if c < 0:
        raise ValueError(f"c must be >= 0, got {c}")
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError(f"warmup_fraction must be in [0, 1), got {warmup_fraction}")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    if c < warmup_fraction:
        return peak * c / warmup_fraction
    floor = peak * min_lr_ratio
    if c >= 1.0:
        return floor
    decay = (c - warmup_fraction) / (1.0 - warmup_fraction)
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * decay))


def wsd_lr(
    step: int,
    total_steps: int,
    peak: float,
    warmup_steps: int,
    decay_fraction: float = 0.1,
    min_lr_ratio: float = 0.1,
) -> float:
    """Warmup-Stable-Decay on optimizer steps (faithful TST arm, SPAN.md 6.1).

    The lr of step `step` (0-based) is evaluated at p = step + 1 completed steps: linear warmup
    to peak at p = warmup_steps, constant peak until p = (1 - decay_fraction) * total_steps,
    then linear decay to peak * min_lr_ratio at p = total_steps, constant after.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if not 0.0 < decay_fraction <= 1.0:
        raise ValueError(f"decay_fraction must be in (0, 1], got {decay_fraction}")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")
    decay_start = (1.0 - decay_fraction) * total_steps
    if not 0 <= warmup_steps <= decay_start:
        raise ValueError(
            f"warmup_steps must be in [0, {decay_start}], got {warmup_steps}"
        )
    p = step + 1
    if p < warmup_steps:
        return peak * p / warmup_steps
    if p <= decay_start:
        return peak
    floor = peak * min_lr_ratio
    if p >= total_steps:
        return floor
    return peak + (floor - peak) * (p - decay_start) / (total_steps - decay_start)
