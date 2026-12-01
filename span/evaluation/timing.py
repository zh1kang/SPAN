"""Synchronized timing (SPAN.md section 10): accelerator work is finished before a clock read."""

import time
from collections.abc import Callable
from typing import Self

import numpy as np
import torch


def synchronize(device: torch.device | str) -> None:
    """Wait for queued CUDA work on device; CPU work is already synchronous."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Timer:
    """Context manager that synchronizes at start and stop; .seconds holds the elapsed time."""

    def __init__(self, device: torch.device | str):
        self.device = torch.device(device)
        self.seconds: float | None = None
        self._start = 0.0

    def __enter__(self) -> Self:
        synchronize(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        synchronize(self.device)
        self.seconds = time.perf_counter() - self._start


def benchmark(
    fn: Callable[[], object],
    device: torch.device | str,
    warmup: int = 3,
    repeats: int = 10,
) -> dict:
    """Call fn warmup times untimed, then time each of repeats calls with a synchronized Timer."""
    if warmup < 0 or repeats < 1:
        raise ValueError(f"need warmup >= 0 and repeats >= 1, got {warmup}, {repeats}")
    for _ in range(warmup):
        fn()
    synchronize(device)
    times = []
    for _ in range(repeats):
        with Timer(device) as timer:
            fn()
        times.append(timer.seconds)
    values = np.asarray(times)
    return {
        "times": times,
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "warmup": warmup,
        "repeats": repeats,
    }
