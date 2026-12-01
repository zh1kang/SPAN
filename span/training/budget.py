"""Compute accounting (SPAN.md section 10).

FLOP convention: one multiply-add is 2 FLOPs; matmul work only. These are estimates of model
arithmetic, not measured hardware FLOPs.
"""

import dataclasses
from dataclasses import dataclass, field

import numpy as np

from span.model import TransformerConfig

ATTENTION_MODES = ("causal", "full")
PHASES = ("grouped", "singleton")
_FLOAT_COUNTERS = (
    "scorer_one_time_seconds",
    "scorer_amortized_seconds",
    "wall_time_s",
    "input_time_s",
)


def _check_count(name: str, value, low: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < low:
        raise ValueError(f"{name} must be >= {low}, got {value}")
    return int(value)


def forward_flops(
    n_layers: int,
    d_model: int,
    d_ff: int,
    vocab_size: int,
    positions: int,
    attention: str = "causal",
) -> int:
    """Forward matmul FLOPs of one dense sequence of P executed positions.

    linear = L*P*(8d^2 + 6df) + 2*P*d*V: attention projections (4d^2), SwiGLU (3 matrices, 6df
    with the factor 2), and the tied output head counted once; the input embedding lookup counts 0.
    attention = 4*L*P^2*d for the full square (QK^T and AV), or half of it for an ideal causal
    triangle. Lower-order terms (norms, softmax, RoPE, residuals) are not counted.
    """
    if attention not in ATTENTION_MODES:
        raise ValueError(
            f"attention must be one of {ATTENTION_MODES}, got {attention!r}"
        )
    L = _check_count("n_layers", n_layers, 1)
    d = _check_count("d_model", d_model, 1)
    f = _check_count("d_ff", d_ff, 1)
    V = _check_count("vocab_size", vocab_size, 1)
    P = _check_count("positions", positions, 1)
    linear = L * P * (8 * d * d + 6 * d * f) + 2 * P * d * V
    full = 4 * L * P * P * d
    return linear + (full if attention == "full" else full // 2)


def train_flops_per_sequence(
    model_cfg: TransformerConfig, positions: int, attention: str = "causal"
) -> int:
    """Estimated training FLOPs of one sequence: 3 x forward (backward = 2 x forward).

    Convention: 1 multiply-add = 2 FLOPs. This is an estimate, not measured hardware FLOPs.
    Optimizer updates, embedding pooling, and activation recomputation are not counted.
    """
    return 3 * forward_flops(
        model_cfg.n_layers,
        model_cfg.d_model,
        model_cfg.d_ff,
        model_cfg.vocab_size,
        positions,
        attention,
    )


def total_compute(
    model_cfg: TransformerConfig, reference_source_tokens: int, T: int
) -> float:
    """C_total: training FLOPs of an NTP run over reference_source_tokens in blocks of T.

    Not rounded to whole blocks.
    """
    tokens = _check_count("reference_source_tokens", reference_source_tokens, 1)
    return tokens * train_flops_per_sequence(model_cfg, T) / _check_count("T", T, 1)


@dataclass(frozen=True)
class ScorerCost:
    """Measured CPU-job cost of the n-gram scorer, from score_cache/index.json.

    one_time: scorer fit plus calibration scoring. seconds_per_block: train-cache scoring time
    per block of T tokens; a run is charged it for each block a grouped step partitions. The
    n-gram scorer does no matmul work, so its cost is seconds and tokens, not FLOPs.
    """

    one_time_seconds: float
    one_time_tokens: int
    seconds_per_block: float
    T: int

    def __post_init__(self):
        if self.one_time_seconds < 0 or self.seconds_per_block < 0:
            raise ValueError("scorer seconds must be >= 0")
        _check_count("one_time_tokens", self.one_time_tokens)
        _check_count("T", self.T, 1)


@dataclass
class BudgetCounters:
    """Run counters (SPAN.md section 10). All are global over ranks.

    compute_flops is the shared counter for the LR schedule, the resolution switch, and compute
    matching: backbone and output head only. Scorer cost has its own counters (measured CPU
    seconds and tokens) and never enters compute_flops.
    """

    source_tokens: int = 0
    unique_source_tokens: int = 0
    blocks: int = 0
    executed_positions: int = 0
    valid_positions: int = 0
    padding_positions: int = 0
    target_tokens: int = 0
    optimizer_steps: int = 0
    microbatches: int = 0
    compute_flops: int = 0
    scorer_one_time_seconds: float = 0.0
    scorer_one_time_tokens: int = 0
    scorer_amortized_seconds: float = 0.0
    scorer_amortized_tokens: int = 0
    wall_time_s: float = 0.0
    input_time_s: float = 0.0
    peak_memory_allocated: int = 0
    peak_memory_reserved: int = 0
    grouped_source_tokens: int = 0
    singleton_source_tokens: int = 0
    grouped_optimizer_steps: int = 0
    singleton_optimizer_steps: int = 0
    # One bit per global block index that has been consumed at least once.
    seen_blocks: bytearray = field(default_factory=bytearray, repr=False)

    def record_microbatch(
        self,
        model_cfg: TransformerConfig,
        *,
        batch_size: int,
        positions: int,
        valid_positions: int,
        target_tokens: int,
        source_tokens: int,
        block_indices: np.ndarray,
        phase: str,
    ) -> None:
        """Count one microbatch of batch_size rows, each executing `positions` positions."""
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
        B = _check_count("batch_size", batch_size, 1)
        P = _check_count("positions", positions, 1)
        valid = _check_count("valid_positions", valid_positions)
        targets = _check_count("target_tokens", target_tokens)
        tokens = _check_count("source_tokens", source_tokens)
        if valid > B * P:
            raise ValueError(f"valid_positions {valid} exceeds B*P = {B * P}")
        indices = np.asarray(block_indices)
        if indices.shape != (B,) or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(f"block_indices must be integer [{B}]")
        if (indices < 0).any():
            raise ValueError("block_indices must be >= 0")
        if tokens % B:
            raise ValueError(f"source_tokens {tokens} is not a multiple of B={B}")
        flops = B * train_flops_per_sequence(model_cfg, P)

        self.unique_source_tokens += (tokens // B) * self._mark_seen(indices)
        self.source_tokens += tokens
        self.blocks += B
        self.executed_positions += B * P
        self.valid_positions += valid
        self.padding_positions += B * P - valid
        self.target_tokens += targets
        self.microbatches += 1
        self.compute_flops += flops
        if phase == "grouped":
            self.grouped_source_tokens += tokens
        else:
            self.singleton_source_tokens += tokens

    def _mark_seen(self, indices: np.ndarray) -> int:
        """Set the bits of indices; return how many were not set before."""
        needed = int(indices.max()) // 8 + 1
        if needed > len(self.seen_blocks):
            self.seen_blocks.extend(bytes(needed - len(self.seen_blocks)))
        new = 0
        for i in indices.tolist():
            byte, bit = divmod(i, 8)
            if not self.seen_blocks[byte] >> bit & 1:
                self.seen_blocks[byte] |= 1 << bit
                new += 1
        return new

    def record_step(self, phase: str) -> None:
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
        self.optimizer_steps += 1
        if phase == "grouped":
            self.grouped_optimizer_steps += 1
        else:
            self.singleton_optimizer_steps += 1

    def record_scorer_cost(
        self,
        one_time_seconds: float,
        one_time_tokens: int,
        amortized_seconds: float,
        amortized_tokens: int,
    ) -> None:
        """Add measured scorer cost (fit and calibration once; cache scoring per block used).

        compute_flops is unchanged.
        """
        if one_time_seconds < 0 or amortized_seconds < 0:
            raise ValueError("scorer seconds must be >= 0")
        one_time_tokens = _check_count("one_time_tokens", one_time_tokens)
        amortized_tokens = _check_count("amortized_tokens", amortized_tokens)
        self.scorer_one_time_seconds += float(one_time_seconds)
        self.scorer_one_time_tokens += one_time_tokens
        self.scorer_amortized_seconds += float(amortized_seconds)
        self.scorer_amortized_tokens += amortized_tokens

    def compute_fraction(self, total: float) -> float:
        if total <= 0:
            raise ValueError(f"total compute must be > 0, got {total}")
        return self.compute_flops / total

    def metrics(self) -> dict:
        """Counters for logging, without the block bitmap."""
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name != "seen_blocks"
        }

    def state_dict(self) -> dict:
        return {**self.metrics(), "seen_blocks": bytes(self.seen_blocks)}

    def load_state_dict(self, state: dict) -> None:
        names = {f.name for f in dataclasses.fields(self)}
        unknown = set(state) - names
        missing = names - set(state)
        if unknown or missing:
            raise ValueError(
                f"budget state has unknown keys {sorted(unknown)} and missing keys {sorted(missing)}"
            )
        for name in names:
            value = state[name]
            if name == "seen_blocks":
                value = bytearray(value)
            elif name in _FLOAT_COUNTERS:
                value = float(value)
            else:
                value = _check_count(name, value)
            setattr(self, name, value)
