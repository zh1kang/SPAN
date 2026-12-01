"""Run configuration: YAML/JSON loader, SPAN.md section 8 defaults, validation, hash, dump."""

import dataclasses
import hashlib
import json
import math
import re
import types
import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import yaml

from span.grouping.partition import FEEDBACK_GAIN, RULES
from span.grouping.pooling import POOLING_MODES
from span.model import TransformerConfig
from span.training.objectives import POSITION_MODES

ARMS = (
    "ntp",
    "tst",
    "random_exact",
    "random_hist",
    "span_shuffled",
    "span_entropy",
    "span_surprise",
    "span_repetition",
)
# Score-based arms and the score each one partitions on; span_shuffled uses entropy scores of
# another block.
SCORE_ARMS = {
    "span_shuffled": "causal_ngram_entropy",
    "span_entropy": "causal_ngram_entropy",
    "span_surprise": "lagged_surprise",
    "span_repetition": "prefix_repetition",
}
BOUNDARY_POLICIES = ("causal_ngram_entropy", "lagged_surprise", "prefix_repetition")
# Score-cache signal (span.grouping.scores.SIGNALS) of each boundary policy.
POLICY_SIGNALS = {
    "causal_ngram_entropy": "entropy",
    "lagged_surprise": "lagged_surprise",
    "prefix_repetition": "novelty",
}
STREAMS = ("blocks", "packed")
# Data fields that hold filesystem locations. config_hash leaves them out; the data identity
# (file hashes) stands in for them, so a moved data root keeps the hash.
PATH_FIELDS = ("root", "hist_pool_path")
LOSS_WEIGHTINGS = ("source_token", "equal_group")
PRECISIONS = ("bf16", "fp32")
RESOLVED_NAME = "config.resolved.json"
_MISSING = object()
# YAML 1.1 reads exponent floats without a dot ("6e-4") as strings; accept decimal or exponent
# text. nan and inf do not match.
_FLOAT_TEXT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


@dataclass(frozen=True)
class TrainingConfig:
    # Batch sizing in NTP blocks; the grouped phase multiplies both by T / K (= mean group size)
    # so executed positions per update are equal in both phases.
    ntp_blocks_per_update: int
    ntp_blocks_per_microbatch: int
    source_block_size: int = 1024
    reference_source_tokens: int = 1_000_000_000
    precision: str = "bf16"
    peak_lr: float = 0.0006
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_compute_fraction: float = 0.02
    min_lr_ratio: float = 0.1
    # Positions per FP32 log-softmax slice of the loss; null means one slice.
    loss_chunk_size: int | None = 128
    checkpoint_interval_steps: int = 500
    eval_compute_fractions: tuple[float, ...] = ()


@dataclass(frozen=True)
class SpanConfig:
    mean_group_size: int = 4
    max_group_size: int = 8
    grouped_compute_fraction: float = 0.30
    boundary_policy: str = "causal_ngram_entropy"
    threshold: str = "feedback"
    feedback_gain: float = FEEDBACK_GAIN
    pooling: str = "mean"
    loss_weighting: str = "source_token"
    position_mode: str = "latent"


@dataclass(frozen=True)
class DataConfig:
    """Prepared data root (scripts/prepare_data.py and fit_scorer.py) and run data choices.

    File locations under root are fixed by the root layout (span.data.pipeline).
    scorer_identity pins the score cache's scorer_hash for score arms.
    """

    root: str
    bos_id: int
    stream: str = "blocks"
    scorer_identity: str | None = None
    hist_pool_path: str | None = None


@dataclass(frozen=True)
class RunConfig:
    arm: str
    seed: int
    training: TrainingConfig
    data: DataConfig
    model: TransformerConfig = field(
        default_factory=partial(TransformerConfig, max_context=1024)
    )
    span: SpanConfig = field(default_factory=SpanConfig)


# Section defaults that differ from the dataclass defaults (TransformerConfig keeps 1025).
_SECTION_DEFAULTS = {"model": {"max_context": 1024}}


def _coerce(value, kind, path: str):
    origin = typing.get_origin(kind)
    if origin in (typing.Union, types.UnionType):
        options = typing.get_args(kind)
        if value is None and type(None) in options:
            return None
        (inner,) = [option for option in options if option is not type(None)]
        return _coerce(value, inner, path)
    if origin is tuple:
        args = typing.get_args(kind)
        if not isinstance(value, list | tuple):
            raise ValueError(f"{path}: must be a list, got {value!r}")
        if args[-1] is Ellipsis:
            args = (args[0],) * len(value)
        elif len(value) != len(args):
            raise ValueError(f"{path}: must have {len(args)} items, got {len(value)}")
        return tuple(
            _coerce(item, arg, f"{path}[{i}]")
            for i, (item, arg) in enumerate(zip(value, args))
        )
    if dataclasses.is_dataclass(kind):
        return _build(kind, value, path)
    if kind is float and isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    if kind is float and isinstance(value, str) and _FLOAT_TEXT.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return number
    if kind in (int, str, bool) and isinstance(value, kind):
        if kind is int and isinstance(value, bool):
            raise ValueError(f"{path}: must be an int, got {value!r}")
        return value
    # Config errors are ValueError with the key path, whatever their cause.
    raise ValueError(f"{path}: must be {kind.__name__}, got {value!r}")


def _build(cls, data, path: str):
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: must be a mapping, got {data!r}")  # noqa: TRY004
    prefix = f"{path}." if path else ""
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for key in data:
        if key not in fields:
            raise ValueError(f"unknown key {prefix}{key}")
    hints = typing.get_type_hints(cls)
    values = {}
    for name, f in fields.items():
        value = data.get(name, _SECTION_DEFAULTS.get(path, {}).get(name, _MISSING))
        if value is _MISSING:
            if dataclasses.is_dataclass(hints[name]):
                value = {}  # build the section from defaults; names any missing required key
            elif f.default is dataclasses.MISSING:
                raise ValueError(f"{prefix}{name}: required")
            else:
                continue
        values[name] = _coerce(value, hints[name], f"{prefix}{name}")
    try:
        return cls(**values)
    except ValueError as error:  # TransformerConfig checks its own invariants
        raise ValueError(f"{path}: {error}") from error


def _check(condition: bool, path: str, message: str) -> None:
    if not condition:
        raise ValueError(f"{path}: {message}")


def _choice(value, choices, path: str) -> None:
    _check(value in choices, path, f"must be one of {choices}, got {value!r}")


def _validate(cfg: RunConfig) -> None:
    _choice(cfg.arm, ARMS, "arm")
    _check(cfg.seed >= 0, "seed", f"must be >= 0, got {cfg.seed}")
    model = cfg.model
    for name in ("vocab_size", "n_layers", "d_model", "n_heads", "d_ff", "max_context"):
        value = getattr(model, name)
        _check(value >= 1, f"model.{name}", f"must be >= 1, got {value}")

    tr = cfg.training
    T = tr.source_block_size
    _check(T >= 2, "training.source_block_size", f"must be >= 2, got {T}")
    _check(
        T <= model.max_context,
        "training.source_block_size",
        f"{T} exceeds model.max_context={model.max_context} (NTP runs T positions)",
    )
    _check(
        tr.ntp_blocks_per_update >= 1,
        "training.ntp_blocks_per_update",
        f"must be >= 1, got {tr.ntp_blocks_per_update}",
    )
    _check(
        tr.ntp_blocks_per_microbatch >= 1
        and tr.ntp_blocks_per_update % tr.ntp_blocks_per_microbatch == 0,
        "training.ntp_blocks_per_microbatch",
        f"must be >= 1 and divide ntp_blocks_per_update={tr.ntp_blocks_per_update}, "
        f"got {tr.ntp_blocks_per_microbatch}",
    )
    _check(
        tr.reference_source_tokens >= T,
        "training.reference_source_tokens",
        f"must be >= source_block_size={T}",
    )
    _choice(tr.precision, PRECISIONS, "training.precision")
    _check(tr.peak_lr > 0, "training.peak_lr", f"must be > 0, got {tr.peak_lr}")
    _check(
        all(0.0 <= beta < 1.0 for beta in tr.betas),
        "training.betas",
        f"must be in [0, 1), got {tr.betas}",
    )
    _check(tr.weight_decay >= 0, "training.weight_decay", "must be >= 0")
    _check(tr.grad_clip > 0, "training.grad_clip", "must be > 0")
    _check(
        0.0 <= tr.warmup_compute_fraction < 1.0,
        "training.warmup_compute_fraction",
        f"must be in [0, 1), got {tr.warmup_compute_fraction}",
    )
    _check(0.0 <= tr.min_lr_ratio <= 1.0, "training.min_lr_ratio", "must be in [0, 1]")
    _check(
        tr.loss_chunk_size is None or tr.loss_chunk_size >= 1,
        "training.loss_chunk_size",
        "must be null or >= 1",
    )
    _check(
        tr.checkpoint_interval_steps >= 1,
        "training.checkpoint_interval_steps",
        "must be >= 1",
    )
    _check(
        all(0.0 < f <= 1.0 for f in tr.eval_compute_fractions),
        "training.eval_compute_fractions",
        f"must be in (0, 1], got {tr.eval_compute_fractions}",
    )

    sp = cfg.span
    _check(sp.mean_group_size >= 1, "span.mean_group_size", "must be >= 1")
    _check(
        T % sp.mean_group_size == 0,
        "span.mean_group_size",
        f"{sp.mean_group_size} does not divide source_block_size={T}; "
        "grouped batch sizes must be whole blocks",
    )
    _check(
        sp.max_group_size >= sp.mean_group_size,
        "span.max_group_size",
        f"must be >= mean_group_size={sp.mean_group_size}, got {sp.max_group_size}",
    )
    _check(
        0.0 <= sp.grouped_compute_fraction <= 1.0,
        "span.grouped_compute_fraction",
        f"must be in [0, 1], got {sp.grouped_compute_fraction}",
    )
    if cfg.arm == "ntp":
        _check(
            sp.grouped_compute_fraction == 0.0,
            "span.grouped_compute_fraction",
            "must be 0 for arm ntp",
        )
    else:
        _check(
            sp.grouped_compute_fraction > 0.0,
            "span.grouped_compute_fraction",
            f"must be > 0 for grouped arm {cfg.arm}",
        )
    _choice(sp.boundary_policy, BOUNDARY_POLICIES, "span.boundary_policy")
    _choice(sp.threshold, RULES, "span.threshold")
    _check(
        math.isfinite(sp.feedback_gain) and sp.feedback_gain >= 0,
        "span.feedback_gain",
        f"must be finite and >= 0, got {sp.feedback_gain}",
    )
    _choice(sp.pooling, POOLING_MODES, "span.pooling")
    _choice(sp.loss_weighting, LOSS_WEIGHTINGS, "span.loss_weighting")
    _choice(sp.position_mode, POSITION_MODES, "span.position_mode")

    data = cfg.data
    _check(
        0 <= data.bos_id < model.vocab_size,
        "data.bos_id",
        f"must be in [0, {model.vocab_size}), got {data.bos_id}",
    )
    _choice(data.stream, STREAMS, "data.stream")
    if cfg.arm in SCORE_ARMS:
        _check(
            data.scorer_identity is not None,
            "data.scorer_identity",
            f"required for arm {cfg.arm}",
        )
        # Score row i belongs to train block row i; packed windows have no score rows.
        _check(
            data.stream == "blocks",
            "data.stream",
            f"arm {cfg.arm} needs stream 'blocks', got {data.stream!r}",
        )
        _check(
            sp.boundary_policy == SCORE_ARMS[cfg.arm],
            "span.boundary_policy",
            f"arm {cfg.arm} needs {SCORE_ARMS[cfg.arm]}, got {sp.boundary_policy}",
        )
    if cfg.arm == "random_hist":
        _check(
            data.hist_pool_path is not None,
            "data.hist_pool_path",
            "required for arm random_hist",
        )


def config_from_dict(data: Mapping) -> RunConfig:
    """Build and validate a RunConfig; errors are ValueError naming the full key path."""
    cfg = _build(RunConfig, data, "")
    _validate(cfg)
    return cfg


def _merge(base: dict, update: Mapping) -> dict:
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def parse_set_item(text: str) -> tuple[list[str], object]:
    """KEY=VALUE of a --set option: (key path, YAML value). ValueError without KEY=."""
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise ValueError(f"expected KEY=VALUE, got {text!r}")
    return key.split("."), yaml.safe_load(value)


def overrides_from_items(items: Iterable[tuple[list[str], object]]) -> dict:
    """Nested overrides from parse_set_item results; a later item wins for the same key.

    A section value (data={...}) after a key inside that section is refused, because it would
    drop the key; so is a key below a non-mapping value.
    """
    out: dict = {}
    for path, value in items:
        node = out
        for part in path[:-1]:
            if part in node and not isinstance(node[part], dict):
                raise ValueError(f"--set {'.'.join(path)} conflicts with another --set")
            node = node.setdefault(part, {})
        if path[-1] in node and isinstance(node[path[-1]], dict):
            raise ValueError(f"--set {'.'.join(path)} conflicts with another --set")
        node[path[-1]] = value
    return out


def load_config(path, overrides: Mapping | None = None) -> RunConfig:
    """Load .yaml/.yml/.json, merge nested overrides (for run-specific keys), and validate."""
    path = Path(path)
    if path.suffix not in (".yaml", ".yml", ".json"):
        raise ValueError(f"config suffix must be .yaml, .yml, or .json, got {path}")
    text = path.read_text()
    data = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: top level must be a mapping")  # noqa: TRY004
    return config_from_dict(_merge(data, overrides or {}))


def score_signal(cfg: RunConfig) -> str | None:
    """Score-cache signal the arm partitions on; None for arms without scores."""
    if cfg.arm not in SCORE_ARMS:
        return None
    return POLICY_SIGNALS[cfg.span.boundary_policy]


def config_hash(cfg: RunConfig, data_identity: Mapping[str, str] | None = None) -> str:
    """SHA-256 of canonical JSON: the resolved config without path fields, plus data identity.

    data_identity (span.data.pipeline.data_identity) holds the hashes of the prepared data,
    tokenizer, and scorer, so the hash follows the data, not where it is stored.
    """
    resolved = dataclasses.asdict(cfg)
    for name in PATH_FIELDS:
        del resolved["data"][name]
    identity = None if data_identity is None else dict(sorted(data_identity.items()))
    payload = {"config": resolved, "data_identity": identity}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def dump_resolved(cfg: RunConfig, out_dir) -> Path:
    """Write out_dir/config.resolved.json; load_config reads it back to an equal config."""
    path = Path(out_dir) / RESOLVED_NAME
    path.write_text(
        json.dumps(dataclasses.asdict(cfg), indent=2, sort_keys=True) + "\n"
    )
    return path
