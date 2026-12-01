"""Partitioning diagnostics required by SPAN.md 5.3 and 11.3.

For partitions of B blocks of T tokens into K groups:
- first_half_group_fraction: mean over blocks of (groups with start < T/2) / K.
- forced_rate: forced decisions / (B x (T - 1)); decisions are made before tokens t = 1..T-1.
- Position bins: bin(t) = floor(t x bins / T). forced_rate_by_bin uses decisions in each bin;
  mean_group_size_by_bin and boundary_density_by_bin bin groups by their start
  (boundary density = group starts per position).
- size_histogram: group counts for sizes 1..smax.
"""

import json
import os
from pathlib import Path

import numpy as np

from span.data.blocks import open_blocks
from span.data.manifests import sha256_file
from span.grouping.partition import RULES, Partition, QuantileTable, causal_partition
from span.grouping.scores import blocks_digest, load_score_cache


def _counts(partition: Partition, T: int, bins: int, smax: int | None) -> dict:
    lengths = np.asarray(partition.lengths, dtype=np.int64)
    if lengths.ndim != 2 or lengths.size == 0:
        raise ValueError("lengths must be a non-empty [B, K] array")
    if (lengths < 1).any() or (lengths.sum(axis=1) != T).any():
        raise ValueError(f"group lengths must be >= 1 and sum to T={T} in every block")
    smax = int(lengths.max()) if smax is None else smax
    if lengths.max() > smax:
        raise ValueError(f"group size {lengths.max()} exceeds smax={smax}")
    B, K = lengths.shape
    position_bin = np.arange(T) * bins // T
    decisions = np.bincount(position_bin[1:], minlength=bins)
    if bins < 1 or (decisions == 0).any():
        raise ValueError(
            f"bins={bins} leaves a bin without decisions; need T >= 2 x bins"
        )
    starts = np.cumsum(lengths, axis=1) - lengths
    start_bin = (starts * bins // T).ravel()
    forced = None
    if partition.forced is not None:
        forced_by_position = np.asarray(partition.forced, dtype=np.int64)[:, 1:].sum(
            axis=0
        )
        forced = np.bincount(
            position_bin[1:], weights=forced_by_position, minlength=bins
        )
    return {
        "B": B,
        "K": K,
        "T": T,
        "bins": bins,
        "smax": smax,
        "first_half": int((2 * starts < T).sum()),
        "groups": np.bincount(start_bin, minlength=bins),
        "sizes": np.bincount(start_bin, weights=lengths.ravel(), minlength=bins),
        "positions": np.bincount(position_bin, minlength=bins) * B,
        "decisions": decisions * B,
        "forced": forced,
        "histogram": np.bincount(lengths.ravel(), minlength=smax + 1)[1:],
    }


def _merge(a: dict, b: dict) -> dict:
    for key in ("K", "T", "bins", "smax"):
        if a[key] != b[key]:
            raise ValueError(f"cannot merge diagnostics with different {key}")
    if (a["forced"] is None) != (b["forced"] is None):
        raise ValueError("cannot merge partitions with and without forced masks")
    out = dict(a)
    for key in (
        "B",
        "first_half",
        "groups",
        "sizes",
        "positions",
        "decisions",
        "histogram",
    ):
        out[key] = a[key] + b[key]
    out["forced"] = None if a["forced"] is None else a["forced"] + b["forced"]
    return out


def _finalize(c: dict) -> dict:
    forced = c["forced"]
    return {
        "blocks": c["B"],
        "K": c["K"],
        "T": c["T"],
        "bins": c["bins"],
        "smax": c["smax"],
        "exact_k": True,  # _counts rejects any block whose K groups do not cover T
        "first_half_group_fraction": c["first_half"] / (c["B"] * c["K"]),
        "forced_rate": None
        if forced is None
        else float(forced.sum()) / (c["B"] * (c["T"] - 1)),
        "forced_rate_by_bin": None
        if forced is None
        else (forced / c["decisions"]).tolist(),
        "mean_group_size_by_bin": [
            float(s / g) if g else None for s, g in zip(c["sizes"], c["groups"])
        ],
        "boundary_density_by_bin": (c["groups"] / c["positions"]).tolist(),
        "group_count_by_bin": c["groups"].tolist(),
        "size_histogram": c["histogram"].tolist(),
    }


def partition_diagnostics(
    partition: Partition, T: int, bins: int = 16, smax: int | None = None
) -> dict:
    """JSON-ready diagnostics of one partition batch; smax defaults to the largest group."""
    return _finalize(_counts(partition, T, bins, smax))


def gate(diag: dict, first_half_max: float = 0.55, forced_max: float = 0.15) -> dict:
    """Captain gate on real scores: first-half group fraction and forced-decision rate."""
    first_half, forced = diag["first_half_group_fraction"], diag["forced_rate"]
    if forced is None:
        raise ValueError("gate needs a partition with forced decisions")
    checks = {
        "first_half": first_half <= first_half_max,
        "forced": forced <= forced_max,
    }
    return {
        "values": {"first_half_group_fraction": first_half, "forced_rate": forced},
        "thresholds": {"first_half_max": first_half_max, "forced_max": forced_max},
        "checks": checks,
        "pass": all(checks.values()),
    }


def run_partition_diagnostics(
    root: str | os.PathLike,
    num_blocks: int | None = None,
    K: int = 256,
    smax: int = 8,
    bins: int = 16,
) -> dict:
    """Partition cached train-block entropy with both rules; write reports/partition_diagnostics.json."""
    root = Path(root).resolve()
    cache = root / "scorer" / "score_cache"
    index = json.loads((cache / "index.json").read_text())
    table_path = root / "scorer" / "quantile_table.npy"
    if sha256_file(table_path) != index["quantile_table_sha256"]:
        raise ValueError("quantile table sha256 does not match index.json")
    table = QuantileTable(np.load(table_path))
    blocks_path = root / index["train_blocks_file"]
    if sha256_file(blocks_path) != index["train_blocks_sha256"]:
        raise ValueError("train block file sha256 does not match index.json")
    blocks = open_blocks(blocks_path)
    T = blocks.shape[1]
    n = index["num_blocks"] if num_blocks is None else num_blocks
    if not 1 <= n <= index["num_blocks"]:
        raise ValueError(f"num_blocks must be in [1, {index['num_blocks']}]")
    totals = {rule: None for rule in RULES}
    for shard in index["shards"]:
        a, b = shard["rows"]
        if a >= n:
            break
        path = cache / shard["file"]
        if sha256_file(path) != shard["sha256"]:
            raise ValueError(f"{shard['file']}: sha256 does not match index.json")
        scores = load_score_cache(
            path,
            scorer_hash=index["scorer_hash"],
            blocks_digest=blocks_digest(np.asarray(blocks[a:b])),
        )
        entropy = scores.entropy[: n - a].astype(np.float64)
        for rule in RULES:
            counts = _counts(
                causal_partition(entropy, K, smax, table, rule), T, bins, smax
            )
            totals[rule] = (
                counts if totals[rule] is None else _merge(totals[rule], counts)
            )
    rules = {rule: _finalize(c) for rule, c in totals.items()}
    report = {
        "num_blocks": n,
        "signal": "entropy",
        "scorer_hash": index["scorer_hash"],
        "train_blocks_sha256": index["train_blocks_sha256"],
        "quantile_table_sha256": index["quantile_table_sha256"],
        "rules": rules,
        "gate": gate(rules["budget"]),
    }
    out = root / "reports" / "partition_diagnostics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, out)
    return report
