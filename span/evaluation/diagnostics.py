"""Partitioning diagnostics required by SPAN.md 5.3 and 11.3.

For partitions of B blocks of T tokens into K groups:
- first_half_group_fraction: mean over blocks of (groups with start < T/2) / K.
- forced_rate: forced decisions / (B x (T - 1)); decisions are made before tokens t = 1..T-1.
- Position bins: bin(t) = floor(t x bins / T). forced_rate_by_bin uses decisions in each bin;
  mean_group_size_by_bin and boundary_density_by_bin bin groups by their start
  (boundary density = group starts per position).
- size_histogram: group counts for sizes 1..smax.
- forced_count: forced decisions; forced_split_count and forced_append_count split it by the
  action taken (a split starts a group at t). The *_by_bin lists count by decision position.
"""

import json
import os
from pathlib import Path

import numpy as np

from span.data.blocks import open_blocks
from span.data.manifests import sha256_file
from span.grouping.partition import (
    FEEDBACK_GAIN,
    RULES,
    Partition,
    QuantileTable,
    _check_gain,
    causal_partition,
)
from span.grouping.scores import (
    blocks_digest,
    load_score_cache,
    load_scorer,
    score_blocks,
)

SPLITS = ("train", "calibration")
# Calibration rows partitioned per causal_partition call, to bound memory.
_CHUNK_ROWS = 65536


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
    forced = forced_split = None
    if partition.forced is not None:
        mask = np.asarray(partition.forced, dtype=bool)
        if mask.shape != (B, T):
            raise ValueError(f"forced must be [B, T] = [{B}, {T}], got {mask.shape}")
        is_start = np.zeros((B, T), dtype=bool)
        np.put_along_axis(is_start, starts, True, axis=1)
        mask, is_start = mask[:, 1:], is_start[:, 1:]  # decisions are at t = 1..T-1
        forced = np.bincount(position_bin[1:], mask.sum(axis=0), minlength=bins)
        forced_split = np.bincount(
            position_bin[1:], (mask & is_start).sum(axis=0), minlength=bins
        )
        forced, forced_split = forced.astype(np.int64), forced_split.astype(np.int64)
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
        "forced_split": forced_split,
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
    for key in ("forced", "forced_split"):
        out[key] = None if a[key] is None else a[key] + b[key]
    return out


def _finalize(c: dict) -> dict:
    forced, split = c["forced"], c["forced_split"]
    append = None if forced is None else forced - split

    def total(counts):
        return None if counts is None else int(counts.sum())

    def by_bin(counts):
        return None if counts is None else counts.tolist()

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
        "forced_count": total(forced),
        "forced_count_by_bin": by_bin(forced),
        "forced_split_count": total(split),
        "forced_append_count": total(append),
        "forced_split_count_by_bin": by_bin(split),
        "forced_append_count_by_bin": by_bin(append),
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


def _runs(rules, gains) -> list[tuple[str, float | None]]:
    rules, gains = tuple(rules), tuple(_check_gain(g) for g in gains)
    if not rules or any(rule not in RULES for rule in rules):
        raise ValueError(f"rules must be a non-empty subset of {RULES}, got {rules}")
    if len(set(rules)) != len(rules):
        raise ValueError(f"rules repeat: {rules}")
    if "feedback" in rules and (not gains or len(set(gains)) != len(gains)):
        raise ValueError(f"gains must be non-empty without repeats, got {gains}")
    return [
        (rule, gain)
        for rule in rules
        for gain in (gains if rule == "feedback" else (None,))
    ]


def _train_entropy(root: Path, cache: Path, index: dict, num_blocks: int | None):
    """(block file, its sha256, row count, iterator of float64 entropy chunks) from the cache."""
    rel = index["train_blocks_file"]
    if sha256_file(root / rel) != index["train_blocks_sha256"]:
        raise ValueError("train block file sha256 does not match index.json")
    blocks = open_blocks(root / rel)
    n = index["num_blocks"] if num_blocks is None else num_blocks
    if not 1 <= n <= index["num_blocks"]:
        raise ValueError(f"num_blocks must be in [1, {index['num_blocks']}]")

    def chunks():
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
            yield scores.entropy[: n - a].astype(np.float64)

    return rel, index["train_blocks_sha256"], n, chunks()


def _calibration_entropy(
    root: Path, index: dict, table: QuantileTable, num_blocks: int | None
):
    """Rescore the calibration blocks as fit_scorer_cache did: raw entropy, float16 round trip.

    Calibration scores are not cached. The recomputed scores must refit the stored table
    exactly, which ties them to the scores the table was fit on.
    """
    rel = "data/blocks/calibration_blocks.npy"
    manifest = json.loads((root / "data" / "prepare_manifest.json").read_text())
    sha = manifest["files"][rel]
    if sha256_file(root / rel) != sha:
        raise ValueError(f"{rel}: sha256 does not match prepare_manifest.json")
    scorer_path = root / "scorer" / "scorer.npz"
    if sha256_file(scorer_path) != index["scorer_file_sha256"]:
        raise ValueError("scorer/scorer.npz: sha256 does not match index.json")
    scorer = load_scorer(scorer_path)
    if scorer.scorer_hash != index["scorer_hash"]:
        raise ValueError("scorer/scorer.npz: scorer_hash does not match index.json")
    blocks = np.asarray(open_blocks(root / rel))
    n = len(blocks) if num_blocks is None else num_blocks
    if not 1 <= n <= len(blocks):
        raise ValueError(f"num_blocks must be in [1, {len(blocks)}]")
    entropy = score_blocks(scorer, blocks).entropy.astype(np.float16)
    entropy = entropy.astype(np.float64)
    refit = QuantileTable.fit(entropy, num_levels=len(table.levels))
    if not np.array_equal(refit.levels, table.levels):
        raise ValueError("rescored calibration entropy does not refit the stored table")
    chunks = (entropy[a : min(n, a + _CHUNK_ROWS)] for a in range(0, n, _CHUNK_ROWS))
    return rel, sha, n, chunks


def run_partition_diagnostics(
    root: str | os.PathLike,
    num_blocks: int | None = None,
    K: int = 256,
    smax: int = 8,
    bins: int = 16,
    rules: tuple[str, ...] = RULES,
    gains: tuple[float, ...] = (FEEDBACK_GAIN,),
    split: str = "train",
) -> dict:
    """Partition the entropy of the first num_blocks rows of a split with each rule and gain.

    split 'train' reads the score cache; split 'calibration' rescores the calibration blocks with
    scorer/scorer.npz. gains apply only to the feedback rule. Writes
    reports/partition_diagnostics_<split>.json with one diagnostics and gate entry per run; the
    caller decides what a failed gate means.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    runs = _runs(rules, gains)
    root = Path(root).resolve()
    cache = root / "scorer" / "score_cache"
    index = json.loads((cache / "index.json").read_text())
    table_path = root / "scorer" / "quantile_table.npy"
    if sha256_file(table_path) != index["quantile_table_sha256"]:
        raise ValueError("quantile table sha256 does not match index.json")
    table = QuantileTable(np.load(table_path))
    if split == "train":
        rel, sha, n, chunks = _train_entropy(root, cache, index, num_blocks)
    else:
        rel, sha, n, chunks = _calibration_entropy(root, index, table, num_blocks)

    totals = [None] * len(runs)
    for entropy in chunks:
        T = entropy.shape[1]
        for i, (rule, gain) in enumerate(runs):
            partition = causal_partition(
                entropy, K, smax, table, rule, FEEDBACK_GAIN if gain is None else gain
            )
            counts = _counts(partition, T, bins, smax)
            totals[i] = counts if totals[i] is None else _merge(totals[i], counts)
    results = []
    for (rule, gain), counts in zip(runs, totals):
        diagnostics = _finalize(counts)
        results.append(
            {
                "rule": rule,
                "gain": gain,
                "diagnostics": diagnostics,
                "gate": gate(diagnostics),
            }
        )
    report = {
        "split": split,
        "num_blocks": n,
        "signal": "entropy",
        "scorer_hash": index["scorer_hash"],
        "blocks_file": rel,
        "blocks_sha256": sha,
        "quantile_table_sha256": index["quantile_table_sha256"],
        "runs": results,
    }
    out = root / "reports" / f"partition_diagnostics_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, out)
    return report
