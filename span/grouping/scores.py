"""Causal subword n-gram difficulty scores (SPAN.md sections 5.2, 5.4, 7, 10).

Smoothing: interpolated Kneser-Ney, order 3, with a uniform floor. Each fit sequence x is padded
as [bos, bos] + x; the context of position t is (x[t-2], x[t-1]) with bos for missing positions.

    p0(v)     = 1 / V
    p1(v)     = (max(cc1(v) - D1, 0) + D1 * N(cc1) * p0(v)) / sum(cc1)
    p2(v|w)   = (max(cc2(w, v) - D2, 0) + D2 * N(cc2(w, .)) * p1(v)) / sum_v cc2(w, v)
    p3(v|u,w) = (max(c(u, w, v) - D3, 0) + D3 * N(c(u, w, .)) * p2(v|w)) / sum_v c(u, w, v)

c is the raw trigram count, cc2(w, v) the number of distinct u with c(u, w, v) > 0, cc1(v) the
number of distinct w with cc2(w, v) > 0, and N(.) the number of nonzero entries. A bigram
context w without successors backs off to p2(.|w) = p1, and an unseen trigram context to
p3(.|u, w) = p2(.|w). D_n = n1 / (n1 + 2 n2) from the count-of-counts at order n, clamped to
[0.1, 0.9] (0.5 when n1 + n2 = 0), unless discounts=(D1, D2, D3) are given. Every D lies in
(0, 1), so every r(v) > 0.

Entropy is exact and closed form. Each level is r = a + gamma q, where a is supported on the
seen successors S and q is the lower-order distribution, so

    H(r) = -sum_{v in S} r log r - gamma (1 - Q(S)) log gamma + gamma (H(q) + sum_{v in S} q log q)

with Q(S) = sum_{v in S} q(v) and H(p0) = log V. The fit precomputes H for every seen context
from the sparse tables, so scoring needs O(1) table lookups per position and no array over V.

Signals for a block row x (BOS-free, the tokens partition_causal receives), each depending
only on x[:t]:
    entropy[t]          = H(r_t), r_t = p3(. | context of t).
    lagged_surprise[t]  = -log r_{t-1}(x[t-1]) for t >= 1. Position 0 has no observed token, so
                          it holds the expected surprise H(r_0) of the (bos, bos) start context.
    novelty[t]          = min(history, (t-1) - j) for the largest j < t-1 with j >= 1 and
                          (x[j-1], x[j]) == (x[t-2], x[t-1]), else history (also for t < 2).

Fitting and scoring cost is reported by the caller as scorer cost (fit_token_count is stored);
it never enters the shared training compute counter.
"""

import copy
import hashlib
import math
import numbers
import os
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from span.data.manifests import DocManifest, check_disjoint

SCORER_FORMAT_VERSION = 1
SIGNALS = ("entropy", "lagged_surprise", "novelty")

_ORDER = 3
_KEY_LIMIT = 2**63
_DENSE_LIMIT = 65536
_COUNT_CHUNK_TOKENS = 1 << 22
_CHUNK_POSITIONS = 1 << 16
_DISCOUNT_RANGE = (0.1, 0.9)
_FLOAT16_MAX_EXACT_INT = 2048
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


# Hashing and deterministic npz files


def _hash_fields(fields: Sequence[tuple[str, object]]) -> str:
    """sha256 over named fields; arrays are hashed as little-endian dtype, shape, and bytes."""
    h = hashlib.sha256()
    for name, value in fields:
        h.update(name.encode() + b"\0")
        if isinstance(value, np.ndarray):
            array = np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
            h.update(f"{array.dtype.str}{array.shape}".encode() + b"\0")
            h.update(array.tobytes())
        elif isinstance(value, str):
            data = value.encode()
            h.update(len(data).to_bytes(8, "little") + data)
        elif isinstance(value, float):
            h.update(np.float64(value).astype("<f8").tobytes())
        elif isinstance(value, int):
            h.update(str(value).encode() + b"\0")
        else:
            raise TypeError(
                f"cannot hash field {name!r} of type {type(value).__name__}"
            )
    return h.hexdigest()


def _write_npz(path: str | os.PathLike, arrays: dict[str, np.ndarray]) -> None:
    """Write arrays to an .npz with fixed member order and timestamps, so bytes are reproducible."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w") as archive:
        for key in sorted(arrays):
            info = zipfile.ZipInfo(key + ".npy", date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            with archive.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(
                    member, np.asarray(arrays[key]), allow_pickle=False
                )
    os.replace(tmp, path)


def _read_npz(path: str | os.PathLike) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _get(arrays: dict[str, np.ndarray], key: str) -> np.ndarray:
    if key not in arrays:
        raise ValueError(f"artifact is missing {key!r}")
    return arrays[key]


def _scalar_int(arrays: dict[str, np.ndarray], key: str) -> int:
    value = _get(arrays, key)
    if value.shape != () or not np.issubdtype(value.dtype, np.integer):
        raise ValueError(f"{key} must be an integer scalar")
    return int(value)


def _scalar_str(arrays: dict[str, np.ndarray], key: str) -> str:
    value = _get(arrays, key)
    if value.shape != () or value.dtype.kind != "U":
        raise ValueError(f"{key} must be a string scalar")
    return str(value)


def _check_version(arrays: dict[str, np.ndarray]) -> None:
    version = _scalar_int(arrays, "format_version")
    if version != SCORER_FORMAT_VERSION:
        raise ValueError(
            f"unknown format version {version}; expected {SCORER_FORMAT_VERSION}"
        )


def _manifest_arrays(prefix: str, manifest: DocManifest) -> dict[str, np.ndarray]:
    return {
        f"{prefix}_doc_ids": np.array(manifest.doc_ids, dtype=np.str_),
        f"{prefix}_content_hashes": np.array(manifest.content_hashes, dtype=np.str_),
    }


def _load_manifest(arrays: dict[str, np.ndarray], prefix: str) -> DocManifest:
    ids, hashes = (
        _get(arrays, f"{prefix}_doc_ids"),
        _get(arrays, f"{prefix}_content_hashes"),
    )
    for array in (ids, hashes):
        if array.ndim != 1 or (array.size and array.dtype.kind != "U"):
            raise ValueError(f"{prefix} manifest arrays must be 1-D strings")
    return DocManifest(tuple(ids.tolist()), tuple(hashes.tolist()))


def _readonly(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


# Validation helpers


def _check_int(name: str, value, minimum: int) -> int:
    if not isinstance(value, numbers.Integral) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return int(value)


def _check_tokens(name: str, array, vocab_size: int, ndim: int) -> np.ndarray:
    if not isinstance(array, np.ndarray) or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be an integer numpy array")
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {array.shape}")
    if array.size and (array.min() < 0 or array.max() >= vocab_size):
        raise ValueError(f"{name} has ids outside [0, {vocab_size})")
    return array.astype(np.int64, copy=False)


def _check_discounts(discounts) -> tuple[float, float, float]:
    if len(discounts) != _ORDER:
        raise ValueError(f"discounts must have {_ORDER} values, got {len(discounts)}")
    out = tuple(float(d) for d in discounts)
    if not all(0.0 < d < 1.0 for d in out):
        raise ValueError(f"discounts must lie in (0, 1), got {out}")
    return out


def _auto_discount(counts: np.ndarray) -> float:
    n1, n2 = int((counts == 1).sum()), int((counts == 2).sum())
    if n1 + n2 == 0:
        return 0.5
    return min(_DISCOUNT_RANGE[1], max(_DISCOUNT_RANGE[0], n1 / (n1 + 2 * n2)))


def _lookup(keys: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Index of each query in sorted unique keys (clipped) and whether it was found."""
    index = np.searchsorted(keys, query)
    index = np.minimum(index, max(keys.size - 1, 0))
    found = keys[index] == query if keys.size else np.zeros(query.shape, dtype=bool)
    return index, found


def _xlogx(x: np.ndarray) -> np.ndarray:
    return x * np.log(x)


# Count tables


@dataclass(frozen=True, eq=False)
class _Tables:
    """Tables derived from the trigram counts; rebuilt identically on load."""

    p1: np.ndarray  # [V] unigram continuation distribution
    bigram_keys: np.ndarray  # sorted w * V + v with cc2(w, v) > 0
    bigram_cc: np.ndarray  # cc2(w, v)
    bigram_p2: np.ndarray  # p2(v | w) at each bigram key
    bigram_total: np.ndarray  # [V] sum_v cc2(w, v)
    bigram_types: np.ndarray  # [V] N(cc2(w, .))
    entropy2: np.ndarray  # [V] H(p2(. | w)); H(p1) when w has no successors
    context_keys: np.ndarray  # sorted u * V + w with a seen successor
    context_total: np.ndarray  # sum_v c(u, w, v)
    context_types: np.ndarray  # N(c(u, w, .))
    entropy3: np.ndarray  # H(p3(. | u, w)) per seen context
    start_entropy: float  # H(r) at the (bos, bos) context


def _mixture_entropy(group, n_groups, r, q, gamma, entropy_q) -> np.ndarray:
    """Closed-form H(a + gamma q) per group; r and q are given on each group's seen successors."""
    sum_rlogr = np.bincount(group, weights=_xlogx(r), minlength=n_groups)
    mass_q = np.bincount(group, weights=q, minlength=n_groups)
    sum_qlogq = np.bincount(group, weights=_xlogx(q), minlength=n_groups)
    return (
        -sum_rlogr
        - gamma * (1.0 - mass_q) * np.log(gamma)
        + gamma * (entropy_q + sum_qlogq)
    )


def _build_tables(
    vocab_size: int,
    bos_id: int,
    discounts: tuple[float, float, float],
    trigram_keys: np.ndarray,
    trigram_counts: np.ndarray,
) -> _Tables:
    V = vocab_size
    d1, d2, d3 = discounts

    bigram_keys, bigram_cc = np.unique(trigram_keys % (V * V), return_counts=True)
    bigram_w, bigram_v = bigram_keys // V, bigram_keys % V

    cc1 = np.bincount(bigram_v, minlength=V)
    seen1 = np.flatnonzero(cc1)
    total1 = int(cc1.sum())
    gamma1 = d1 * seen1.size / total1
    p1 = (np.maximum(cc1 - d1, 0.0) + d1 * seen1.size / V) / total1
    q1 = np.full(seen1.size, 1.0 / V)
    entropy1 = float(
        _mixture_entropy(
            np.zeros(seen1.size, dtype=np.int64), 1, p1[seen1], q1, gamma1, math.log(V)
        )[0]
    )

    w_keys, w_start, w_types = np.unique(
        bigram_w, return_index=True, return_counts=True
    )
    bigram_total = np.zeros(V, dtype=np.int64)
    bigram_types = np.zeros(V, dtype=np.int64)
    bigram_total[w_keys] = np.add.reduceat(bigram_cc, w_start)
    bigram_types[w_keys] = w_types
    gamma2 = d2 * w_types / bigram_total[w_keys]
    w_group = np.repeat(np.arange(w_keys.size), w_types)
    q2 = p1[bigram_v]
    bigram_p2 = (bigram_cc - d2) / bigram_total[bigram_w] + gamma2[w_group] * q2
    entropy2 = np.full(V, entropy1)
    entropy2[w_keys] = _mixture_entropy(
        w_group, w_keys.size, bigram_p2, q2, gamma2, entropy1
    )

    context = trigram_keys // V
    context_keys, c_start, context_types = np.unique(
        context, return_index=True, return_counts=True
    )
    context_total = np.add.reduceat(trigram_counts, c_start)
    gamma3 = d3 * context_types / context_total
    c_group = np.repeat(np.arange(context_keys.size), context_types)
    bigram_index, _ = _lookup(bigram_keys, trigram_keys % (V * V))
    q3 = bigram_p2[bigram_index]
    p3 = (trigram_counts - d3) / context_total[c_group] + gamma3[c_group] * q3
    entropy3 = _mixture_entropy(
        c_group, context_keys.size, p3, q3, gamma3, entropy2[context_keys % V]
    )

    start_key = np.array([bos_id * V + bos_id])
    start_index, start_found = _lookup(context_keys, start_key)
    start_entropy = float(
        entropy3[start_index[0]] if start_found[0] else entropy2[bos_id]
    )
    return _Tables(
        p1=_readonly(p1),
        bigram_keys=_readonly(bigram_keys),
        bigram_cc=_readonly(bigram_cc),
        bigram_p2=_readonly(bigram_p2),
        bigram_total=_readonly(bigram_total),
        bigram_types=_readonly(bigram_types),
        entropy2=_readonly(entropy2),
        context_keys=_readonly(context_keys),
        context_total=_readonly(context_total),
        context_types=_readonly(context_types),
        entropy3=_readonly(entropy3),
        start_entropy=start_entropy,
    )


# Scorer


@dataclass(frozen=True, eq=False)
class Normalizer:
    """Per-signal monotone quantile tables fitted on the calibration shard.

    tables[i] = (x, y): sorted distinct calibration quantile values x and their levels y; a value
    tied across several quantile levels maps to the midpoint of those levels.
    """

    scorer_hash: str
    calibration: DocManifest
    n_quantiles: int
    tables: tuple[tuple[np.ndarray, np.ndarray], ...]
    normalizer_hash: str = field(init=False)

    def __post_init__(self):
        if len(self.tables) != len(SIGNALS):
            raise ValueError(f"normalizer needs {len(SIGNALS)} tables")
        for x, y in self.tables:
            if x.ndim != 1 or x.shape != y.shape or x.size == 0:
                raise ValueError(
                    "normalizer tables must be matching non-empty 1-D arrays"
                )
            if not (np.all(np.diff(x) > 0) and np.all(np.diff(y) >= 0)):
                raise ValueError("normalizer tables must be increasing")
            if not (np.isfinite(x).all() and y.min() >= 0.0 and y.max() <= 1.0):
                raise ValueError(
                    "normalizer tables must be finite with levels in [0, 1]"
                )
            _readonly(x)
            _readonly(y)
        fields = [
            ("format_version", SCORER_FORMAT_VERSION),
            ("scorer_hash", self.scorer_hash),
            ("calibration", self.calibration.digest()),
            ("n_quantiles", self.n_quantiles),
        ]
        for name, (x, y) in zip(SIGNALS, self.tables):
            fields += [
                (f"{name}_x", x.astype(np.float64)),
                (f"{name}_y", y.astype(np.float64)),
            ]
        object.__setattr__(self, "normalizer_hash", _hash_fields(fields))


@dataclass(frozen=True, eq=False)
class NgramScorer:
    """Frozen order-3 interpolated Kneser-Ney scorer; build it with fit_scorer or load_scorer."""

    vocab_size: int
    bos_id: int
    discounts: tuple[float, float, float]
    history: int
    tokenizer_hash: str
    fit_manifest: DocManifest
    fit_token_count: int
    fit_tokens_digest: str
    trigram_keys: np.ndarray  # sorted unique (u * V + w) * V + v, int64
    trigram_counts: np.ndarray  # c(u, w, v) >= 1, int64
    normalizer: Normalizer | None = None
    order: int = field(default=_ORDER, init=False)
    scorer_hash: str = field(init=False)
    _tables: _Tables = field(init=False, repr=False)

    def __post_init__(self):
        V = _check_int("vocab_size", self.vocab_size, 1)
        if V**3 >= _KEY_LIMIT:
            raise ValueError(f"vocab_size {V} too large: V**3 must be < 2**63")
        bos = _check_int("bos_id", self.bos_id, 0)
        if bos >= V:
            raise ValueError(f"bos_id {bos} outside [0, {V})")
        _check_int("history", self.history, 1)
        _check_int("fit_token_count", self.fit_token_count, 1)
        object.__setattr__(self, "discounts", _check_discounts(self.discounts))
        if not isinstance(self.tokenizer_hash, str) or not self.tokenizer_hash:
            raise ValueError("tokenizer_hash must be a non-empty str")
        if not isinstance(self.fit_manifest, DocManifest):
            raise TypeError("fit_manifest must be a DocManifest")
        keys = np.asarray(self.trigram_keys)
        counts = np.asarray(self.trigram_counts)
        if keys.dtype != np.int64 or counts.dtype != np.int64:
            raise ValueError("trigram keys and counts must be int64")
        if keys.ndim != 1 or keys.shape != counts.shape or keys.size == 0:
            raise ValueError(
                "trigram keys and counts must be matching non-empty 1-D arrays"
            )
        if not (np.all(np.diff(keys) > 0) and keys[0] >= 0 and keys[-1] < V**3):
            raise ValueError("trigram keys must be sorted, unique, and in [0, V**3)")
        if counts.min() < 1 or int(counts.sum()) != self.fit_token_count:
            raise ValueError("trigram counts must be >= 1 and sum to fit_token_count")
        object.__setattr__(self, "trigram_keys", _readonly(keys.copy()))
        object.__setattr__(self, "trigram_counts", _readonly(counts.copy()))
        scorer_hash = _hash_fields(
            [
                ("format_version", SCORER_FORMAT_VERSION),
                ("vocab_size", V),
                ("bos_id", bos),
                ("order", self.order),
                ("discounts", np.array(self.discounts, dtype=np.float64)),
                ("history", self.history),
                ("tokenizer_hash", self.tokenizer_hash),
                ("fit_manifest", self.fit_manifest.digest()),
                ("fit_tokens_digest", self.fit_tokens_digest),
                ("fit_token_count", self.fit_token_count),
                ("trigram_keys", self.trigram_keys),
                ("trigram_counts", self.trigram_counts),
            ]
        )
        object.__setattr__(self, "scorer_hash", scorer_hash)
        if self.normalizer is not None and self.normalizer.scorer_hash != scorer_hash:
            raise ValueError("normalizer was fitted for a different scorer")
        object.__setattr__(
            self,
            "_tables",
            _build_tables(
                V, bos, self.discounts, self.trigram_keys, self.trigram_counts
            ),
        )

    @property
    def normalizer_hash(self) -> str | None:
        return None if self.normalizer is None else self.normalizer.normalizer_hash

    def _with_normalizer(self, normalizer: Normalizer) -> "NgramScorer":
        """Copy with normalizer attached; shares the verified read-only arrays and tables."""
        if normalizer.scorer_hash != self.scorer_hash:
            raise ValueError("normalizer was fitted for a different scorer")
        out = copy.copy(self)
        object.__setattr__(out, "normalizer", normalizer)
        return out


def _count_trigrams(
    sequences: list[np.ndarray], vocab_size: int, bos_id: int
) -> tuple[np.ndarray, np.ndarray, str, int]:
    """Sorted unique trigram keys, their counts, a digest of the fit tokens, and the token total."""
    V = vocab_size
    digest = hashlib.sha256()
    pending, pending_tokens = [], 0
    merged_keys = np.zeros(0, dtype=np.int64)
    merged_counts = np.zeros(0, dtype=np.int64)

    def merge(keys_list, counts_list):
        keys = np.concatenate(keys_list)
        counts = np.concatenate(counts_list)
        order = np.argsort(keys, kind="stable")
        keys, counts = keys[order], counts[order]
        unique, start = np.unique(keys, return_index=True)
        return unique, np.add.reduceat(counts, start) if keys.size else counts

    def flush():
        nonlocal merged_keys, merged_counts, pending, pending_tokens
        if pending:
            keys, counts = np.unique(np.concatenate(pending), return_counts=True)
            merged_keys, merged_counts = merge(
                [merged_keys, keys], [merged_counts, counts.astype(np.int64)]
            )
        pending, pending_tokens = [], 0

    total = 0
    for x in sequences:
        digest.update(x.size.to_bytes(8, "little"))
        digest.update(x.astype("<i4").tobytes())
        if x.size == 0:
            continue
        padded = np.concatenate([np.array([bos_id, bos_id], dtype=np.int64), x])
        pending.append((padded[:-2] * V + padded[1:-1]) * V + padded[2:])
        pending_tokens += x.size
        total += x.size
        if pending_tokens >= _COUNT_CHUNK_TOKENS:
            flush()
    flush()
    return merged_keys, merged_counts, digest.hexdigest(), total


def fit_scorer(
    sequences: list[np.ndarray],
    manifest: DocManifest,
    *,
    vocab_size: int,
    bos_id: int,
    tokenizer_hash: str,
    exclude: Iterable[DocManifest],
    discounts: Sequence[float] | None = None,
    history: int = 256,
) -> NgramScorer:
    """Fit the scorer on the scorer shard: sequences[i] holds the token ids of manifest entry i.

    exclude lists the manifests the scorer shard must not overlap (training stream, calibration,
    development, test). They are checked before counting and are not part of the artifact.
    """
    if not isinstance(manifest, DocManifest):
        raise TypeError("manifest must be a DocManifest")
    if isinstance(exclude, DocManifest):
        raise TypeError("exclude must be a sequence of DocManifest")
    # A one-shot iterator would be used up by the type check and skip the overlap check.
    exclude = tuple(exclude)
    if not all(isinstance(m, DocManifest) for m in exclude):
        raise TypeError("exclude must be a sequence of DocManifest")
    for other in exclude:
        check_disjoint(manifest, other)
    V = _check_int("vocab_size", vocab_size, 1)
    if V**3 >= _KEY_LIMIT:
        raise ValueError(f"vocab_size {V} too large: V**3 must be < 2**63")
    bos = _check_int("bos_id", bos_id, 0)
    if bos >= V:
        raise ValueError(f"bos_id {bos} outside [0, {V})")
    _check_int("history", history, 1)
    if discounts is not None:
        discounts = _check_discounts(discounts)
    if len(sequences) != len(manifest):
        raise ValueError(
            f"{len(sequences)} sequences for a manifest of {len(manifest)} documents"
        )
    sequences = [
        _check_tokens(f"sequences[{i}]", x, V, ndim=1) for i, x in enumerate(sequences)
    ]
    keys, counts, tokens_digest, total = _count_trigrams(sequences, V, bos)
    if total == 0:
        raise ValueError("fit sequences contain no tokens")
    if discounts is None:
        bigram_keys, bigram_cc = np.unique(keys % (V * V), return_counts=True)
        cc1 = np.bincount(bigram_keys % V, minlength=V)
        discounts = tuple(_auto_discount(c) for c in (cc1[cc1 > 0], bigram_cc, counts))
    return NgramScorer(
        vocab_size=V,
        bos_id=bos,
        discounts=discounts,
        history=history,
        tokenizer_hash=tokenizer_hash,
        fit_manifest=manifest,
        fit_token_count=total,
        fit_tokens_digest=tokens_digest,
        trigram_keys=keys,
        trigram_counts=counts,
    )


# Scoring


@dataclass(frozen=True, eq=False)
class ScoreArrays:
    """Per-position signals, each [N, T]: float64 from score_blocks, float16 from a cache."""

    entropy: np.ndarray
    lagged_surprise: np.ndarray
    novelty: np.ndarray

    def __post_init__(self):
        arrays = [getattr(self, name) for name in SIGNALS]
        if not all(isinstance(a, np.ndarray) and a.dtype.kind == "f" for a in arrays):
            raise ValueError("scores must be floating numpy arrays")
        if arrays[0].ndim != 2 or any(a.shape != arrays[0].shape for a in arrays):
            raise ValueError(
                f"scores must share one [N, T] shape, got {[a.shape for a in arrays]}"
            )


def _context_entropy(scorer: NgramScorer, u: np.ndarray, w: np.ndarray) -> np.ndarray:
    tables = scorer._tables
    index, found = _lookup(tables.context_keys, u * scorer.vocab_size + w)
    return np.where(found, tables.entropy3[index], tables.entropy2[w])


def _probability(
    scorer: NgramScorer, u: np.ndarray, w: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """r(v | u, w) elementwise, by the same formulas as the fit-time tables."""
    V, tables = scorer.vocab_size, scorer._tables
    _, d2, d3 = scorer.discounts
    p1 = tables.p1[v]
    b_index, b_found = _lookup(tables.bigram_keys, w * V + v)
    cc2 = np.where(b_found, tables.bigram_cc[b_index], 0)
    w_total = tables.bigram_total[w]
    p2 = np.where(
        w_total > 0,
        (np.maximum(cc2 - d2, 0.0) + d2 * tables.bigram_types[w] * p1)
        / np.maximum(w_total, 1),
        p1,
    )
    context = u * V + w
    c_index, c_found = _lookup(tables.context_keys, context)
    t_index, t_found = _lookup(scorer.trigram_keys, context * V + v)
    c3 = np.where(t_found, scorer.trigram_counts[t_index], 0)
    p3 = (np.maximum(c3 - d3, 0.0) + d3 * tables.context_types[c_index] * p2) / (
        tables.context_total[c_index]
    )
    return np.where(c_found, p3, p2)


def _novelty(x: np.ndarray, vocab_size: int, history: int) -> np.ndarray:
    n, T = x.shape
    out = np.full((n, T), float(history))
    if T < 3:
        return out
    # codes[:, k] identifies the bigram that ends at position k + 1.
    codes = (x[:, :-1] * vocab_size + x[:, 1:]).ravel()
    rows = np.repeat(np.arange(n), T - 1)
    order = np.lexsort((codes, rows))  # by row, then code, then position (stable)
    same = (codes[order[1:]] == codes[order[:-1]]) & (
        rows[order[1:]] == rows[order[:-1]]
    )
    distance = np.full(codes.size, history, dtype=np.int64)
    distance[order[1:][same]] = np.minimum(order[1:][same] - order[:-1][same], history)
    out[:, 2:] = distance.reshape(n, T - 1)[:, :-1]
    return out


def score_blocks(scorer: NgramScorer, blocks: np.ndarray) -> ScoreArrays:
    """Score BOS-free blocks [N, T]; each row starts from the (bos, bos) context independently."""
    V = scorer.vocab_size
    blocks = _check_tokens("blocks", blocks, V, ndim=2)
    n, T = blocks.shape
    if T == 0:
        raise ValueError("blocks must have T >= 1")
    out = {name: np.empty((n, T)) for name in SIGNALS}
    rows_per_chunk = max(1, _CHUNK_POSITIONS // T)
    for start in range(0, n, rows_per_chunk):
        x = blocks[start : start + rows_per_chunk]
        rows = slice(start, start + x.shape[0])
        padded = np.concatenate(
            [np.full((x.shape[0], 2), scorer.bos_id, dtype=np.int64), x], axis=1
        )
        u, w = padded[:, :T], padded[:, 1 : T + 1]
        out["entropy"][rows] = _context_entropy(scorer, u, w)
        lagged = out["lagged_surprise"][rows]
        lagged[:, 0] = scorer._tables.start_entropy
        if T > 1:
            lagged[:, 1:] = -np.log(
                _probability(scorer, u[:, :-1], w[:, :-1], x[:, :-1])
            )
        out["novelty"][rows] = _novelty(x, V, scorer.history)
    return ScoreArrays(**out)


def dense_distribution(scorer: NgramScorer, context: tuple[int, int]) -> np.ndarray:
    """Full r(. | u, w) over the vocabulary; a test reference for small V only."""
    V = scorer.vocab_size
    if V > _DENSE_LIMIT:
        raise ValueError(f"dense_distribution needs V <= {_DENSE_LIMIT}, got {V}")
    if len(context) != 2:
        raise ValueError(f"context must be (u, w), got {context!r}")
    u, w = (_check_int("context id", c, 0) for c in context)
    if u >= V or w >= V:
        raise ValueError(f"context {context} outside [0, {V})")
    v = np.arange(V)
    return _probability(scorer, np.full(V, u), np.full(V, w), v)


# Normalization


def _quantile_table(
    values: np.ndarray, n_quantiles: int
) -> tuple[np.ndarray, np.ndarray]:
    levels = np.linspace(0.0, 1.0, n_quantiles)
    quantiles = np.maximum.accumulate(np.quantile(values, levels))
    x, first, size = np.unique(quantiles, return_index=True, return_counts=True)
    y = (levels[first] + levels[first + size - 1]) / 2
    return x, y


def fit_normalizer(
    scorer: NgramScorer,
    scores: ScoreArrays,
    calibration: DocManifest,
    *,
    n_quantiles: int = 1025,
) -> NgramScorer:
    """Return a copy of scorer with quantile normalization fitted on calibration-shard scores."""
    if not isinstance(calibration, DocManifest):
        raise TypeError("calibration must be a DocManifest")
    check_disjoint(calibration, scorer.fit_manifest)
    n_quantiles = _check_int("n_quantiles", n_quantiles, 2)
    if not isinstance(scores, ScoreArrays) or scores.entropy.size == 0:
        raise ValueError("scores must be non-empty ScoreArrays")
    tables = []
    for name in SIGNALS:
        values = getattr(scores, name).astype(np.float64).ravel()
        if not np.isfinite(values).all():
            raise ValueError(f"{name} calibration scores must be finite")
        tables.append(_quantile_table(values, n_quantiles))
    normalizer = Normalizer(scorer.scorer_hash, calibration, n_quantiles, tuple(tables))
    return scorer._with_normalizer(normalizer)


def normalize(scorer: NgramScorer, scores: ScoreArrays) -> ScoreArrays:
    """Map raw scores to [0, 1] with the frozen calibration tables (elementwise, monotone)."""
    if scorer.normalizer is None:
        raise ValueError("scorer has no normalizer; call fit_normalizer first")
    return ScoreArrays(
        *[
            np.interp(getattr(scores, name).astype(np.float64), x, y)
            for name, (x, y) in zip(SIGNALS, scorer.normalizer.tables)
        ]
    )


# Artifact


def save_scorer(path: str | os.PathLike, scorer: NgramScorer) -> None:
    arrays = {
        "format_version": np.array(SCORER_FORMAT_VERSION, dtype=np.int64),
        "vocab_size": np.array(scorer.vocab_size, dtype=np.int64),
        "bos_id": np.array(scorer.bos_id, dtype=np.int64),
        "order": np.array(scorer.order, dtype=np.int64),
        "discounts": np.array(scorer.discounts, dtype="<f8"),
        "history": np.array(scorer.history, dtype=np.int64),
        "tokenizer_hash": np.array(scorer.tokenizer_hash, dtype=np.str_),
        "fit_token_count": np.array(scorer.fit_token_count, dtype=np.int64),
        "fit_tokens_digest": np.array(scorer.fit_tokens_digest, dtype=np.str_),
        "trigram_keys": scorer.trigram_keys.astype("<i8"),
        "trigram_counts": scorer.trigram_counts.astype("<i8"),
        "scorer_hash": np.array(scorer.scorer_hash, dtype=np.str_),
        **_manifest_arrays("fit", scorer.fit_manifest),
    }
    if scorer.normalizer is not None:
        norm = scorer.normalizer
        arrays["normalizer_n_quantiles"] = np.array(norm.n_quantiles, dtype=np.int64)
        arrays["normalizer_hash"] = np.array(norm.normalizer_hash, dtype=np.str_)
        arrays.update(_manifest_arrays("calibration", norm.calibration))
        for name, (x, y) in zip(SIGNALS, norm.tables):
            arrays[f"normalizer_{name}_x"] = x.astype("<f8")
            arrays[f"normalizer_{name}_y"] = y.astype("<f8")
    _write_npz(path, arrays)


def load_scorer(path: str | os.PathLike) -> NgramScorer:
    """Load and verify a scorer artifact; raise ValueError on any hash or format mismatch."""
    arrays = _read_npz(path)
    _check_version(arrays)
    if _scalar_int(arrays, "order") != _ORDER:
        raise ValueError(f"artifact order must be {_ORDER}")
    discounts = _get(arrays, "discounts")
    if discounts.shape != (_ORDER,) or discounts.dtype.kind != "f":
        raise ValueError("discounts must be a float array of 3 values")
    scorer = NgramScorer(
        vocab_size=_scalar_int(arrays, "vocab_size"),
        bos_id=_scalar_int(arrays, "bos_id"),
        discounts=tuple(discounts.tolist()),
        history=_scalar_int(arrays, "history"),
        tokenizer_hash=_scalar_str(arrays, "tokenizer_hash"),
        fit_manifest=_load_manifest(arrays, "fit"),
        fit_token_count=_scalar_int(arrays, "fit_token_count"),
        fit_tokens_digest=_scalar_str(arrays, "fit_tokens_digest"),
        trigram_keys=_get(arrays, "trigram_keys").astype(np.int64),
        trigram_counts=_get(arrays, "trigram_counts").astype(np.int64),
    )
    if scorer.scorer_hash != _scalar_str(arrays, "scorer_hash"):
        raise ValueError("scorer_hash does not match the artifact contents")
    if "normalizer_hash" not in arrays:
        return scorer
    tables = []
    for name in SIGNALS:
        x = _get(arrays, f"normalizer_{name}_x").astype(np.float64)
        y = _get(arrays, f"normalizer_{name}_y").astype(np.float64)
        tables.append((x, y))
    normalizer = Normalizer(
        scorer.scorer_hash,
        _load_manifest(arrays, "calibration"),
        _scalar_int(arrays, "normalizer_n_quantiles"),
        tuple(tables),
    )
    if normalizer.normalizer_hash != _scalar_str(arrays, "normalizer_hash"):
        raise ValueError("normalizer_hash does not match the artifact contents")
    return scorer._with_normalizer(normalizer)


# Score cache


def blocks_digest(blocks: np.ndarray) -> str:
    """sha256 over the block shape and int32 little-endian token bytes."""
    if not isinstance(blocks, np.ndarray) or not np.issubdtype(
        blocks.dtype, np.integer
    ):
        raise ValueError("blocks must be an integer numpy array")
    if blocks.size and (
        blocks.min() < np.iinfo(np.int32).min or blocks.max() > np.iinfo(np.int32).max
    ):
        raise ValueError("blocks ids must fit in int32")
    return _hash_fields(
        [("shape", str(blocks.shape)), ("tokens", blocks.astype("<i4"))]
    )


def _cache_hash(arrays: dict[str, np.ndarray]) -> str:
    return _hash_fields(
        [
            ("format_version", int(arrays["format_version"])),
            ("scorer_hash", str(arrays["scorer_hash"])),
            ("blocks_digest", str(arrays["blocks_digest"])),
        ]
        + [(name, arrays[name]) for name in SIGNALS]
    )


def _check_float16_exact(scores: ScoreArrays) -> None:
    # novelty holds integers up to history (positions 0 and 1 hold history itself); float16
    # stores integers exactly only up to 2048.
    novelty = scores.novelty[np.isfinite(scores.novelty)]
    if novelty.size and np.abs(novelty).max() > _FLOAT16_MAX_EXACT_INT:
        raise ValueError(
            f"novelty above {_FLOAT16_MAX_EXACT_INT} is not exact in float16; "
            f"use history <= {_FLOAT16_MAX_EXACT_INT}"
        )
    limit = float(np.finfo(np.float16).max)
    for name in SIGNALS:
        values = getattr(scores, name)
        finite = values[np.isfinite(values)]
        if finite.size and np.abs(finite).max() > limit:
            raise ValueError(f"{name} magnitude above {limit:g} overflows float16")


def save_score_cache(
    path: str | os.PathLike,
    scores: ScoreArrays,
    *,
    scorer_hash: str,
    blocks: np.ndarray,
) -> None:
    """Store raw scores as float16 [N, T], keyed by scorer_hash and the scored blocks."""
    if scores.entropy.shape != np.shape(blocks):
        raise ValueError(
            f"scores shape {scores.entropy.shape} does not match blocks shape {np.shape(blocks)}"
        )
    _check_float16_exact(scores)
    arrays = {name: getattr(scores, name).astype("<f2") for name in SIGNALS}
    arrays["format_version"] = np.array(SCORER_FORMAT_VERSION, dtype=np.int64)
    arrays["scorer_hash"] = np.array(scorer_hash, dtype=np.str_)
    arrays["blocks_digest"] = np.array(blocks_digest(blocks), dtype=np.str_)
    arrays["cache_hash"] = np.array(_cache_hash(arrays), dtype=np.str_)
    _write_npz(path, arrays)


def load_score_cache(
    path: str | os.PathLike, *, scorer_hash: str, blocks_digest: str
) -> ScoreArrays:
    """Load float16 cached scores after checking the scorer, blocks, and cache hashes."""
    arrays = _read_npz(path)
    _check_version(arrays)
    if _scalar_str(arrays, "scorer_hash") != scorer_hash:
        raise ValueError("score cache was built with a different scorer_hash")
    if _scalar_str(arrays, "blocks_digest") != blocks_digest:
        raise ValueError("score cache was built for different blocks")
    for name in SIGNALS:
        if _get(arrays, name).dtype != np.float16:
            raise ValueError(f"cached {name} must be float16")
    if _cache_hash(arrays) != _scalar_str(arrays, "cache_hash"):
        raise ValueError("cache hash does not verify")
    return ScoreArrays(*[arrays[name] for name in SIGNALS])
