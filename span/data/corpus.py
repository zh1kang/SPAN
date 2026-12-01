"""FineWeb-Edu sample/10BT documents, deduplication, and split assignment (SPAN.md 5.2, 5.4, 7).

Identity. doc_id is the parquet column `id`; a repeated doc_id raises. doc_key(doc_id) is the
first 8 bytes of sha256(doc_id) read as a big-endian uint64. content_hash(text) is the sha256
of the raw UTF-8 text.

Exact duplicates. Among documents with one content_hash, the copy with the smallest doc_key is
kept and the others are dropped before split assignment, so the result does not depend on file
or row order and no manifest repeats a content_hash.

Near duplicates (numpy MinHash; datasketch is not used). Shingles are token-id 5-grams of the
document's token sequence (a document with fewer than 5 tokens is one shingle). Each shingle
maps to x in [0, p), p = 2**32 - 5, by a base-65537 polynomial over (token + 1); permutation i
is the universal hash h_i(x) = (a_i x + b_i) mod p with a_i, b_i drawn from
default_rng(minhash.seed). The signature holds 128 minima. LSH uses 32 bands of 4 rows (a pair
at Jaccard 0.8 shares a band with probability 1 - (1 - 0.8**4)**32 > 1 - 1e-7). A pair that
shares a band and has estimated Jaccard (the fraction of equal signature entries) >= 0.6 is a
candidate; a candidate is confirmed when the exact Jaccard similarity of the two shingle sets
is >= 0.8.

Split assignment (assign_splits) has two stages, because quotas are counted in tokens of a
tokenizer fit on train text only:
1. The holdout band is every document with doc_key < reserve_fraction * 2**64. Every other
   document is train. The tokenizer sample comes only from outside the band.
2. After tokenization, the band is walked in ascending doc_key and fills test, then dev, then
   calibration, then scorer, until each token quota is reached (the last document may
   overshoot). The calibration quota counts tokens in full block_size blocks, the tokens the
   normalizer and quantile table see; the other quotas count every token. A band document
   that is a near duplicate of a document already in a holdout split is skipped (removed).
   Band documents left over join train. If the band cannot fill every quota, assignment
   raises.
3. Every train document that is a near duplicate of any holdout document is removed. Holdout
   documents are never removed because of train documents.
Split codes are SPLITS indices (train = 0); a removed document has code -1 - index of the split
it would have joined.
"""

import hashlib
import json
import logging
import os
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq

from span.data.blocks import ranges
from span.data.manifests import sha256_file

FINEWEB_REPO = "HuggingFaceFW/fineweb-edu"
FINEWEB_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
FINEWEB_PATTERN = "sample/10BT/*"
SPLITS = ("train", "scorer", "calibration", "dev", "test")
HOLDOUT_FILL_ORDER = ("test", "dev", "calibration", "scorer")

# Cache and temp locations that must stay under --root (SPAN.md 12.1).
ROOT_ENV_VARS = {
    "HF_HOME": "hf_home",
    "HF_DATASETS_CACHE": "hf_home/datasets",
    "HF_HUB_CACHE": "hf_cache",
    "HF_XET_CACHE": "hf_home/xet",
    "TMPDIR": "tmp",
    "XDG_CACHE_HOME": "xdg_cache",
    "PIP_CACHE_DIR": "pip_cache",
    "CONDA_PKGS_DIRS": "conda_pkgs",
}

_PRIME = 4294967291  # largest prime below 2**32
_BASE = 65537
_READ_BATCH = 8192

logger = logging.getLogger(__name__)


def configure_root_env(root: str | os.PathLike) -> dict[str, str]:
    """Point every cache/temp variable at a directory under root.

    A set value is kept only if it resolves (symlinks followed) under root; any other set value
    is replaced by the default under root, and the replacement is logged.
    """
    root = Path(root).resolve()
    resolved = {}
    for var, sub in ROOT_ENV_VARS.items():
        value = os.environ.get(var)
        if not value or not Path(value).resolve().is_relative_to(root):
            default = str(root / sub)
            if value:
                logger.warning(
                    "%s=%s resolves outside root %s; using %s",
                    var,
                    value,
                    root,
                    default,
                )
            value = default
        Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[var] = value
        resolved[var] = value
    tempfile.tempdir = None  # tempfile caches its directory; re-read TMPDIR on next use
    return resolved


def raw_dir(root: str | os.PathLike) -> Path:
    return Path(root).resolve() / "raw"


def download_fineweb_edu(root: str | os.PathLike) -> Path:
    """Download the pinned sample/10BT files under root and record their sha256 hashes.

    Needs network access: run on a login or visualization node, never on a compute node.
    """
    from huggingface_hub import snapshot_download

    root = Path(root).resolve()
    local = raw_dir(root) / "fineweb-edu"
    snapshot_download(
        repo_id=FINEWEB_REPO,
        repo_type="dataset",
        revision=FINEWEB_REVISION,
        allow_patterns=[FINEWEB_PATTERN],
        local_dir=local,
        cache_dir=root / "hf_cache",
    )
    names = sorted(
        p.relative_to(local).as_posix()
        for p in (local / FINEWEB_PATTERN.rstrip("/*")).glob("*.parquet")
    )
    if not names:
        raise FileNotFoundError(f"no parquet files under {local}")
    record = {
        "repo": FINEWEB_REPO,
        "revision": FINEWEB_REVISION,
        "pattern": FINEWEB_PATTERN,
        "files": [
            {
                "name": name,
                "size": (local / name).stat().st_size,
                "sha256": sha256_file(local / name),
            }
            for name in names
        ],
    }
    path = raw_dir(root) / "dataset_files.json"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=1) + "\n")
    os.replace(tmp, path)
    return local


# Configuration


@dataclass(frozen=True)
class MinHashConfig:
    shingle: int = 5
    num_perm: int = 128
    bands: int = 32
    rows: int = 4
    candidate_threshold: float = 0.6  # estimated Jaccard needed before the exact check
    threshold: float = 0.8  # exact shingle Jaccard of a confirmed pair
    seed: int = 0

    def __post_init__(self):
        if self.shingle < 1 or self.bands < 1 or self.rows < 1:
            raise ValueError("shingle, bands, and rows must be >= 1")
        if self.bands * self.rows != self.num_perm:
            raise ValueError(
                f"bands x rows must equal num_perm, got {self.bands} x {self.rows} "
                f"!= {self.num_perm}"
            )
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {self.threshold}")
        if not 0.0 <= self.candidate_threshold <= self.threshold:
            raise ValueError(
                f"candidate_threshold must be in [0, threshold], got "
                f"{self.candidate_threshold}"
            )


def _default_split_tokens() -> dict[str, int]:
    # SPAN.md fixes scorer and calibration (calibration counts full-block tokens); dev and test
    # sizes are approved defaults.
    return {
        "scorer": 100_000_000,
        "calibration": 10_000_000,
        "dev": 10_000_000,
        "test": 10_000_000,
    }


@dataclass(frozen=True)
class DataConfig:
    revision: str = FINEWEB_REVISION
    num_files: int = 14  # sorted prefix of the sample/10BT files
    reserve_fraction: float = 0.05
    split_tokens: Mapping[str, int] = field(default_factory=_default_split_tokens)
    tokenizer_sample_bytes: int = 1_000_000_000
    vocab_size: int = 16384
    block_size: int = 1024
    data_seed: int = 0
    minhash: MinHashConfig = field(default_factory=MinHashConfig)
    # 1B NTP reference tokens x (0.3 x 4 + 0.7): the compute-matched mean-size-4 budget.
    required_train_tokens: int = 1_900_000_000

    def __post_init__(self):
        quotas = dict(self.split_tokens)
        if set(quotas) != set(HOLDOUT_FILL_ORDER):
            raise ValueError(
                f"split_tokens needs exactly {HOLDOUT_FILL_ORDER}, got {sorted(quotas)}"
            )
        for name, value in quotas.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"split_tokens[{name!r}] must be an int >= 1")
        object.__setattr__(self, "split_tokens", {s: quotas[s] for s in SPLITS[1:]})
        if not isinstance(self.minhash, MinHashConfig):
            raise TypeError("minhash must be a MinHashConfig")
        if not 0.0 < self.reserve_fraction < 1.0:
            raise ValueError("reserve_fraction must be in (0, 1)")
        if not 258 <= self.vocab_size <= 65535:
            raise ValueError(
                "vocab_size must be in [258, 65535] (uint16 token storage)"
            )
        for name in (
            "num_files",
            "tokenizer_sample_bytes",
            "block_size",
            "required_train_tokens",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")

    def to_json(self) -> dict:
        return asdict(self) | {"split_tokens": dict(self.split_tokens)}

    @classmethod
    def from_json(cls, data: Mapping) -> "DataConfig":
        """Build from a (possibly partial) JSON object; missing keys take the defaults."""
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys {sorted(unknown)}")
        values = dict(data)
        if "minhash" in values:
            minhash = dict(values["minhash"])
            extra = set(minhash) - {f.name for f in fields(MinHashConfig)}
            if extra:
                raise ValueError(f"unknown minhash keys {sorted(extra)}")
            values["minhash"] = MinHashConfig(**minhash)
        return cls(**values)

    def config_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_json(), sort_keys=True).encode()
        ).hexdigest()


# Documents


class Document(NamedTuple):
    doc_id: str
    text: str


def iter_documents(
    parquet_dir: str | os.PathLike, files: Sequence[str]
) -> Iterator[Document]:
    """Documents of the named parquet files in sorted file order and row order."""
    seen = set()
    for name in sorted(files):
        parquet = pq.ParquetFile(Path(parquet_dir) / name)
        for batch in parquet.iter_batches(
            columns=["id", "text"], batch_size=_READ_BATCH
        ):
            ids = batch.column("id").to_pylist()
            texts = batch.column("text").to_pylist()
            for doc_id, text in zip(ids, texts):
                if not isinstance(doc_id, str):
                    raise TypeError(
                        f"{name}: id must be a non-null str, got {doc_id!r}"
                    )
                if not isinstance(text, str):
                    raise TypeError(
                        f"{name}: text of {doc_id!r} must be a non-null str"
                    )
                if doc_id in seen:
                    raise ValueError(f"{name}: repeated doc_id {doc_id!r}")
                seen.add(doc_id)
                yield Document(doc_id, text)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def doc_key(doc_id: str) -> int:
    return int.from_bytes(hashlib.sha256(doc_id.encode("utf-8")).digest()[:8], "big")


def reserve_bound(reserve_fraction: float) -> int:
    """Holdout band: doc_key < reserve_bound(reserve_fraction)."""
    if not 0.0 < reserve_fraction < 1.0:
        raise ValueError("reserve_fraction must be in (0, 1)")
    return int(reserve_fraction * 2**64)


def exact_duplicates(keys: np.ndarray, hashes: Sequence[str]) -> tuple[np.ndarray, int]:
    """Keep mask (smallest key per content hash) and the number of hashes with several copies."""
    keys = np.asarray(keys, dtype=np.uint64).tolist()
    if len(keys) != len(hashes):
        raise ValueError("keys and hashes must have the same length")
    best: dict[str, int] = {}
    for i, h in enumerate(hashes):
        j = best.get(h)
        if j is None or keys[i] < keys[j]:
            best[h] = i
    keep = np.zeros(len(keys), dtype=bool)
    keep[list(best.values())] = True
    groups = sum(1 for c in Counter(hashes).values() if c > 1)
    return keep, groups


def split_code(split: str) -> int:
    return SPLITS.index(split)


def removed_code(split: str) -> int:
    """Code of a document removed as a near duplicate while it was destined for split."""
    return -1 - SPLITS.index(split)


# MinHash


def _hash_params(cfg: MinHashConfig) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(cfg.seed)
    a = rng.integers(1, _PRIME, size=cfg.num_perm, dtype=np.uint64)
    b = rng.integers(0, _PRIME, size=cfg.num_perm, dtype=np.uint64)
    return a, b


def _shingle_values(
    seqs: Sequence[np.ndarray], k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Shingle hash values of all documents, back to back, and each document's first index."""
    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    counts = np.where(lengths >= k, lengths - k + 1, 1)
    first = np.cumsum(counts) - counts
    values = np.empty(int(counts.sum()), dtype=np.uint64)
    long = lengths >= k
    if long.any():
        flat = np.concatenate([np.asarray(s) for s in seqs]).astype(np.uint64)
        offsets = np.cumsum(lengths) - lengths
        starts = ranges(offsets[long], counts[long])
        x = np.zeros(len(starts), dtype=np.uint64)
        for j in range(k):
            x = (x * np.uint64(_BASE) + flat[starts + j] + np.uint64(1)) % np.uint64(
                _PRIME
            )
        values[ranges(first[long], counts[long])] = x
    for d in np.flatnonzero(~long):
        v = 0
        for t in np.asarray(seqs[d]).tolist():
            v = (v * _BASE + t + 1) % _PRIME
        values[first[d]] = v
    return values, first


def minhash_signatures(
    token_seqs: Sequence[np.ndarray], cfg: MinHashConfig
) -> np.ndarray:
    """MinHash signatures [N, num_perm] uint32 over token-id shingles."""
    n = len(token_seqs)
    signatures = np.empty((n, cfg.num_perm), dtype=np.uint32)
    if n == 0:
        return signatures
    values, first = _shingle_values(token_seqs, cfg.shingle)
    a, b = _hash_params(cfg)
    for i in range(cfg.num_perm):
        hashed = (a[i] * values + b[i]) % np.uint64(_PRIME)  # < p**2 < 2**64, exact
        signatures[:, i] = np.minimum.reduceat(hashed, first)
    return signatures


def shingle_set(seq: np.ndarray, k: int) -> np.ndarray:
    """Sorted unique shingles of seq as opaque fixed-width keys (exact, no hashing).

    A sequence shorter than k is one shingle, padded with -1 so it equals no k-gram.
    """
    seq = np.asarray(seq, dtype=np.int64)
    if len(seq) < k:
        grams = np.full((1, k), -1, dtype=np.int64)
        grams[0, : len(seq)] = seq
    else:
        grams = np.lib.stride_tricks.sliding_window_view(seq, k)
    grams = np.ascontiguousarray(grams)
    return np.unique(grams.view(np.dtype((np.void, 8 * k))).reshape(-1))


def exact_jaccard(a: np.ndarray, b: np.ndarray, k: int) -> float:
    x, y = shingle_set(a, k), shingle_set(b, k)
    common = len(np.intersect1d(x, y, assume_unique=True))
    return common / (len(x) + len(y) - common)


def _band_hash(columns: np.ndarray) -> np.ndarray:
    """A uint64 bucket id per row; collisions only add candidates, which are then confirmed."""
    h = np.full(len(columns), 0xCBF29CE484222325, dtype=np.uint64)
    for j in range(columns.shape[1]):
        h = (h ^ columns[:, j].astype(np.uint64)) * np.uint64(0x100000001B3)
    return h


def near_duplicate_pairs(
    query_seqs: Sequence[np.ndarray],
    query_sigs: np.ndarray,
    index_seqs: Sequence[np.ndarray],
    index_sigs: np.ndarray,
    cfg: MinHashConfig,
) -> np.ndarray:
    """Confirmed (query row, index row) pairs, sorted; pairs of a row with itself are kept.

    LSH and the estimated Jaccard select candidates; the exact shingle Jaccard confirms them.
    """
    for seqs, sigs in ((query_seqs, query_sigs), (index_seqs, index_sigs)):
        if sigs.ndim != 2 or sigs.shape[1] != cfg.num_perm:
            raise ValueError(f"signatures must be [N, {cfg.num_perm}]")
        if len(seqs) != len(sigs):
            raise ValueError("each signature needs its token sequence")
    n_index = len(index_sigs)
    candidates = []
    for band in range(cfg.bands):
        cols = slice(band * cfg.rows, (band + 1) * cfg.rows)
        index_hash = _band_hash(index_sigs[:, cols])
        order = np.argsort(index_hash, kind="stable")
        sorted_hash = index_hash[order]
        query_hash = _band_hash(query_sigs[:, cols])
        lo = np.searchsorted(sorted_hash, query_hash, "left")
        count = np.searchsorted(sorted_hash, query_hash, "right") - lo
        query = np.repeat(np.arange(len(query_sigs), dtype=np.int64), count)
        candidates.append(query * n_index + order[ranges(lo, count)])
    if not candidates or not sum(len(c) for c in candidates):
        return np.zeros((0, 2), dtype=np.int64)
    pairs = np.unique(np.concatenate(candidates))
    query, index = np.divmod(pairs, n_index)
    equal = np.empty(len(pairs), dtype=np.int64)
    step = 1 << 16
    for s in range(0, len(pairs), step):
        q, i = query[s : s + step], index[s : s + step]
        equal[s : s + step] = (query_sigs[q] == index_sigs[i]).sum(axis=1)
    candidate = equal >= cfg.candidate_threshold * cfg.num_perm
    query, index = query[candidate], index[candidate]
    confirmed = np.array(
        [
            exact_jaccard(query_seqs[q], index_seqs[i], cfg.shingle) >= cfg.threshold
            for q, i in zip(query.tolist(), index.tolist())
        ],
        dtype=bool,
    ).reshape(-1)
    return np.stack([query[confirmed], index[confirmed]], axis=1)


# Split assignment


def assign_splits(
    keys: np.ndarray, token_counts: np.ndarray, near_dup_of: np.ndarray, cfg: DataConfig
) -> np.ndarray:
    """Split code of each document (see the module docstring); a pure function of its inputs.

    near_dup_of lists confirmed near-duplicate pairs (i, j) in either orientation; it must hold
    every pair with at least one holdout-band document.
    """
    keys = np.asarray(keys, dtype=np.uint64)
    counts = np.asarray(token_counts, dtype=np.int64)
    pairs = np.asarray(near_dup_of, dtype=np.int64).reshape(-1, 2)
    n = len(keys)
    if counts.shape != (n,) or (counts < 0).any():
        raise ValueError("token_counts must be non-negative with one entry per key")
    if pairs.size and (pairs.min() < 0 or pairs.max() >= n):
        raise ValueError("near_dup_of indices out of range")
    edges = np.concatenate([pairs, pairs[:, ::-1]])
    edges = edges[edges[:, 0] != edges[:, 1]]
    edges = edges[np.argsort(edges[:, 0], kind="stable")]
    edge_start = np.searchsorted(edges[:, 0], np.arange(n + 1))

    codes = np.zeros(n, dtype=np.int8)
    holdout = np.zeros(n, dtype=bool)
    band = np.flatnonzero(keys < np.uint64(reserve_bound(cfg.reserve_fraction)))
    band = band[np.argsort(keys[band], kind="stable")]
    # Calibration counts only the tokens of full blocks (what the normalizer is fit on).
    quota_counts = {
        split: counts // cfg.block_size * cfg.block_size
        if split == "calibration"
        else counts
        for split in HOLDOUT_FILL_ORDER
    }
    stage, filled = 0, 0
    for i in band.tolist():
        if stage == len(HOLDOUT_FILL_ORDER):
            break
        split = HOLDOUT_FILL_ORDER[stage]
        if holdout[edges[edge_start[i] : edge_start[i + 1], 1]].any():
            codes[i] = removed_code(split)
            continue
        codes[i] = split_code(split)
        holdout[i] = True
        filled += int(quota_counts[split][i])
        if filled >= cfg.split_tokens[split]:
            stage, filled = stage + 1, 0
    if stage < len(HOLDOUT_FILL_ORDER):
        split = HOLDOUT_FILL_ORDER[stage]
        raise ValueError(
            f"the holdout band cannot fill the {split} quota of {cfg.split_tokens[split]} "
            f"tokens (reached {filled}); raise reserve_fraction"
        )
    a, b = edges[:, 0], edges[:, 1]
    codes[a[(codes[a] == split_code("train")) & holdout[b]]] = removed_code("train")
    return codes


@dataclass(frozen=True)
class DedupReport:
    exact_groups: int  # content hashes with more than one copy
    exact_removed: int  # copies dropped (all but the smallest doc_key)
    near_pairs: int  # confirmed near-duplicate pairs with at least one band document
    near_removed: dict[
        str, int
    ]  # near duplicates removed, by the split they would have joined
    tokenizer_sample_removed: int  # tokenizer-sample documents later removed from train

    def to_json(self) -> dict:
        return asdict(self)


def near_removed_counts(codes: np.ndarray) -> dict[str, int]:
    return {s: int((codes == removed_code(s)).sum()) for s in SPLITS}
