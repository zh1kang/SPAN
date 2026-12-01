import hashlib
import itertools
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

_SHOWN_OVERLAPS = 10
_READ_CHUNK = 1 << 20


@dataclass(frozen=True)
class DocManifest:
    """Ordered document identities of one split: doc_ids[i] has content hash content_hashes[i]."""

    doc_ids: tuple[str, ...]
    content_hashes: tuple[str, ...]

    def __post_init__(self):
        doc_ids, content_hashes = tuple(self.doc_ids), tuple(self.content_hashes)
        if not all(isinstance(x, str) for x in doc_ids + content_hashes):
            raise ValueError("doc_ids and content_hashes must be str")
        if len(doc_ids) != len(content_hashes):
            raise ValueError(
                f"length mismatch: {len(doc_ids)} doc_ids, {len(content_hashes)} content_hashes"
            )
        for name, values in (("doc_id", doc_ids), ("content_hash", content_hashes)):
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate {name} in manifest")
        object.__setattr__(self, "doc_ids", doc_ids)
        object.__setattr__(self, "content_hashes", content_hashes)

    def __len__(self) -> int:
        return len(self.doc_ids)

    def digest(self) -> str:
        """sha256 over the ordered (doc_id, content_hash) pairs."""
        pairs = json.dumps(list(zip(self.doc_ids, self.content_hashes)))
        return hashlib.sha256(pairs.encode()).hexdigest()


def _describe(name: str, overlap: set[str]) -> str:
    shown = sorted(overlap)[:_SHOWN_OVERLAPS]
    more = len(overlap) - len(shown)
    return f"{len(overlap)} shared {name}: {shown}" + (
        f" and {more} more" if more else ""
    )


def check_disjoint(a: DocManifest, b: DocManifest) -> None:
    """Raise ValueError when a and b share any doc_id or any content_hash."""
    shared_ids = set(a.doc_ids) & set(b.doc_ids)
    shared_hashes = set(a.content_hashes) & set(b.content_hashes)
    if shared_ids or shared_hashes:
        parts = [
            _describe(name, overlap)
            for name, overlap in (
                ("doc_id", shared_ids),
                ("content_hash", shared_hashes),
            )
            if overlap
        ]
        raise ValueError("manifests overlap: " + "; ".join(parts))


@dataclass(frozen=True)
class SplitManifest:
    """One split's documents in canonical order with per-document token and UTF-8 byte counts."""

    split: str
    docs: DocManifest
    token_counts: tuple[int, ...]
    utf8_bytes: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.split, str) or not self.split:
            raise ValueError("split must be a non-empty str")
        if not isinstance(self.docs, DocManifest):
            raise TypeError("docs must be a DocManifest")
        for name in ("token_counts", "utf8_bytes"):
            values = tuple(getattr(self, name))
            if len(values) != len(self.docs):
                raise ValueError(
                    f"{name} length {len(values)} does not match {len(self.docs)} docs"
                )
            if not all(type(v) is int for v in values):
                raise ValueError(f"{name} must be int")
            if any(v < 0 for v in values):
                raise ValueError(f"{name} must be non-negative")
            object.__setattr__(self, name, values)

    def __len__(self) -> int:
        return len(self.docs)

    @property
    def total_tokens(self) -> int:
        return sum(self.token_counts)

    def digest(self) -> str:
        """sha256 over the split name, docs.digest(), and both count lists."""
        payload = json.dumps(
            [self.split, self.docs.digest(), self.token_counts, self.utf8_bytes]
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def save_json(self, path: str | os.PathLike) -> None:
        data = {
            "split": self.split,
            "digest": self.digest(),
            "doc_ids": self.docs.doc_ids,
            "content_hashes": self.docs.content_hashes,
            "token_counts": self.token_counts,
            "utf8_bytes": self.utf8_bytes,
        }
        Path(path).write_text(json.dumps(data, separators=(",", ":")) + "\n")

    @classmethod
    def load_json(cls, path: str | os.PathLike) -> "SplitManifest":
        """Load and validate; raise ValueError when the stored digest does not verify."""
        data = json.loads(Path(path).read_text())
        manifest = cls(
            data["split"],
            DocManifest(data["doc_ids"], data["content_hashes"]),
            data["token_counts"],
            data["utf8_bytes"],
        )
        if manifest.digest() != data["digest"]:
            raise ValueError(f"{path}: stored digest does not match the contents")
        return manifest


def check_all_disjoint(manifests: Mapping[str, DocManifest | SplitManifest]) -> None:
    """check_disjoint on every pair of splits; the error names both splits."""
    docs = {
        name: m.docs if isinstance(m, SplitManifest) else m
        for name, m in manifests.items()
    }
    for (a, ma), (b, mb) in itertools.combinations(docs.items(), 2):
        try:
            check_disjoint(ma, mb)
        except ValueError as error:
            raise ValueError(f"splits {a!r} and {b!r}: {error}") from None


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_READ_CHUNK):
            h.update(chunk)
    return h.hexdigest()
