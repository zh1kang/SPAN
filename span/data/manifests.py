import hashlib
import json
from dataclasses import dataclass

_SHOWN_OVERLAPS = 10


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
