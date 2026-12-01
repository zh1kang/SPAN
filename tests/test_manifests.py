import hashlib
import json

import pytest

from span.data.manifests import (
    DocManifest,
    SplitManifest,
    check_all_disjoint,
    check_disjoint,
    sha256_file,
)


def test_manifest_validation():
    with pytest.raises(ValueError, match="length"):
        DocManifest(("a", "b"), ("h1",))
    with pytest.raises(ValueError, match="duplicate doc_id"):
        DocManifest(("a", "a"), ("h1", "h2"))
    with pytest.raises(ValueError, match="duplicate content_hash"):
        DocManifest(("a", "b"), ("h1", "h1"))
    with pytest.raises(ValueError, match="str"):
        DocManifest(("a", 1), ("h1", "h2"))

    manifest = DocManifest(["a", "b"], ["h1", "h2"])
    assert manifest.doc_ids == ("a", "b") and manifest.content_hashes == ("h1", "h2")
    assert len(DocManifest((), ())) == 0 and len(manifest) == 2


def test_check_disjoint():
    base = DocManifest(("a", "b"), ("h1", "h2"))
    check_disjoint(base, DocManifest(("c", "d"), ("h3", "h4")))

    with pytest.raises(ValueError) as by_id:
        check_disjoint(base, DocManifest(("b", "c"), ("h8", "h9")))
    assert "'b'" in str(by_id.value) and "doc_id" in str(by_id.value)

    with pytest.raises(ValueError) as by_hash:
        check_disjoint(base, DocManifest(("x", "y"), ("h9", "h1")))
    assert "'h1'" in str(by_hash.value) and "content_hash" in str(by_hash.value)


def test_manifest_digest_order_sensitive_and_stable():
    a = DocManifest(("a", "b"), ("h1", "h2"))
    assert a.digest() == DocManifest(("a", "b"), ("h1", "h2")).digest()
    assert len(a.digest()) == 64
    assert a.digest() != DocManifest(("b", "a"), ("h2", "h1")).digest()
    assert a.digest() != DocManifest(("a", "b"), ("h1", "h3")).digest()
    assert a.digest() != DocManifest(("a", "c"), ("h1", "h2")).digest()
    # Field boundaries are unambiguous.
    assert (
        DocManifest(("ab",), ("c",)).digest() != DocManifest(("a",), ("bc",)).digest()
    )


def split_manifest(split="dev", ids=("a", "b"), hashes=("h1", "h2"), counts=(3, 4)):
    return SplitManifest(
        split, DocManifest(ids, hashes), tuple(counts), tuple(c * 2 for c in counts)
    )


def test_split_manifest_validation():
    docs = DocManifest(("a", "b"), ("h1", "h2"))
    with pytest.raises(ValueError, match="length"):
        SplitManifest("dev", docs, (1,), (1, 2))
    with pytest.raises(ValueError, match="length"):
        SplitManifest("dev", docs, (1, 2), (1, 2, 3))
    with pytest.raises(ValueError, match="non-negative"):
        SplitManifest("dev", docs, (1, -1), (1, 2))
    with pytest.raises(ValueError, match="int"):
        SplitManifest("dev", docs, (1, 2.0), (1, 2))
    with pytest.raises(ValueError, match="int"):
        SplitManifest("dev", docs, (1, True), (1, 2))
    with pytest.raises(ValueError, match="split"):
        SplitManifest("", docs, (1, 2), (1, 2))
    with pytest.raises(TypeError):
        SplitManifest("dev", (("a",), ("h",)), (1,), (1,))
    m = SplitManifest("dev", docs, [1, 2], [3, 4])
    assert m.token_counts == (1, 2) and m.total_tokens == 3 and len(m) == 2


def test_split_manifest_json_roundtrip_and_tamper(tmp_path):
    m = split_manifest()
    path = tmp_path / "dev.json"
    m.save_json(path)
    first = path.read_bytes()
    loaded = SplitManifest.load_json(path)
    assert loaded == m and loaded.digest() == m.digest()
    m.save_json(path)
    assert path.read_bytes() == first
    assert split_manifest().digest() == m.digest()
    assert split_manifest(counts=(3, 5)).digest() != m.digest()
    assert split_manifest(split="test").digest() != m.digest()

    data = json.loads(first)
    data["token_counts"][0] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        SplitManifest.load_json(path)
    data = json.loads(first)
    data["doc_ids"][1] = "z"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="digest"):
        SplitManifest.load_json(path)


def test_docmanifest_digest_unchanged():
    # Value computed at 94e33cb; scorer_hash depends on this digest.
    digest = DocManifest(("doc-a", "doc-b"), ("h-a", "h-b")).digest()
    assert digest == "51d7879575f10676570f5649347b8f0ab67cc9283d5fb469ca258852005f4e9c"


def test_check_all_disjoint_names_pair():
    def five(dev_ids=("d1",), dev_hashes=("hd1",)):
        return {
            "train": DocManifest(("t1", "t2"), ("ht1", "ht2")),
            "scorer": DocManifest(("s1",), ("hs1",)),
            "calibration": DocManifest(("c1",), ("hc1",)),
            "dev": DocManifest(dev_ids, dev_hashes),
            "test": split_manifest("test", ("x1",), ("hx1",), (1,)),
        }

    check_all_disjoint(five())
    with pytest.raises(ValueError) as by_id:
        check_all_disjoint(five(dev_ids=("s1",)))
    assert "dev" in str(by_id.value) and "scorer" in str(by_id.value)
    assert "doc_id" in str(by_id.value)
    with pytest.raises(ValueError) as by_hash:
        check_all_disjoint(five(dev_hashes=("hs1",)))
    assert "dev" in str(by_hash.value) and "scorer" in str(by_hash.value)
    assert "content_hash" in str(by_hash.value)


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "blob"
    data = bytes(range(256)) * 50_000
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()
    (tmp_path / "empty").write_bytes(b"")
    assert sha256_file(tmp_path / "empty") == hashlib.sha256(b"").hexdigest()
