import pytest

from span.data.manifests import DocManifest, check_disjoint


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
