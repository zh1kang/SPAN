import hashlib
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
from data_fixtures import (
    PARQUET_SUBDIR,
    fake_download,
    fake_snapshot,
    file_names,
    find_id,
    make_docs,
    mutate_words,
    random_text,
    tiny_config,
    tiny_corpus,
    write_parquet,
)

from span.data import corpus
from span.data.blocks import SplitTokens
from span.data.corpus import (
    FINEWEB_PATTERN,
    FINEWEB_REPO,
    FINEWEB_REVISION,
    ROOT_ENV_VARS,
    SPLITS,
    DataConfig,
    MinHashConfig,
    assign_splits,
    configure_root_env,
    content_hash,
    doc_key,
    exact_duplicates,
    iter_documents,
    minhash_signatures,
    near_duplicate_pairs,
    removed_code,
    reserve_bound,
    split_code,
)
from span.data.manifests import SplitManifest, check_all_disjoint
from span.data.pipeline import prepare


def under(path, root) -> bool:
    return Path(path).resolve().is_relative_to(Path(root).resolve())


# Environment and download


def test_configure_root_env_sets_unset_vars_under_root(tmp_path, monkeypatch):
    for var in ROOT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)
    root = tmp_path / "root"
    resolved = configure_root_env(root)
    assert set(resolved) == set(ROOT_ENV_VARS)
    for var, value in resolved.items():
        assert under(value, root) and Path(value).is_dir()
        assert corpus.os.environ[var] == value
    assert under(tempfile.gettempdir(), root)


def test_configure_root_env_covers_required_vars():
    assert set(ROOT_ENV_VARS) >= {
        "HF_HOME",
        "HF_DATASETS_CACHE",
        "HF_HUB_CACHE",
        "HF_XET_CACHE",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
    }


def test_configure_root_env_overrides_vars_outside_root(tmp_path, monkeypatch, caplog):
    for var in ROOT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(tempfile, "tempdir", None)
    root = tmp_path / "root"
    inside = root / "own_hf_home"
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    root.mkdir()
    (root / "link").symlink_to(outside)
    monkeypatch.setenv("HF_HOME", str(inside))
    monkeypatch.setenv("HF_XET_CACHE", str(outside / "xet"))
    monkeypatch.setenv("TMPDIR", str(root / "link" / "tmp"))  # resolves outside root
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / ".." / "escape"))
    with caplog.at_level("WARNING", logger="span.data.corpus"):
        resolved = configure_root_env(root)
    assert resolved["HF_HOME"] == str(inside)
    for var, value in resolved.items():
        assert under(value, root) and Path(value).is_dir(), var
        assert corpus.os.environ[var] == value
    assert not under(resolved["TMPDIR"], outside)
    assert under(tempfile.gettempdir(), root)
    logged = caplog.text
    for var in ("HF_XET_CACHE", "TMPDIR", "XDG_CACHE_HOME"):
        assert var in logged
    assert "HF_HOME" not in logged and str(outside / "xet") in logged


def test_download_pins_revision_and_patterns(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    docs = make_docs(6)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", fake_snapshot(docs, 2, calls=calls)
    )
    root = tmp_path / "root"
    local = corpus.download_fineweb_edu(root)
    (kwargs,) = calls
    assert kwargs["repo_id"] == FINEWEB_REPO == "HuggingFaceFW/fineweb-edu"
    assert kwargs["repo_type"] == "dataset"
    assert kwargs["revision"] == FINEWEB_REVISION
    assert FINEWEB_REVISION == "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
    assert kwargs["allow_patterns"] == [FINEWEB_PATTERN] == ["sample/10BT/*"]
    assert under(kwargs["local_dir"], root) and under(kwargs["cache_dir"], root)
    assert Path(local) == Path(kwargs["local_dir"])
    record = json.loads((root / "raw" / "dataset_files.json").read_text())
    assert record["revision"] == FINEWEB_REVISION
    names = [f["name"] for f in record["files"]]
    assert names == sorted(names) == [f"{PARQUET_SUBDIR}/{n}" for n in file_names(2)]
    for f in record["files"]:
        data = (Path(local) / f["name"]).read_bytes()
        assert f["sha256"] == hashlib.sha256(data).hexdigest()
        assert f["size"] == len(data)


def test_iter_documents_order_and_validation(tmp_path):
    a, b = make_docs(3, prefix="a"), make_docs(2, prefix="b")
    write_parquet(tmp_path / "x_1.parquet", b)
    write_parquet(tmp_path / "x_0.parquet", a)
    got = list(iter_documents(tmp_path, ["x_1.parquet", "x_0.parquet"]))
    assert [(d.doc_id, d.text) for d in got] == a + b

    write_parquet(tmp_path / "dup.parquet", [a[0]])
    with pytest.raises(ValueError, match="repeated doc_id"):
        list(iter_documents(tmp_path, ["x_0.parquet", "dup.parquet"]))

    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.table({"id": ["n1", "n2"], "text": ["ok", None]}), tmp_path / "null.parquet"
    )
    with pytest.raises(TypeError, match="text"):
        list(iter_documents(tmp_path, ["null.parquet"]))
    pq.write_table(
        pa.table({"id": [1, 2], "text": ["a", "b"]}), tmp_path / "int.parquet"
    )
    with pytest.raises(TypeError, match="id"):
        list(iter_documents(tmp_path, ["int.parquet"]))


def test_keys_and_hashes():
    assert content_hash("é") == hashlib.sha256("é".encode()).hexdigest()
    digest = hashlib.sha256(b"doc").digest()
    assert doc_key("doc") == int.from_bytes(digest[:8], "big")
    assert 0 <= doc_key("x") < 2**64


def test_config_json_roundtrip_and_hash():
    cfg = tiny_config()
    assert DataConfig.from_json(cfg.to_json()) == cfg
    assert DataConfig.from_json(json.loads(json.dumps(cfg.to_json()))) == cfg
    assert cfg.config_hash() == tiny_config().config_hash()
    assert cfg.config_hash() != tiny_config(data_seed=1).config_hash()
    default = DataConfig()
    assert default.revision == FINEWEB_REVISION and default.num_files == 14
    assert default.vocab_size == 16384 and default.block_size == 1024
    assert dict(default.split_tokens) == {
        "scorer": 100_000_000,
        "calibration": 10_000_000,
        "dev": 10_000_000,
        "test": 10_000_000,
    }
    assert default.required_train_tokens == 1_900_000_000
    assert DataConfig.from_json({"data_seed": 3}).data_seed == 3
    with pytest.raises(ValueError, match="unknown"):
        DataConfig.from_json({"bogus": 1})
    with pytest.raises(ValueError):
        DataConfig(split_tokens={"scorer": 1})
    with pytest.raises(ValueError):
        MinHashConfig(num_perm=128, bands=16, rows=4)


# Split assignment (pure)


def band_keys(n_band, n_train, fraction=0.5):
    bound = reserve_bound(fraction)
    band = np.linspace(1, bound - 1, n_band).astype(np.uint64)
    train = np.linspace(bound, 2**64 - 1, n_train, dtype=np.float64)
    train = np.minimum(train, 2**64 - 2**11).astype(np.uint64)
    return np.concatenate([band, train]), fraction


def test_split_quotas():
    keys, fraction = band_keys(40, 20)
    rng = np.random.default_rng(0)
    counts = rng.integers(1, 30, size=len(keys)).astype(np.int64)
    quotas = {"scorer": 120, "calibration": 60, "dev": 40, "test": 40}
    cfg = tiny_config(reserve_fraction=fraction, split_tokens=quotas)
    perm = rng.permutation(len(keys))
    codes = assign_splits(keys[perm], counts[perm], np.zeros((0, 2), np.int64), cfg)
    codes = codes[np.argsort(perm)]
    assert codes.dtype == np.int8
    band = keys < reserve_bound(fraction)
    assert (codes[~band] == split_code("train")).all()
    T = cfg.block_size
    for split, quota in quotas.items():
        members = np.flatnonzero(codes == split_code(split))
        assert members.size and band[members].all()
        quota_counts = counts // T * T if split == "calibration" else counts
        total = quota_counts[members].sum()
        last = members[np.argmax(keys[members])]
        assert total >= quota and total - quota_counts[last] < quota
    order = np.argsort(keys[band])
    walk = codes[band][order]
    # Filled in the order test, dev, calibration, scorer; leftover band docs join train.
    seen = [c for c, _ in itertools.groupby(walk.tolist())]
    assert seen == [
        split_code(s) for s in ("test", "dev", "calibration", "scorer", "train")
    ]

    big = dict(quotas, scorer=10**6)
    with pytest.raises(ValueError, match="band"):
        assign_splits(
            keys, counts, np.zeros((0, 2), np.int64), tiny_config(split_tokens=big)
        )


def test_cross_split_near_duplicate_removed_pure():
    keys = (np.arange(10, dtype=np.uint64) * np.uint64(2**60)) + np.uint64(1)
    cfg = tiny_config(
        reserve_fraction=0.36,  # band = docs 0..5 (keys < 0.36 * 2**64 = 5.76 * 2**60)
        split_tokens={"scorer": 10, "calibration": 10, "dev": 10, "test": 10},
        block_size=10,  # each 10-token doc is one full block
    )
    counts = np.full(10, 10, dtype=np.int64)
    pairs = np.array([[8, 0], [2, 0], [7, 9], [5, 1]], dtype=np.int64)
    codes = assign_splits(keys, counts, pairs, cfg)
    expected = [
        split_code("test"),
        split_code("dev"),
        removed_code("calibration"),
        split_code("calibration"),
        split_code("scorer"),
        removed_code("train"),
        split_code("train"),
        split_code("train"),
        removed_code("train"),
        split_code("train"),
    ]
    assert codes.tolist() == expected
    assert removed_code("train") < 0 and split_code("train") == 0
    assert [split_code(s) for s in SPLITS] == [0, 1, 2, 3, 4]


def test_calibration_quota_counts_full_block_tokens():
    # Calibration counts tokens in full T-token blocks (what the normalizer sees); the other
    # quotas count every token. Docs 0..6 are in the band.
    keys = np.arange(9, dtype=np.uint64) * np.uint64(2**60) + np.uint64(1)
    cfg = tiny_config(
        reserve_fraction=6.5 / 16,
        split_tokens={"scorer": 10, "calibration": 32, "dev": 10, "test": 10},
    )
    T = cfg.block_size
    assert T == 16
    # Calibration docs hold 0, 16, then 32 block tokens (raw 15, 20, 33).
    counts = np.array([10, 10, 15, 20, 33, 10, 10, 50, 50], dtype=np.int64)
    codes = assign_splits(keys, counts, np.zeros((0, 2), np.int64), cfg)
    assert codes.tolist() == [
        split_code("test"),
        split_code("dev"),
        split_code("calibration"),
        split_code("calibration"),
        split_code("calibration"),
        split_code("scorer"),
        split_code("train"),
        split_code("train"),
        split_code("train"),
    ]
    short = tiny_config(
        reserve_fraction=6.5 / 16,
        split_tokens={"scorer": 10, "calibration": 49, "dev": 10, "test": 10},
    )
    with pytest.raises(ValueError, match="calibration"):
        assign_splits(keys, counts, np.zeros((0, 2), np.int64), short)


def test_exact_duplicates_keep_min_key():
    keys = np.array([50, 10, 30, 20, 40], dtype=np.uint64)
    hashes = ["h", "h", "g", "h", "f"]
    keep, groups = exact_duplicates(keys, hashes)
    assert keep.tolist() == [False, True, True, False, True] and groups == 1
    keep2, _ = exact_duplicates(keys[::-1], hashes[::-1])
    assert keep2[::-1].tolist() == keep.tolist()


# MinHash


def word_tokens(text):
    index = {}
    return np.array([index.setdefault(w, len(index) + 2) for w in text.split(" ")])


def test_minhash_near_duplicate_detected():
    cfg = MinHashConfig()
    rng = np.random.default_rng(11)
    vocab = [f"w{i}" for i in range(5000)]
    words = list(rng.choice(vocab, size=200))
    a = " ".join(words)
    b = mutate_words(a, 3, seed=2)
    others = [
        " ".join(rng.choice(vocab, size=int(rng.integers(5, 300)))) for _ in range(20)
    ]
    lookup = {w: i + 2 for i, w in enumerate(vocab + ["zz"])}

    def tokens(text):
        return np.array([lookup.get(w, 1) for w in text.split(" ")], dtype=np.uint16)

    seqs = [tokens(a)] + [tokens(t) for t in others] + [tokens(b)]
    sigs = minhash_signatures(seqs, cfg)
    assert sigs.shape == (22, 128) and sigs.dtype == np.uint32
    assert (minhash_signatures(seqs, cfg) == sigs).all()
    assert not (minhash_signatures(seqs, MinHashConfig(seed=1)) == sigs).all()
    pairs = near_duplicate_pairs(seqs[1:], sigs[1:], seqs[:1], sigs[:1], cfg)
    assert pairs.tolist() == [[20, 0]]
    pairs = near_duplicate_pairs(seqs[1:21], sigs[1:21], seqs[1:21], sigs[1:21], cfg)
    assert pairs.tolist() == [[i, i] for i in range(20)]  # only self-matches
    short = [
        np.array([5, 6], np.uint16),
        np.array([5, 6], np.uint16),
        np.array([], np.uint16),
    ]
    s = minhash_signatures(short, cfg)
    assert (s[0] == s[1]).all() and not (s[0] == s[2]).all()


def mutated_pair(rng, length, n_changes, fresh):
    """A random uint16 sequence and a copy with n_changes tokens replaced 10 apart or more."""
    a = rng.integers(2, 60000, size=length).astype(np.uint16)
    b = a.copy()
    slots = rng.choice(np.arange(5, length - 5, 10), size=n_changes, replace=False)
    b[slots] = fresh + np.arange(n_changes)
    return a, b


def exact_jaccard(a, b):
    x, y = shingles(a), shingles(b)
    return len(x & y) / len(x | y)


def test_minhash_catches_pairs_near_threshold():
    cfg = MinHashConfig()
    rng = np.random.default_rng(3)
    near, far = [], []
    for i in range(180):
        near.append(mutated_pair(rng, 400, 6 + i % 3, 60001))
    for i in range(40):
        far.append(mutated_pair(rng, 400, 10 + i % 3, 60001))
    for a, b in near:
        assert 0.81 <= exact_jaccard(a, b) <= 0.86
    for a, b in far:
        assert exact_jaccard(a, b) < 0.8
    index = [a for a, _ in near + far]
    query = [b for _, b in near + far]
    pairs = near_duplicate_pairs(
        query,
        minhash_signatures(query, cfg),
        index,
        minhash_signatures(index, cfg),
        cfg,
    )
    assert pairs.tolist() == [[i, i] for i in range(len(near))]


def test_minhash_confirms_with_exact_jaccard():
    cfg = MinHashConfig()
    seqs = [np.arange(2, 402, dtype=np.uint16)]
    sigs = minhash_signatures(seqs, cfg)
    # Equal signatures but disjoint shingle sets (forced): the exact check rejects the pair.
    other = [np.arange(1000, 1400, dtype=np.uint16)]
    assert near_duplicate_pairs(other, sigs, seqs, sigs, cfg).tolist() == []
    assert near_duplicate_pairs(seqs, sigs, seqs, sigs, cfg).tolist() == [[0, 0]]
    with pytest.raises(ValueError):
        MinHashConfig(candidate_threshold=0.9)


# Prepare on tiny data


def planted_corpus():
    docs = tiny_corpus()
    cfg = tiny_config()
    bound = reserve_bound(cfg.reserve_fraction)
    ids = [d for d, _ in docs]
    first = min(ids, key=doc_key)
    long_text = random_text(np.random.default_rng(99), 300)
    docs = [(d, long_text if d == first else t) for d, t in docs]
    next_key = sorted(doc_key(d) for d in ids)[1]
    in_train = find_id("near-train", lambda k: k >= bound)
    in_band = find_id("near-band", lambda k: doc_key(first) < k < next_key)
    docs.append((in_train, mutate_words(long_text, 3, seed=1)))
    docs.append((in_band, mutate_words(long_text, 3, seed=2)))
    return docs, {"first": first, "in_train": in_train, "in_band": in_band}


def run_prepare(root, docs, cfg, n_files=3, stem="000"):
    with pytest.MonkeyPatch.context() as mp:
        fake_download(root, docs, n_files, mp, stem)
    return prepare(root, cfg)


def load_manifests(root):
    return {
        s: SplitManifest.load_json(root / "data" / "splits" / f"{s}.json")
        for s in SPLITS
    }


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    docs, planted = planted_corpus()
    root = tmp_path_factory.mktemp("prepared")
    manifest = run_prepare(root, docs, tiny_config())
    return root, docs, planted, manifest


def membership(root):
    return {d: s for s, m in load_manifests(root).items() for d in m.docs.doc_ids}


def test_failed_dataset_check_does_not_lock_root(tmp_path):
    root = tmp_path / "root"
    docs = tiny_corpus()
    with pytest.MonkeyPatch.context() as mp:
        local = fake_download(root, docs, 3, mp)
    with open(local / PARQUET_SUBDIR / file_names(3)[1], "ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="sha256"):
        prepare(root, tiny_config())
    assert not (root / "data" / "config.json").exists()
    with pytest.MonkeyPatch.context() as mp:
        fake_download(root, docs, 3, mp)
    other = tiny_config(data_seed=1)
    manifest = prepare(root, other)
    assert manifest["config_hash"] == other.config_hash()


def test_split_deterministic(prepared, tmp_path):
    root, docs, _, manifest = prepared
    again = run_prepare(tmp_path / "again", docs, tiny_config())
    assert again["splits"] == manifest["splits"]
    a = np.load(root / "data" / "splits" / "codes.npy")
    b = np.load(tmp_path / "again" / "data" / "splits" / "codes.npy")
    assert a.tolist() == b.tolist()
    for s, m in load_manifests(root).items():
        assert m.digest() == load_manifests(tmp_path / "again")[s].digest()


def test_split_invariant_to_file_and_row_order(prepared, tmp_path):
    root, docs, _, manifest = prepared
    shuffled = [docs[i] for i in np.random.default_rng(5).permutation(len(docs))]
    other = run_prepare(tmp_path / "o", shuffled, tiny_config(n_files=2), 2, "zz")
    assert membership(tmp_path / "o") == membership(root)
    assert other["tokenizer_hash"] == manifest["tokenizer_hash"]


def test_tokenizer_sample_outside_band(prepared):
    root, _, _, manifest = prepared
    sample = json.loads((root / "data" / "tokenizer" / "sample.json").read_text())
    assert sample["doc_ids"]
    bound = reserve_bound(tiny_config().reserve_fraction)
    assert all(doc_key(d) >= bound for d in sample["doc_ids"])
    members = membership(root)
    outside = [d for d in sample["doc_ids"] if members.get(d) != "train"]
    assert all(d not in members for d in outside)
    assert len(outside) == manifest["dedup"]["tokenizer_sample_removed"]
    for split in ("scorer", "calibration", "dev", "test"):
        assert not set(sample["doc_ids"]) & set(
            load_manifests(root)[split].docs.doc_ids
        )


def test_exact_duplicate_removed_keep_min_key(prepared):
    root, docs, _, manifest = prepared
    copies = [d for d, _ in docs if d.startswith("<urn:uuid:copy-")]
    members = membership(root)
    keeper = min(copies, key=doc_key)
    assert keeper in members
    assert all(c not in members for c in copies if c != keeper)
    assert manifest["dedup"]["exact_removed"] == 2
    assert manifest["dedup"]["exact_groups"] == 1


def test_cross_split_near_duplicate_removed(prepared):
    root, _, planted, manifest = prepared
    members = membership(root)
    assert members[planted["first"]] == "test"
    assert planted["in_train"] not in members and planted["in_band"] not in members
    removed = manifest["dedup"]["near_removed"]
    assert removed["train"] >= 1
    assert sum(removed[s] for s in ("scorer", "calibration", "dev", "test")) >= 1
    codes = np.load(root / "data" / "splits" / "codes.npy")
    assert removed["train"] == int((codes == removed_code("train")).sum())


def shingles(seq, k=5):
    seq = seq.tolist()
    if len(seq) < k:
        return {tuple(seq)}
    return {tuple(seq[i : i + k]) for i in range(len(seq) - k + 1)}


def test_section13_leakage_disjoint_all_splits(prepared):
    root, _, _, _ = prepared
    manifests = load_manifests(root)
    check_all_disjoint(manifests)
    sets = {}
    for split in SPLITS:
        tokens = SplitTokens.open(root / "data" / "blocks" / split)
        assert tokens.num_docs == len(manifests[split])
        sets[split] = [shingles(tokens.doc(i)) for i in range(tokens.num_docs)]
    threshold = tiny_config().minhash.threshold
    for a, b in itertools.combinations(SPLITS, 2):
        for x in sets[a]:
            for y in sets[b]:
                assert len(x & y) / len(x | y) < threshold, (a, b)
