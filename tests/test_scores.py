import dataclasses
import hashlib
import itertools
import math
import time
import tracemalloc
from collections import Counter, defaultdict

import numpy as np
import pytest

import span.grouping.scores as scores_module
from span.data.manifests import DocManifest
from span.grouping.scores import (
    SCORER_FORMAT_VERSION,
    ScoreArrays,
    blocks_digest,
    dense_distribution,
    fit_normalizer,
    fit_scorer,
    load_score_cache,
    load_scorer,
    normalize,
    save_score_cache,
    save_scorer,
    score_blocks,
)

V, BOS = 7, 0
TOKENIZER = "tokenizer-sha"
SIGNALS = ("entropy", "lagged_surprise", "novelty")


def make_manifest(prefix, n):
    ids = tuple(f"{prefix}-{i}" for i in range(n))
    return DocManifest(ids, tuple(hashlib.sha256(i.encode()).hexdigest() for i in ids))


def fit_sequences(seed=0, lengths=(50, 80, 120, 30, 90)):
    # Token V-1 never occurs in the fit data, so its unigram and bigram tables are empty.
    rng = np.random.default_rng(seed)
    return [rng.integers(0, V - 1, size=n) for n in lengths]


def fit(sequences, prefix="scorer", *, vocab_size=V, exclude=(), **kwargs):
    kwargs.setdefault("bos_id", BOS)
    kwargs.setdefault("tokenizer_hash", TOKENIZER)
    return fit_scorer(
        sequences,
        make_manifest(prefix, len(sequences)),
        vocab_size=vocab_size,
        exclude=list(exclude),
        **kwargs,
    )


def random_blocks(seed, n, t, high=V):
    return np.random.default_rng(seed).integers(0, high, size=(n, t))


def as_tuple(scores):
    return tuple(getattr(scores, name) for name in SIGNALS)


def assert_scores_equal(a, b):
    for x, y in zip(as_tuple(a), as_tuple(b)):
        assert x.dtype == y.dtype and np.array_equal(x, y)


class BruteKN:
    """Interpolated Kneser-Ney from raw Python counts, written independently of the module."""

    def __init__(self, sequences, vocab_size, bos, discounts=None):
        self.V = vocab_size
        tri = Counter()
        for x in sequences:
            p = [bos, bos] + [int(v) for v in x]
            for i in range(len(x)):
                tri[(p[i], p[i + 1], p[i + 2])] += 1
        cc2 = Counter((w, v) for (_, w, v) in tri)
        cc1 = Counter(v for (_, v) in cc2)
        self.tri_succ = defaultdict(dict)
        for (u, w, v), c in tri.items():
            self.tri_succ[(u, w)][v] = c
        self.bi_succ = defaultdict(dict)
        for (w, v), c in cc2.items():
            self.bi_succ[w][v] = c
        self.cc1 = cc1
        if discounts is None:
            discounts = tuple(self.auto(table.values()) for table in (cc1, cc2, tri))
        self.D = discounts

    @staticmethod
    def auto(counts):
        counts = list(counts)
        n1, n2 = counts.count(1), counts.count(2)
        if n1 + n2 == 0:
            return 0.5
        return min(0.9, max(0.1, n1 / (n1 + 2 * n2)))

    @staticmethod
    def interpolate(successors, discount, lower):
        total = sum(successors.values())
        backoff = discount * len(successors) / total
        return [
            max(successors.get(v, 0) - discount, 0) / total + backoff * lower[v]
            for v in range(len(lower))
        ]

    def p1(self):
        return self.interpolate(self.cc1, self.D[0], [1.0 / self.V] * self.V)

    def p2(self, w):
        if w not in self.bi_succ:
            return self.p1()
        return self.interpolate(self.bi_succ[w], self.D[1], self.p1())

    def p3(self, u, w):
        if (u, w) not in self.tri_succ:
            return self.p2(w)
        return self.interpolate(self.tri_succ[(u, w)], self.D[2], self.p2(w))

    def entropy(self, u, w):
        return -sum(p * math.log(p) for p in self.p3(u, w))


def context_at(row, t, bos=BOS):
    padded = [bos, bos] + [int(v) for v in row]
    return padded[t], padded[t + 1]


def naive_novelty(row, history):
    out = np.full(len(row), float(history))
    for t in range(2, len(row)):
        for j in range(t - 2, 0, -1):
            if (row[j - 1], row[j]) == (row[t - 2], row[t - 1]):
                out[t] = min(history, (t - 1) - j)
                break
    return out


# Correctness against brute force


def test_probabilities_sum_to_one():
    sequences = fit_sequences()
    scorer = fit(sequences)
    brute = BruteKN(sequences, V, BOS)
    seen = set(brute.tri_succ)
    contexts = [(u, w) for u in range(V) for w in range(V)]
    assert (BOS, BOS) in seen and any(c not in seen for c in contexts)
    assert any(w not in brute.bi_succ for _, w in contexts)
    for context in contexts:
        p = dense_distribution(scorer, context)
        assert p.shape == (V,) and p.dtype == np.float64
        assert abs(p.sum() - 1.0) < 1e-12
        assert (p > 0).all()


@pytest.mark.parametrize("discounts", [None, (0.3, 0.6, 0.75)])
def test_dense_matches_independent_kn(discounts):
    sequences = fit_sequences()
    scorer = fit(sequences, discounts=discounts)
    brute = BruteKN(sequences, V, BOS, discounts)
    assert scorer.discounts == pytest.approx(brute.D, abs=0)
    for u in range(V):
        for w in range(V):
            np.testing.assert_allclose(
                dense_distribution(scorer, (u, w)), brute.p3(u, w), rtol=0, atol=1e-12
            )


@pytest.mark.parametrize("discounts", [None, (0.3, 0.6, 0.75), (0.9, 0.1, 0.5)])
def test_entropy_matches_dense_bruteforce(discounts):
    sequences = fit_sequences()
    scorer = fit(sequences, discounts=discounts)
    brute = BruteKN(sequences, V, BOS, discounts)
    blocks = random_blocks(1, 6, 24)
    entropy = score_blocks(scorer, blocks).entropy
    assert entropy.shape == blocks.shape and entropy.dtype == np.float64
    for n, row in enumerate(blocks):
        expected = [brute.entropy(*context_at(row, t)) for t in range(len(row))]
        np.testing.assert_allclose(entropy[n], expected, rtol=0, atol=1e-9)


def test_lagged_surprise_matches_dense():
    sequences = fit_sequences()
    scorer = fit(sequences)
    brute = BruteKN(sequences, V, BOS)
    blocks = random_blocks(2, 5, 20)
    lagged = score_blocks(scorer, blocks).lagged_surprise
    for n, row in enumerate(blocks):
        assert abs(lagged[n, 0] - brute.entropy(BOS, BOS)) < 1e-9
        for t in range(1, len(row)):
            expected = -math.log(brute.p3(*context_at(row, t - 1))[row[t - 1]])
            assert abs(lagged[n, t] - expected) < 1e-9


@pytest.mark.parametrize("history", [1, 3, 256])
def test_novelty_matches_bruteforce(history):
    scorer = fit(fit_sequences(), history=history)
    blocks = random_blocks(3, 8, 64, high=3)  # small alphabet: many repeated bigrams
    novelty = score_blocks(scorer, blocks).novelty
    for n, row in enumerate(blocks):
        np.testing.assert_array_equal(novelty[n], naive_novelty(row.tolist(), history))
    assert novelty.min() >= 1 and novelty.max() <= history
    if history > 1:
        assert (novelty < history).any()


def test_start_context_rows_independent(monkeypatch):
    scorer = fit(fit_sequences())
    blocks = random_blocks(4, 9, 17)
    batch = score_blocks(scorer, blocks)
    monkeypatch.setattr(scores_module, "_CHUNK_POSITIONS", 40)  # several rows per chunk
    chunked = score_blocks(scorer, blocks)
    assert_scores_equal(batch, chunked)
    for n in range(len(blocks)):
        alone = score_blocks(scorer, blocks[n : n + 1])
        for x, y in zip(as_tuple(alone), as_tuple(batch)):
            assert np.array_equal(x[0], y[n])


# Causality


def test_prefix_invariance():
    sequences = fit_sequences()
    scorer = fit(sequences)
    calibration = random_blocks(5, 6, 32)
    scorer = fit_normalizer(
        scorer, score_blocks(scorer, calibration), make_manifest("calibration", 6)
    )
    rng = np.random.default_rng(6)
    blocks = rng.integers(0, V, size=(4, 32))
    base = score_blocks(scorer, blocks)
    base_norm = normalize(scorer, base)
    for t in range(blocks.shape[1]):
        changed = blocks.copy()
        changed[:, t:] = rng.integers(0, V, size=changed[:, t:].shape)
        changed[:, t] = (blocks[:, t] + 1) % V  # x_t always differs
        other = score_blocks(scorer, changed)
        for x, y in zip(
            as_tuple(base) + as_tuple(base_norm),
            as_tuple(other) + as_tuple(normalize(scorer, other)),
        ):
            assert np.array_equal(x[:, : t + 1], y[:, : t + 1])


# Leakage


def test_fit_refuses_overlap_with_training_manifest():
    sequences = fit_sequences()
    scorer_manifest = make_manifest("scorer", len(sequences))
    kwargs = {"vocab_size": V, "bos_id": BOS, "tokenizer_hash": TOKENIZER}
    shared_id = DocManifest(
        (scorer_manifest.doc_ids[2], "train-x"), ("train-h1", "train-h2")
    )
    with pytest.raises(ValueError, match="scorer-2"):
        fit_scorer(
            sequences,
            scorer_manifest,
            exclude=[make_manifest("dev", 3), shared_id],
            **kwargs,
        )
    shared_hash = DocManifest(
        ("train-a", "train-b"), ("train-h1", scorer_manifest.content_hashes[0])
    )
    with pytest.raises(ValueError, match=scorer_manifest.content_hashes[0]):
        fit_scorer(sequences, scorer_manifest, exclude=[shared_hash], **kwargs)
    with pytest.raises(ValueError):
        fit_scorer(sequences, scorer_manifest, exclude=[scorer_manifest], **kwargs)


def test_fit_refuses_overlap_from_generator_exclude():
    sequences = fit_sequences()
    scorer_manifest = make_manifest("scorer", len(sequences))
    with pytest.raises(ValueError):
        fit_scorer(
            sequences,
            scorer_manifest,
            vocab_size=V,
            bos_id=BOS,
            tokenizer_hash=TOKENIZER,
            exclude=(m for m in [make_manifest("dev", 3), scorer_manifest]),
        )


def test_exclude_is_required():
    sequences = fit_sequences()
    with pytest.raises(TypeError):
        fit_scorer(
            sequences,
            make_manifest("scorer", len(sequences)),
            vocab_size=V,
            bos_id=BOS,
            tokenizer_hash=TOKENIZER,
        )


def test_artifact_independent_of_training_stream(tmp_path):
    sequences = fit_sequences()
    a = fit(sequences, exclude=[make_manifest("train-a", 50), make_manifest("dev", 4)])
    b = fit(sequences, exclude=[make_manifest("train-b", 70)])
    assert a.scorer_hash == b.scorer_hash
    save_scorer(tmp_path / "a.npz", a)
    save_scorer(tmp_path / "b.npz", b)
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()


LEAK_V = 400


def markov_shard(seed, docs, length, branching=40, chain_seed=99):
    """Documents from one fixed random first-order chain (same source for every shard)."""
    chain = np.random.default_rng(chain_seed)
    successors = np.stack(
        [chain.choice(LEAK_V, size=branching, replace=False) for _ in range(LEAK_V)]
    )
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(docs):
        x = np.empty(length, dtype=np.int64)
        x[0] = rng.integers(LEAK_V)
        picks = rng.integers(branching, size=length)
        for i in range(1, length):
            x[i] = successors[x[i - 1], picks[i]]
        out.append(x)
    return out


def singleton_positions(shard_b, reference):
    """Positions of shard_b whose trigram context occurs exactly once in reference + shard_b."""
    contexts = Counter()
    for x in list(reference) + list(shard_b):
        p = [BOS, BOS] + x.tolist()
        contexts.update(itertools.pairwise(p[:-1]))
    out = []
    for n, x in enumerate(shard_b):
        p = [BOS, BOS] + x.tolist()
        out += [(n, t) for t in range(len(x)) if contexts[(p[t], p[t + 1])] == 1]
    return out


def leak_fit(shards, prefix, discounts=None):
    sequences = [x for shard in shards for x in shard]
    return fit(sequences, prefix, vocab_size=LEAK_V, discounts=discounts)


@pytest.mark.parametrize("discounts, margin", [((0.5, 0.5, 0.5), 0.5), (None, 0.25)])
def test_leak_positive_control(discounts, margin):
    shard_a = markov_shard(10, docs=40, length=128)
    shard_b = markov_shard(11, docs=8, length=128)
    positions = singleton_positions(shard_b, shard_a)
    assert len(positions) > 200
    rows, cols = np.array(positions).T
    blocks_b = np.stack(shard_b)
    clean = score_blocks(leak_fit([shard_a], "a", discounts), blocks_b)
    leaked = score_blocks(leak_fit([shard_a, shard_b], "ab", discounts), blocks_b)
    drop = clean.entropy[rows, cols].mean() - leaked.entropy[rows, cols].mean()
    assert drop > margin


def test_no_singleton_leak_disjoint():
    shard_a = markov_shard(10, docs=40, length=128)
    shard_a2 = markov_shard(12, docs=40, length=128)
    shard_b = markov_shard(11, docs=8, length=128)
    positions = singleton_positions(shard_b, shard_a)
    rows, cols = np.array(positions).T
    blocks_b = np.stack(shard_b)
    scorer_a = leak_fit([shard_a], "a")
    scores_a = score_blocks(scorer_a, blocks_b)

    # Scores at a once-seen context do not encode the token that follows it: one copy of the row
    # per position, with only that position's token changed.
    changed = blocks_b[rows].copy()
    copies = np.arange(len(rows))
    changed[copies, cols] = (blocks_b[rows, cols] + 1) % LEAK_V
    scores_changed = score_blocks(scorer_a, changed)
    for x, y in zip(as_tuple(scores_a), as_tuple(scores_changed)):
        assert np.array_equal(x[rows, cols], y[copies, cols])

    # No special low entropy relative to an independent disjoint fit.
    scores_a2 = score_blocks(leak_fit([shard_a2], "a2"), blocks_b)
    gap = scores_a2.entropy[rows, cols].mean() - scores_a.entropy[rows, cols].mean()
    assert gap < 0.1


def test_normalizer_refuses_scorer_shard_overlap():
    sequences = fit_sequences()
    scorer = fit(sequences)
    scores = score_blocks(scorer, random_blocks(7, 3, 16))
    overlap = DocManifest(("calibration-0", "scorer-1"), ("c0", "c1"))
    with pytest.raises(ValueError, match="scorer-1"):
        fit_normalizer(scorer, scores, overlap)
    with pytest.raises(ValueError):
        fit_normalizer(scorer, scores, scorer.fit_manifest)


# Normalization


def test_normalizer_monotone_and_frozen():
    scorer = fit(fit_sequences())
    calibration_blocks = random_blocks(8, 20, 64)
    raw = score_blocks(scorer, calibration_blocks)
    n_quantiles = 101
    scorer = fit_normalizer(
        scorer, raw, make_manifest("calibration", 20), n_quantiles=n_quantiles
    )
    normalized = normalize(scorer, raw)
    eps = 2.0 / (n_quantiles - 1) + 1.0 / raw.entropy.size
    for name in SIGNALS:
        x = getattr(raw, name).ravel()
        y = getattr(normalized, name).ravel()
        assert y.min() >= 0.0 and y.max() <= 1.0
        order = np.argsort(x, kind="stable")
        assert (np.diff(y[order]) >= 0).all()
        for level in np.linspace(0.05, 0.95, 19):
            q = np.quantile(x, level)
            mapped = normalize(
                scorer, ScoreArrays(*[np.full((1, 1), q)] * 3)
            ).__getattribute__(name)[0, 0]
            assert (x < q).mean() - eps <= mapped <= (x <= q).mean() + eps

    new_blocks = random_blocks(9, 5, 32)
    new_raw = score_blocks(scorer, new_blocks)
    new_norm = normalize(scorer, new_raw)
    for n in range(len(new_blocks)):
        alone = normalize(scorer, score_blocks(scorer, new_blocks[n : n + 1]))
        for x, y in zip(as_tuple(alone), as_tuple(new_norm)):
            assert np.array_equal(x[0], y[n])


def test_normalizer_hash():
    scorer = fit(fit_sequences())
    assert scorer.normalizer is None and scorer.normalizer_hash is None
    with pytest.raises(ValueError, match="normalizer"):
        normalize(scorer, score_blocks(scorer, random_blocks(0, 1, 4)))
    raw = score_blocks(scorer, random_blocks(10, 6, 32))
    calibration = make_manifest("calibration", 6)
    normed = fit_normalizer(scorer, raw, calibration)
    assert normed.scorer_hash == scorer.scorer_hash
    assert isinstance(normed.normalizer_hash, str) and len(normed.normalizer_hash) == 64
    assert (
        fit_normalizer(scorer, raw, calibration).normalizer_hash
        == normed.normalizer_hash
    )
    other_manifest = fit_normalizer(scorer, raw, make_manifest("calibration2", 6))
    assert other_manifest.normalizer_hash != normed.normalizer_hash
    other_scores = score_blocks(scorer, random_blocks(11, 6, 32))
    assert (
        fit_normalizer(scorer, other_scores, calibration).normalizer_hash
        != normed.normalizer_hash
    )


# Artifact and cache


def test_save_load_roundtrip(tmp_path):
    scorer = fit(fit_sequences(), history=5)
    normed = fit_normalizer(
        scorer, score_blocks(scorer, random_blocks(12, 4, 32)), make_manifest("cal", 4)
    )
    blocks = random_blocks(13, 3, 40)
    for name, original in [("plain.npz", scorer), ("normed.npz", normed)]:
        save_scorer(tmp_path / name, original)
        loaded = load_scorer(tmp_path / name)
        assert loaded.scorer_hash == original.scorer_hash
        assert loaded.normalizer_hash == original.normalizer_hash
        assert loaded.discounts == original.discounts
        assert loaded.fit_manifest == original.fit_manifest
        assert loaded.fit_token_count == original.fit_token_count == 370
        assert_scores_equal(
            score_blocks(loaded, blocks), score_blocks(original, blocks)
        )
    loaded = load_scorer(tmp_path / "normed.npz")
    assert_scores_equal(
        normalize(loaded, score_blocks(loaded, blocks)),
        normalize(normed, score_blocks(normed, blocks)),
    )


def rewrite_npz(path, **changes):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k].copy() for k in data.files}
    for key, fn in changes.items():
        arrays[key] = fn(arrays[key])
    np.savez(path, **arrays)


@pytest.mark.parametrize(
    "key, change",
    [
        ("trigram_counts", lambda a: np.where(np.arange(a.size) == 0, a + 1, a)),
        ("discounts", lambda a: a + np.array([0.0, 0.0, 0.01])),
        ("vocab_size", lambda a: a + 1),
        ("format_version", lambda a: a + 1),
        ("history", lambda a: a + 1),
        ("fit_doc_ids", lambda a: a[::-1].copy()),
        ("scorer_hash", lambda a: np.array("0" * 64)),
    ],
)
def test_load_rejects_tampering(tmp_path, key, change):
    path = tmp_path / "scorer.npz"
    save_scorer(path, fit(fit_sequences()))
    rewrite_npz(path, **{key: change})
    with pytest.raises(ValueError):
        load_scorer(path)


def test_load_rejects_normalizer_tampering(tmp_path):
    scorer = fit(fit_sequences())
    normed = fit_normalizer(
        scorer, score_blocks(scorer, random_blocks(12, 4, 32)), make_manifest("cal", 4)
    )
    path = tmp_path / "scorer.npz"
    save_scorer(path, normed)
    rewrite_npz(path, normalizer_entropy_y=lambda a: a * 0.5)
    with pytest.raises(ValueError):
        load_scorer(path)


def test_hash_covers_inputs():
    sequences = fit_sequences()
    base = fit(sequences).scorer_hash
    changed_token = [x.copy() for x in sequences]
    changed_token[3][5] = (changed_token[3][5] + 1) % (V - 1)
    variants = {
        "vocab_size": fit(sequences, vocab_size=V + 1),
        "bos_id": fit(sequences, bos_id=1),
        "discounts": fit(sequences, discounts=(0.3, 0.6, 0.75)),
        "history": fit(sequences, history=255),
        "tokenizer_hash": fit(sequences, tokenizer_hash="other-tokenizer"),
        "manifest": fit(sequences, prefix="other"),
        "token": fit(changed_token),
    }
    hashes = {name: s.scorer_hash for name, s in variants.items()}
    for name, value in hashes.items():
        assert value != base, name
    assert len(set(hashes.values())) == len(hashes)


def test_score_cache_roundtrip(tmp_path):
    scorer = fit(fit_sequences())
    blocks = random_blocks(14, 5, 48)
    scores = score_blocks(scorer, blocks)
    path = tmp_path / "cache.npz"
    save_score_cache(path, scores, scorer_hash=scorer.scorer_hash, blocks=blocks)
    with np.load(path, allow_pickle=False) as data:
        for name in SIGNALS:
            assert data[name].dtype == np.float16 and data[name].shape == blocks.shape
        assert int(data["format_version"]) == SCORER_FORMAT_VERSION
    digest = blocks_digest(blocks)
    cached = load_score_cache(
        path, scorer_hash=scorer.scorer_hash, blocks_digest=digest
    )
    for x, y in zip(as_tuple(cached), as_tuple(scores)):
        assert x.dtype == np.float16
        np.testing.assert_allclose(x.astype(np.float64), y, rtol=1e-3, atol=1e-3)

    with pytest.raises(ValueError, match="scorer_hash"):
        load_score_cache(path, scorer_hash="0" * 64, blocks_digest=digest)
    with pytest.raises(ValueError, match="blocks"):
        load_score_cache(
            path,
            scorer_hash=scorer.scorer_hash,
            blocks_digest=blocks_digest(blocks + 1),
        )
    rewrite_npz(path, entropy=lambda a: a + np.float16(1))
    with pytest.raises(ValueError, match="cache hash"):
        load_score_cache(path, scorer_hash=scorer.scorer_hash, blocks_digest=digest)
    with pytest.raises(ValueError, match="shape"):
        save_score_cache(
            path, scores, scorer_hash=scorer.scorer_hash, blocks=blocks[:, :-1]
        )


@pytest.mark.parametrize(
    "name, value, match",
    [
        ("novelty", 2049.0, "novelty"),
        ("entropy", 65505.0, "float16"),
        ("lagged_surprise", -70000.0, "float16"),
    ],
)
def test_score_cache_refuses_inexact_float16(tmp_path, name, value, match):
    scorer = fit(fit_sequences())
    blocks = random_blocks(15, 2, 8)
    raw = score_blocks(scorer, blocks)
    path = tmp_path / "cache.npz"
    arrays = {n: getattr(raw, n).copy() for n in SIGNALS}
    arrays[name][1, 3] = value
    with pytest.raises(ValueError, match=match):
        save_score_cache(
            path, ScoreArrays(**arrays), scorer_hash=scorer.scorer_hash, blocks=blocks
        )
    assert not path.exists()

    # Largest exact values and non-finite values are stored as given.
    arrays = {n: getattr(raw, n).copy() for n in SIGNALS}
    arrays["novelty"][1, 3] = 2048.0
    arrays["entropy"][0, 0] = 65504.0
    arrays["lagged_surprise"][0, 1] = np.inf
    save_score_cache(
        path, ScoreArrays(**arrays), scorer_hash=scorer.scorer_hash, blocks=blocks
    )
    cached = load_score_cache(
        path, scorer_hash=scorer.scorer_hash, blocks_digest=blocks_digest(blocks)
    )
    assert cached.novelty[1, 3] == 2048 and cached.entropy[0, 0] == 65504
    assert np.isposinf(cached.lagged_surprise[0, 1])


def test_score_cache_refuses_history_above_float16_integers(tmp_path):
    scorer = fit(fit_sequences(), history=2049)
    blocks = random_blocks(16, 2, 8)
    with pytest.raises(ValueError, match="novelty"):
        save_score_cache(
            tmp_path / "cache.npz",
            score_blocks(scorer, blocks),
            scorer_hash=scorer.scorer_hash,
            blocks=blocks,
        )


def test_normalizer_attach_builds_tables_once(tmp_path, monkeypatch):
    calls = []
    build = scores_module._build_tables

    def counting_build(*args):
        calls.append(1)
        return build(*args)

    monkeypatch.setattr(scores_module, "_build_tables", counting_build)
    scorer = fit(fit_sequences())
    assert len(calls) == 1
    normed = fit_normalizer(
        scorer, score_blocks(scorer, random_blocks(12, 4, 32)), make_manifest("cal", 4)
    )
    assert len(calls) == 1
    assert normed._tables is scorer._tables
    assert normed.scorer_hash == scorer.scorer_hash

    # The direct dataclass path rebuilds everything; the artifact must not change.
    rebuilt = dataclasses.replace(scorer, normalizer=normed.normalizer)
    calls.clear()
    assert rebuilt.scorer_hash == normed.scorer_hash
    assert rebuilt.normalizer_hash == normed.normalizer_hash
    save_scorer(tmp_path / "attached.npz", normed)
    save_scorer(tmp_path / "rebuilt.npz", rebuilt)
    assert (tmp_path / "attached.npz").read_bytes() == (
        tmp_path / "rebuilt.npz"
    ).read_bytes()

    loaded = load_scorer(tmp_path / "attached.npz")
    assert len(calls) == 1
    assert loaded.scorer_hash == normed.scorer_hash
    assert loaded.normalizer_hash == normed.normalizer_hash
    save_scorer(tmp_path / "loaded.npz", loaded)
    assert (tmp_path / "loaded.npz").read_bytes() == (
        tmp_path / "attached.npz"
    ).read_bytes()


def test_blocks_digest():
    blocks = random_blocks(15, 2, 6)
    assert blocks_digest(blocks) == blocks_digest(blocks.astype(np.int32))
    assert blocks_digest(blocks) != blocks_digest(blocks.reshape(3, 4))
    assert blocks_digest(blocks) != blocks_digest(blocks[:, ::-1].copy())


# Reproducibility


def test_determinism(tmp_path, monkeypatch):
    sequences = fit_sequences()
    a, b = fit(sequences), fit([x.copy() for x in sequences])
    assert a.scorer_hash == b.scorer_hash
    save_scorer(tmp_path / "a.npz", a)
    later = time.time() + 86400.0  # artifact bytes must not depend on the wall clock
    monkeypatch.setattr(time, "time", lambda: later)
    save_scorer(tmp_path / "b.npz", b)
    assert (tmp_path / "a.npz").read_bytes() == (tmp_path / "b.npz").read_bytes()
    blocks = random_blocks(16, 4, 50)
    assert_scores_equal(score_blocks(a, blocks), score_blocks(a, blocks))
    assert_scores_equal(score_blocks(a, blocks), score_blocks(b, blocks))


# Validation and scale


def fit_kwargs(**overrides):
    kwargs = {
        "sequences": fit_sequences(),
        "manifest": make_manifest("scorer", 5),
        "vocab_size": V,
        "bos_id": BOS,
        "tokenizer_hash": TOKENIZER,
        "exclude": [],
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize(
    "overrides",
    [
        {"sequences": fit_sequences()[:4]},
        {"sequences": [x.astype(np.float64) for x in fit_sequences()]},
        {"sequences": [x.astype(bool) for x in fit_sequences()]},
        {"sequences": [x.reshape(1, -1) for x in fit_sequences()]},
        {"sequences": [x.tolist() for x in fit_sequences()]},
        {"sequences": fit_sequences()[:4] + [np.array([V])]},
        {"sequences": fit_sequences()[:4] + [np.array([-1])]},
        {"sequences": [np.zeros(0, dtype=np.int64)] * 5},
        {"bos_id": V},
        {"bos_id": -1},
        {"vocab_size": 0},
        {"history": 0},
        {"vocab_size": 2**21, "bos_id": 0},
        {"discounts": (0.5, 0.5)},
        {"discounts": (0.5, 0.5, 0.0)},
        {"discounts": (0.5, 1.0, 0.5)},
        {"discounts": (0.5, float("nan"), 0.5)},
        {"tokenizer_hash": ""},
    ],
    ids=[
        "length_mismatch",
        "float_tokens",
        "bool_tokens",
        "not_1d",
        "not_ndarray",
        "id_too_large",
        "id_negative",
        "no_tokens",
        "bos_too_large",
        "bos_negative",
        "vocab_zero",
        "history_zero",
        "vocab_cube_overflow",
        "discounts_length",
        "discount_zero",
        "discount_one",
        "discount_nan",
        "empty_tokenizer_hash",
    ],
)
def test_fit_validation(overrides):
    with pytest.raises(ValueError):
        fit_scorer(**fit_kwargs(**overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"exclude": ["not-a-manifest"]},
        {"exclude": make_manifest("dev", 2)},
        {"manifest": list(make_manifest("scorer", 5).doc_ids)},
        {"history": 2.0},
    ],
    ids=["exclude_item", "exclude_not_sequence", "manifest_type", "history_float"],
)
def test_fit_type_validation(overrides):
    with pytest.raises(TypeError):
        fit_scorer(**fit_kwargs(**overrides))


def test_largest_vocab_fits():
    largest = 2**21 - 1  # largest V with V**3 < 2**63
    assert largest**3 < 2**63 <= (largest + 1) ** 3
    scorer = fit_scorer(
        **fit_kwargs(
            sequences=[np.array([largest - 1, 3, largest - 1, 3])] * 5,
            vocab_size=largest,
            bos_id=largest - 1,
        )
    )
    scores = score_blocks(scorer, np.array([[largest - 1, 3, largest - 1, 3, 0]]))
    assert (
        np.isfinite(scores.entropy).all() and np.isfinite(scores.lagged_surprise).all()
    )


@pytest.mark.parametrize(
    "blocks",
    [
        np.arange(5),
        np.zeros((2, 0), dtype=np.int64),
        np.array([[0, 1, V]]),
        np.array([[0, -1, 2]]),
        np.zeros((2, 3)),
        [[0, 1, 2]],
    ],
    ids=["not_2d", "empty_T", "id_too_large", "id_negative", "float", "list"],
)
def test_score_validation(blocks):
    with pytest.raises(ValueError):
        score_blocks(fit(fit_sequences()), blocks)


def test_other_validation():
    scorer = fit(fit_sequences())
    with pytest.raises(ValueError):
        dense_distribution(scorer, (0, V))
    with pytest.raises(ValueError):
        dense_distribution(scorer, (0,))
    big = fit([np.array([1, 2, 3])], vocab_size=65537)
    with pytest.raises(ValueError, match="65536"):
        dense_distribution(big, (0, 1))
    raw = score_blocks(scorer, random_blocks(0, 2, 8))
    with pytest.raises(ValueError):
        fit_normalizer(scorer, raw, make_manifest("cal", 2), n_quantiles=1)
    with pytest.raises(ValueError):
        ScoreArrays(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 4)))
    assert score_blocks(scorer, np.zeros((0, 4), dtype=np.int64)).entropy.shape == (
        0,
        4,
    )


def test_scoring_memory_independent_of_vocab():
    vocab = 2**20
    rng = np.random.default_rng(17)
    sequences = [rng.integers(0, vocab, size=1000) for _ in range(20)]
    sequences += [
        rng.integers(0, 64, size=1000) for _ in range(2)
    ]  # some seen contexts
    scorer = fit(sequences, vocab_size=vocab)
    blocks = np.concatenate(
        [rng.integers(0, vocab, size=(4, 256)), rng.integers(0, 64, size=(4, 256))]
    )
    tracemalloc.start()
    try:
        scores = score_blocks(scorer, blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 64 * 2**20, peak
    assert np.isfinite(scores.entropy).all()
    assert scores.entropy.max() <= math.log(vocab) + 1e-9
