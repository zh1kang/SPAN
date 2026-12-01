import hashlib
import subprocess
import sys

import numpy as np
import pytest
from data_fixtures import make_docs

from span.data.blocks import (
    ArrayBlockStream,
    BlockIterator,
    BlockStream,
    PackedIterator,
    SplitTokens,
    StreamExhaustedError,
    eval_windows,
    full_block_index,
    open_blocks,
    open_packed_stream,
    shuffled_order,
    window_bytes,
    write_blocks,
    write_packed_stream,
    write_split_tokens,
)
from span.data.tokenizer import EOS_ID, encode_docs, token_byte_lengths, train_tokenizer

T = 8
LENGTHS = (0, 5, 8, 17, 24)


def offsets_of(lengths):
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


def make_split(tmp_path, lengths=LENGTHS, seed=0, name="split"):
    rng = np.random.default_rng(seed)
    seqs = [rng.integers(2, 300, size=n).astype(np.uint16) for n in lengths]
    write_split_tokens(tmp_path / name, seqs, [2 * n for n in lengths])
    return SplitTokens.open(tmp_path / name), seqs


def test_split_tokens_roundtrip(tmp_path):
    split, seqs = make_split(tmp_path)
    assert split.num_docs == len(LENGTHS)
    assert split.offsets.tolist() == offsets_of(LENGTHS).tolist()
    assert split.doc_bytes.tolist() == [2 * n for n in LENGTHS]
    for i, seq in enumerate(seqs):
        assert split.doc(i).tolist() == seq.tolist()


def test_full_blocks_doc_local_exact_length():
    offsets = offsets_of(LENGTHS)
    index, _ = full_block_index(offsets, T)
    assert index.dtype == np.int64
    assert index.tolist() == [[2, 0], [3, 0], [3, 8], [4, 0], [4, 8], [4, 16]]
    lengths = np.diff(offsets)
    for doc, start in index:
        assert start % T == 0 and start + T <= lengths[doc]
    assert len({tuple(r) for r in index.tolist()}) == len(index)


def test_block_filter_report():
    _, report = full_block_index(offsets_of(LENGTHS), T)
    assert report.docs == 5 and report.docs_with_blocks == 3
    assert report.tokens == 54 and report.block_tokens == 48
    assert report.excluded_short_doc_tokens == 5 and report.excluded_tail_tokens == 1
    assert (
        report.block_tokens
        + report.excluded_short_doc_tokens
        + report.excluded_tail_tokens
        == report.tokens
    )
    assert report.retained_doc_fraction == pytest.approx(3 / 5)
    assert report.retained_token_fraction == pytest.approx(48 / 54)
    empty = full_block_index(offsets_of([]), T)[1]
    assert empty.tokens == 0 and empty.retained_token_fraction == 0.0


def test_same_filter_all_splits(tmp_path):
    for seed, name in enumerate(("calibration", "dev", "test")):
        lengths = np.random.default_rng(seed).integers(0, 40, size=12)
        split, seqs = make_split(tmp_path, lengths, seed, name)
        index, _ = full_block_index(split.offsets, T)
        path = tmp_path / f"{name}_blocks.npy"
        write_blocks(path, split, index, np.arange(len(index)), T)
        blocks = open_blocks(path)
        expected = [seqs[d][s : s + T].tolist() for d, s in index]
        assert blocks.tolist() == expected


def test_train_block_order_fixed_and_complete(tmp_path):
    split, seqs = make_split(tmp_path, [40, 17, 64, 3, 33])
    index, _ = full_block_index(split.offsets, T)
    n = len(index)
    order = shuffled_order(n, seed=0)
    assert sorted(order.tolist()) == list(range(n))
    assert order.tolist() == shuffled_order(n, seed=0).tolist()
    assert order.tolist() != shuffled_order(n, seed=1).tolist()
    h1 = write_blocks(tmp_path / "a.npy", split, index, order, T)
    h2 = write_blocks(tmp_path / "b.npy", split, index, order, T)
    assert h1 == h2 == hashlib.sha256((tmp_path / "a.npy").read_bytes()).hexdigest()
    blocks = open_blocks(tmp_path / "a.npy")
    assert blocks.shape == (n, T) and blocks.dtype == np.uint16
    for r, i in enumerate(order):
        d, s = index[i]
        assert blocks[r].tolist() == seqs[d][s : s + T].tolist()
    with pytest.raises(ValueError, match="permutation"):
        write_blocks(tmp_path / "c.npy", split, index, np.zeros(n, dtype=np.int64), T)


def test_packed_stream_separators(tmp_path):
    split, seqs = make_split(tmp_path, [3, 1, 0, 2, 5])
    path = tmp_path / "packed.npy"
    digest = write_packed_stream(path, split, np.arange(split.num_docs), EOS_ID)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    stream = open_packed_stream(path)
    expected = np.concatenate([np.append(s, EOS_ID) for s in seqs]).tolist()
    assert stream.tolist() == expected
    assert (stream == EOS_ID).sum() == split.num_docs
    assert 0 not in stream.tolist()

    it = PackedIterator(stream, digest, window=4)
    assert it.num_windows == len(expected) // 4 and it.tail_tokens == len(expected) % 4
    rows, toks = it.next_blocks(it.num_windows)
    assert rows.tolist() == list(range(it.num_windows))
    assert toks.reshape(-1).tolist() == expected[: 4 * it.num_windows]

    reordered = tmp_path / "packed_rev.npy"
    write_packed_stream(reordered, split, np.arange(split.num_docs)[::-1], EOS_ID)
    expected_rev = np.concatenate([np.append(s, EOS_ID) for s in seqs[::-1]])
    assert open_packed_stream(reordered).tolist() == expected_rev.tolist()


def blocks_file(tmp_path, n=23):
    split, _ = make_split(tmp_path, [T] * n, seed=3)
    index, _ = full_block_index(split.offsets, T)
    path = tmp_path / "blocks.npy"
    return path, write_blocks(path, split, index, np.arange(n), T)


@pytest.mark.parametrize("batch", [1, 3, 7])
def test_iterator_resume_equals_uninterrupted(tmp_path, batch):
    path, digest = blocks_file(tmp_path)
    blocks = open_blocks(path)
    n = len(blocks)
    full = BlockIterator(blocks, digest)
    uninterrupted = []
    while full.remaining >= batch:
        rows, toks = full.next_blocks(batch)
        assert toks.tolist() == blocks[rows].tolist()
        uninterrupted.append(rows)
    for k in range(len(uninterrupted) + 1):
        first = BlockIterator(blocks, digest)
        seen = [first.next_blocks(batch)[0] for _ in range(k)]
        state = first.state_dict()
        assert state == {"cursor": k * batch, "file_hash": digest}
        resumed = BlockIterator(open_blocks(path), digest)
        resumed.load_state_dict(state)
        while resumed.remaining >= batch:
            seen.append(resumed.next_blocks(batch)[0])
        assert [r.tolist() for r in seen] == [r.tolist() for r in uninterrupted]
    flat = np.concatenate(uninterrupted).tolist()
    assert flat == list(range(len(flat))) and n - len(flat) < batch


def test_iterators_satisfy_block_stream(tmp_path):
    path, digest = blocks_file(tmp_path, n=6)
    blocks = open_blocks(path)
    it = BlockIterator(blocks, digest)
    assert isinstance(it, BlockStream) and it.T == T
    it.next_blocks(2)
    rows, toks = it.next_blocks(3)
    assert rows.dtype == np.int64 and rows.tolist() == [2, 3, 4]
    assert toks.dtype == np.int64 and toks.shape == (3, T)
    assert toks.tolist() == blocks[2:5].tolist()

    split, _ = make_split(tmp_path / "p", [7, 0, 12, 3])
    packed = tmp_path / "packed.npy"
    packed_digest = write_packed_stream(packed, split, np.arange(4), EOS_ID)
    window = 5
    p = PackedIterator(open_packed_stream(packed), packed_digest, window)
    assert isinstance(p, BlockStream) and p.T == window
    rows, toks = p.next_blocks(2)
    assert rows.tolist() == [0, 1] and toks.dtype == np.int64

    a = ArrayBlockStream(np.asarray(blocks))
    assert isinstance(a, BlockStream) and a.state_dict() == {"cursor": 0}
    assert a.next_blocks(2)[1].tolist() == blocks[:2].tolist()
    with pytest.raises(ValueError, match="cursor"):
        a.load_state_dict({"cursor": 0, "file_hash": digest})
    with pytest.raises(ValueError, match="file_hash"):
        BlockIterator(blocks, None)


def test_iterator_exhausted_no_wrap(tmp_path):
    path, digest = blocks_file(tmp_path, n=10)
    it = BlockIterator(open_blocks(path), digest)
    it.next_blocks(4)
    it.next_blocks(4)
    assert it.remaining == 2
    with pytest.raises(StreamExhaustedError):
        it.next_blocks(3)
    assert it.remaining == 2 and it.state_dict()["cursor"] == 8
    rows, _ = it.next_blocks(2)
    assert rows.tolist() == [8, 9] and it.remaining == 0
    with pytest.raises(StreamExhaustedError):
        it.next_blocks(1)
    with pytest.raises(ValueError):
        it.next_blocks(0)


def test_iterator_rejects_wrong_file_hash_and_bad_cursor(tmp_path):
    path, digest = blocks_file(tmp_path, n=5)
    it = BlockIterator(open_blocks(path), digest)
    with pytest.raises(ValueError, match="file_hash"):
        it.load_state_dict({"cursor": 0, "file_hash": "0" * 64})
    for cursor in (-1, 6):
        with pytest.raises(ValueError, match="cursor"):
            it.load_state_dict({"cursor": cursor, "file_hash": digest})
    for cursor in (1.5, True):
        with pytest.raises(TypeError, match="cursor"):
            it.load_state_dict({"cursor": cursor, "file_hash": digest})
    with pytest.raises(ValueError):
        it.load_state_dict({"cursor": 0})
    it.load_state_dict({"cursor": 5, "file_hash": digest})
    assert it.remaining == 0


def test_packed_iterator_resume(tmp_path):
    split, _ = make_split(tmp_path, [7, 0, 12, 3, 30, 9, 1])
    path = tmp_path / "packed.npy"
    digest = write_packed_stream(path, split, np.arange(split.num_docs), EOS_ID)
    stream = open_packed_stream(path)
    window = 5
    full = PackedIterator(stream, digest, window)
    expected = []
    while full.remaining >= 2:
        expected.append(full.next_blocks(2))
    for k in range(len(expected) + 1):
        it = PackedIterator(stream, digest, window)
        got = [it.next_blocks(2) for _ in range(k)]
        resumed = PackedIterator(open_packed_stream(path), digest, window)
        resumed.load_state_dict(it.state_dict())
        while resumed.remaining >= 2:
            got.append(resumed.next_blocks(2))
        assert [(r.tolist(), t.tolist()) for r, t in got] == [
            (r.tolist(), t.tolist()) for r, t in expected
        ]
    with pytest.raises(StreamExhaustedError):
        full.next_blocks(full.remaining + 1)
    with pytest.raises(ValueError, match="file_hash"):
        PackedIterator(stream, "x", window).load_state_dict(full.state_dict())


def test_eval_windows_cover_once():
    lengths = [0, 3, 8, 10, 1, 4]
    offsets = offsets_of(lengths)
    windows = eval_windows(offsets, max_len=4)
    assert windows.dtype == np.int64
    assert windows.tolist() == [
        [1, 0, 3],
        [2, 0, 4],
        [2, 4, 4],
        [3, 0, 4],
        [3, 4, 4],
        [3, 8, 2],
        [4, 0, 1],
        [5, 0, 4],
    ]
    rng = np.random.default_rng(0)
    lengths = rng.integers(0, 3000, size=40)
    offsets = offsets_of(lengths)
    windows = eval_windows(offsets, max_len=1024)
    covered = np.zeros(offsets[-1], dtype=np.int64)
    for doc, start, length in windows:
        assert 1 <= length <= 1024 and start + length <= lengths[doc]
        covered[offsets[doc] + start : offsets[doc] + start + length] += 1
    assert (covered == 1).all()


def test_window_bytes_match_text(tmp_path):
    texts = [t for _, t in make_docs(30, seed=5, max_words=400)] + ["", "é😀"]
    tok = train_tokenizer(texts, vocab_size=300)
    seqs = encode_docs(tok, texts)
    utf8 = [len(t.encode("utf-8")) for t in texts]
    write_split_tokens(tmp_path / "dev", seqs, utf8)
    split = SplitTokens.open(tmp_path / "dev")
    windows = eval_windows(split.offsets, max_len=16)
    per_window = window_bytes(split, windows, token_byte_lengths(tok))
    per_doc = np.bincount(windows[:, 0], weights=per_window, minlength=len(texts))
    assert per_doc.astype(np.int64).tolist() == utf8


def test_training_imports_skip_pyarrow_and_tokenizers():
    code = (
        "import sys\n"
        "import span.training.trainer, span.grouping.scores\n"
        "from span.data import ArrayBlockStream, BlockIterator, StreamExhaustedError\n"
        "heavy = sorted({'pyarrow', 'tokenizers'} & set(sys.modules))\n"
        "assert not heavy, heavy\n"
        "import span.data\n"
        "for name in span.data.__all__:\n"
        "    getattr(span.data, name)\n"
        "assert {'pyarrow', 'tokenizers'} <= set(sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
