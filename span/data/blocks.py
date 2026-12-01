"""Token stores, document-local blocks, the packed stream, eval windows, and data cursors.

SPAN.md sections 6.1, 7, 11.1, and 13. A split's token store holds each document's BOS-free,
EOS-free uint16 tokens back to back with int64 offsets (offsets[0] = 0, N + 1 entries) and each
document's UTF-8 byte count.

- Blocks: every full, non-overlapping T-token window inside one document; short documents and
  tails are excluded and reported. Rows are BOS-free; the loader prepends BOS. One filter
  (full_block_index) serves every split and every arm.
- Packed stream (faithful TST arm and its paired NTP run): documents in the given order, each
  followed by one EOS. EOS packing is an assumption, not a published TST detail (SPAN.md 6.1).
- Eval windows: every document cut into consecutive windows of up to max_len tokens, including
  short documents and tails, so they cover every token once.
- Streams: every block stream satisfies BlockStream. A stream reads rows in file order through
  an integer cursor; resuming from state_dict() continues the same order. Streams never wrap or
  repeat; StreamExhaustedError is raised when a request does not fit.
"""

import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from span.data.manifests import sha256_file

TOKENS_FILE = "tokens.u16"
OFFSETS_FILE = "offsets.i64"
DOC_BYTES_FILE = "doc_bytes.i64"

_FLUSH_TOKENS = 1 << 24
_CHUNK_ROWS = 1 << 14
_CHUNK_DOCS = 1 << 16


def ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Concatenation of arange(s, s + n) for each (s, n), as int64."""
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    first = np.cumsum(lengths) - lengths
    return np.repeat(starts - first, lengths) + np.arange(lengths.sum(), dtype=np.int64)


def _tmp_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _finish(tmp: Path, path: Path) -> str:
    digest = sha256_file(tmp)
    os.replace(tmp, path)
    return digest


# Token stores


def write_split_tokens(
    directory: str | os.PathLike,
    token_seqs: Iterable[np.ndarray],
    utf8_bytes: Iterable[int],
) -> None:
    """Write tokens.u16, offsets.i64, and doc_bytes.i64 for documents in the given order."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    offsets, pending, pending_tokens = [0], [], 0
    with open(directory / TOKENS_FILE, "wb") as f:
        for i, seq in enumerate(token_seqs):
            if (
                not isinstance(seq, np.ndarray)
                or seq.dtype != np.uint16
                or seq.ndim != 1
            ):
                raise ValueError(f"token_seqs[{i}] must be a 1-D uint16 array")
            pending.append(seq)
            pending_tokens += len(seq)
            offsets.append(offsets[-1] + len(seq))
            if pending_tokens >= _FLUSH_TOKENS:
                f.write(np.concatenate(pending).astype("<u2").tobytes())
                pending, pending_tokens = [], 0
        if pending:
            f.write(np.concatenate(pending).astype("<u2").tobytes())
    doc_bytes = np.fromiter(utf8_bytes, dtype=np.int64)
    if len(doc_bytes) != len(offsets) - 1:
        raise ValueError(
            f"{len(doc_bytes)} byte counts for {len(offsets) - 1} documents"
        )
    if (doc_bytes < 0).any():
        raise ValueError("utf8_bytes must be non-negative")
    np.asarray(offsets, dtype="<i8").tofile(directory / OFFSETS_FILE)
    doc_bytes.astype("<i8").tofile(directory / DOC_BYTES_FILE)


def _read_array(path: Path, dtype: str) -> np.ndarray:
    if path.stat().st_size == 0:
        return np.zeros(0, dtype=dtype)
    return np.memmap(path, dtype=dtype, mode="r")


@dataclass(frozen=True, eq=False)
class SplitTokens:
    """Read-only memmaps of one split's token store."""

    tokens: np.ndarray
    offsets: np.ndarray
    doc_bytes: np.ndarray

    @classmethod
    def open(cls, directory: str | os.PathLike) -> "SplitTokens":
        directory = Path(directory)
        tokens = _read_array(directory / TOKENS_FILE, "<u2")
        offsets = np.asarray(_read_array(directory / OFFSETS_FILE, "<i8"))
        doc_bytes = _read_array(directory / DOC_BYTES_FILE, "<i8")
        if len(offsets) != len(doc_bytes) + 1 or offsets[0] != 0:
            raise ValueError(
                f"{directory}: offsets must have N + 1 entries starting at 0"
            )
        if (np.diff(offsets) < 0).any() or offsets[-1] != len(tokens):
            raise ValueError(f"{directory}: offsets do not match the token file")
        return cls(tokens, offsets, doc_bytes)

    @property
    def num_docs(self) -> int:
        return len(self.offsets) - 1

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def doc(self, i: int) -> np.ndarray:
        return self.tokens[self.offsets[i] : self.offsets[i + 1]]


# Blocks


@dataclass(frozen=True)
class BlockReport:
    """Token accounting of the full-block filter for one split."""

    docs: int
    docs_with_blocks: int
    tokens: int
    block_tokens: int
    excluded_short_doc_tokens: int
    excluded_tail_tokens: int

    @property
    def retained_doc_fraction(self) -> float:
        return self.docs_with_blocks / self.docs if self.docs else 0.0

    @property
    def retained_token_fraction(self) -> float:
        return self.block_tokens / self.tokens if self.tokens else 0.0

    def to_json(self) -> dict:
        return asdict(self) | {
            "retained_doc_fraction": self.retained_doc_fraction,
            "retained_token_fraction": self.retained_token_fraction,
        }


def full_block_index(offsets: np.ndarray, T: int) -> tuple[np.ndarray, BlockReport]:
    """(doc, start) of every full T-token window inside one document, in document order."""
    if T < 1:
        raise ValueError(f"T must be >= 1, got {T}")
    lengths = np.diff(np.asarray(offsets, dtype=np.int64))
    per_doc = lengths // T
    doc = np.repeat(np.arange(len(lengths), dtype=np.int64), per_doc)
    start = ranges(np.zeros(len(lengths), dtype=np.int64), per_doc) * T
    short = lengths < T
    report = BlockReport(
        docs=len(lengths),
        docs_with_blocks=int((~short).sum()),
        tokens=int(lengths.sum()),
        block_tokens=int(per_doc.sum()) * T,
        excluded_short_doc_tokens=int(lengths[short].sum()),
        excluded_tail_tokens=int((lengths[~short] % T).sum()),
    )
    if (
        report.block_tokens
        + report.excluded_short_doc_tokens
        + report.excluded_tail_tokens
        != (report.tokens)
    ):
        raise AssertionError("block accounting does not add up")
    return np.stack([doc, start], axis=1), report


def shuffled_order(n: int, seed: int) -> np.ndarray:
    """The fixed row order of the train block file."""
    return np.random.default_rng(seed).permutation(n).astype(np.int64)


def _check_permutation(order: np.ndarray, n: int, name: str) -> np.ndarray:
    order = np.asarray(order, dtype=np.int64)
    if order.shape != (n,) or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError(f"{name} must be a permutation of range({n})")
    return order


def write_blocks(
    path: str | os.PathLike,
    split_tokens: SplitTokens,
    index: np.ndarray,
    order: np.ndarray,
    T: int,
) -> str:
    """Write blocks [Nb, T] uint16 as .npy with file row r = index[order[r]]; return its sha256."""
    path = Path(path)
    index = np.asarray(index, dtype=np.int64)
    order = _check_permutation(order, len(index), "order")
    lengths = split_tokens.lengths
    if len(index) and (
        (index[:, 1] % T != 0).any() or (index[:, 1] + T > lengths[index[:, 0]]).any()
    ):
        raise ValueError("index rows must be T-aligned windows inside one document")
    tmp = _tmp_path(path)
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype="<u2", shape=(len(index), T))
    for r0 in range(0, len(index), _CHUNK_ROWS):
        rows = index[order[r0 : r0 + _CHUNK_ROWS]]
        starts = split_tokens.offsets[rows[:, 0]] + rows[:, 1]
        out[r0 : r0 + len(rows)] = split_tokens.tokens[starts[:, None] + np.arange(T)]
    out.flush()
    del out
    return _finish(tmp, path)


def open_blocks(path: str | os.PathLike) -> np.ndarray:
    blocks = np.load(path, mmap_mode="r")
    if blocks.ndim != 2 or blocks.dtype != np.uint16:
        raise ValueError(f"{path}: blocks must be a 2-D uint16 array")
    return blocks


def write_packed_stream(
    path: str | os.PathLike,
    split_tokens: SplitTokens,
    doc_order: np.ndarray,
    eos_id: int,
) -> str:
    """Write documents in doc_order, each followed by eos_id, as a 1-D uint16 .npy."""
    path = Path(path)
    doc_order = _check_permutation(doc_order, split_tokens.num_docs, "doc_order")
    lengths = split_tokens.lengths
    total = int(lengths.sum()) + split_tokens.num_docs
    tmp = _tmp_path(path)
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype="<u2", shape=(total,))
    position = 0
    for d0 in range(0, len(doc_order), _CHUNK_DOCS):
        docs = doc_order[d0 : d0 + _CHUNK_DOCS]
        n = lengths[docs]
        dest = position + np.cumsum(n + 1) - (n + 1)
        out[ranges(dest, n)] = split_tokens.tokens[
            ranges(split_tokens.offsets[docs], n)
        ]
        out[dest + n] = eos_id
        position += int((n + 1).sum())
    out.flush()
    del out
    return _finish(tmp, path)


def open_packed_stream(path: str | os.PathLike) -> np.ndarray:
    stream = np.load(path, mmap_mode="r")
    if stream.ndim != 1 or stream.dtype != np.uint16:
        raise ValueError(f"{path}: packed stream must be a 1-D uint16 array")
    return stream


# Unfiltered eval stream


def eval_windows(offsets: np.ndarray, max_len: int = 1024) -> np.ndarray:
    """(doc, start, length) of consecutive windows of up to max_len tokens over every document."""
    if max_len < 1:
        raise ValueError(f"max_len must be >= 1, got {max_len}")
    lengths = np.diff(np.asarray(offsets, dtype=np.int64))
    per_doc = -(-lengths // max_len)
    doc = np.repeat(np.arange(len(lengths), dtype=np.int64), per_doc)
    start = ranges(np.zeros(len(lengths), dtype=np.int64), per_doc) * max_len
    length = np.minimum(max_len, lengths[doc] - start)
    return np.stack([doc, start, length], axis=1)


def window_bytes(
    split_tokens: SplitTokens, windows: np.ndarray, byte_lengths: np.ndarray
) -> np.ndarray:
    """UTF-8 bytes of each window: the sum of its tokens' byte lengths."""
    cumulative = np.concatenate(
        [[0], np.cumsum(np.asarray(byte_lengths, dtype=np.int64)[split_tokens.tokens])]
    )
    starts = split_tokens.offsets[windows[:, 0]] + windows[:, 1]
    return cumulative[starts + windows[:, 2]] - cumulative[starts]


# Streams


class StreamExhaustedError(RuntimeError):
    """The block stream has fewer blocks left than requested; data is never repeated."""


@runtime_checkable
class BlockStream(Protocol):
    """Ordered source blocks of T tokens with a resumable cursor.

    next_blocks(n) returns (block_indices int64 [n], tokens int64 [n, T]). Block indices are
    stable global indices: they seed the random controls and index score rows.
    """

    T: int

    def next_blocks(self, n: int) -> tuple[np.ndarray, np.ndarray]: ...

    def state_dict(self) -> dict: ...

    def load_state_dict(self, state: dict) -> None: ...


class _RowStream:
    """Rows [0, num_rows) in order; a row's index is its global block index.

    With a file_hash, the state records it and load_state_dict rejects another file's state.
    """

    def __init__(self, num_rows: int, T: int, file_hash: str | None):
        if T < 1:
            raise ValueError(f"T must be >= 1, got {T}")
        self.T = int(T)
        self._num_rows = int(num_rows)
        self._file_hash = file_hash
        self.cursor = 0

    @property
    def remaining(self) -> int:
        return self._num_rows - self.cursor

    def _check_cursor(self, cursor) -> int:
        if isinstance(cursor, bool) or not isinstance(cursor, int | np.integer):
            raise TypeError(f"cursor must be an int, got {cursor!r}")
        if not 0 <= cursor <= self._num_rows:
            raise ValueError(f"cursor {cursor} outside [0, {self._num_rows}]")
        return int(cursor)

    def next_blocks(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """The next n rows: (global block indices int64 [n], tokens int64 [n, T])."""
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
            raise ValueError(f"n must be an int >= 1, got {n!r}")
        end = self.cursor + int(n)
        if end > self._num_rows:
            raise StreamExhaustedError(
                f"block stream exhausted: requested blocks [{self.cursor}, {end}) "
                f"but the stream holds {self._num_rows}; data is never repeated"
            )
        tokens = self._read(self.cursor, end).astype(np.int64)
        indices = np.arange(self.cursor, end, dtype=np.int64)
        self.cursor = end
        return indices, tokens

    def _read(self, start: int, stop: int) -> np.ndarray:
        raise NotImplementedError

    def state_dict(self) -> dict:
        state = {"cursor": self.cursor}
        if self._file_hash is not None:
            state["file_hash"] = self._file_hash
        return state

    def load_state_dict(self, state: dict) -> None:
        keys = {"cursor"} if self._file_hash is None else {"cursor", "file_hash"}
        if set(state) != keys:
            raise ValueError(f"state must hold {sorted(keys)}, got {sorted(state)}")
        if self._file_hash is not None and state["file_hash"] != self._file_hash:
            raise ValueError("state file_hash does not match this data file")
        self.cursor = self._check_cursor(state["cursor"])


class ArrayBlockStream(_RowStream):
    """Yield rows of tokens [N, T] (array or np.memmap) in order, starting at row start."""

    def __init__(self, tokens: np.ndarray, start: int = 0):
        if tokens.ndim != 2 or not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError(
                f"tokens must be integer [N, T], got {tokens.dtype} {tokens.shape}"
            )
        super().__init__(len(tokens), tokens.shape[1], None)
        self.tokens = tokens
        self.cursor = self._check_cursor(start)

    def _read(self, start: int, stop: int) -> np.ndarray:
        return np.asarray(self.tokens[start:stop])


def _check_file_hash(file_hash) -> str:
    if not isinstance(file_hash, str) or not file_hash:
        raise ValueError("file_hash must be a non-empty str")
    return file_hash


class BlockIterator(_RowStream):
    """Rows of a uint16 block file [N, T] in file order; the state names the file's sha256."""

    def __init__(self, blocks: np.ndarray, file_hash: str):
        if blocks.ndim != 2:
            raise ValueError("blocks must be [N, T]")
        super().__init__(len(blocks), blocks.shape[1], _check_file_hash(file_hash))
        self._blocks = blocks

    def _read(self, start: int, stop: int) -> np.ndarray:
        return np.asarray(self._blocks[start:stop])


class PackedIterator(_RowStream):
    """Non-overlapping windows of a packed stream; a tail shorter than window is not returned."""

    def __init__(self, stream: np.ndarray, file_hash: str, window: int):
        if stream.ndim != 1 or window < 1:
            raise ValueError("stream must be 1-D and window >= 1")
        super().__init__(len(stream) // window, window, _check_file_hash(file_hash))
        self._stream = stream
        self.window = int(window)
        self.tail_tokens = len(stream) % window

    @property
    def num_windows(self) -> int:
        return self._num_rows

    def _read(self, start: int, stop: int) -> np.ndarray:
        w = self.window
        return np.asarray(self._stream[start * w : stop * w]).reshape(stop - start, w)
