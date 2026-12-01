from typing import Protocol, runtime_checkable

import numpy as np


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


class ArrayBlockStream:
    """Yield rows of tokens [N, T] (array or np.memmap) in order, starting at row start."""

    def __init__(self, tokens: np.ndarray, start: int = 0):
        if tokens.ndim != 2 or not np.issubdtype(tokens.dtype, np.integer):
            raise ValueError(
                f"tokens must be integer [N, T], got {tokens.dtype} {tokens.shape}"
            )
        if tokens.shape[1] < 1:
            raise ValueError("tokens must have T >= 1")
        self.tokens = tokens
        self.T = int(tokens.shape[1])
        self.cursor = self._check_cursor(start)

    def _check_cursor(self, cursor) -> int:
        if isinstance(cursor, bool) or not isinstance(cursor, int | np.integer):
            raise TypeError(f"cursor must be an int, got {cursor!r}")
        if not 0 <= cursor <= len(self.tokens):
            raise ValueError(f"cursor {cursor} outside [0, {len(self.tokens)}]")
        return int(cursor)

    def next_blocks(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        end = self.cursor + n
        if end > len(self.tokens):
            raise StreamExhaustedError(
                f"block stream exhausted: requested blocks [{self.cursor}, {end}) "
                f"but the stream holds {len(self.tokens)}; data is never repeated"
            )
        indices = np.arange(self.cursor, end, dtype=np.int64)
        tokens = np.array(self.tokens[self.cursor : end], dtype=np.int64)
        self.cursor = end
        return indices, tokens

    def state_dict(self) -> dict:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict) -> None:
        self.cursor = self._check_cursor(state["cursor"])
