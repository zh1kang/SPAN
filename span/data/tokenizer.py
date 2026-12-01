"""16,384-token byte-level BPE (SPAN.md section 7).

HF tokenizers BPE with no normalizer, a ByteLevel pre-tokenizer (add_prefix_space=False), and a
ByteLevel decoder. The initial alphabet is the 256 byte symbols, so every text encodes losslessly
and every non-special token string has one character per UTF-8 byte. Special tokens BOS and EOS
take ids 0 and 1. encode never inserts them, and literal "<|bos|>" text encodes as ordinary
bytes. Document token sequences hold no BOS and no EOS; loaders add them.
"""

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

BOS = "<|bos|>"
EOS = "<|eos|>"
BOS_ID = 0
EOS_ID = 1
SPECIALS = {BOS: BOS_ID, EOS: EOS_ID}

_MAX_VOCAB = 65535  # tokens are stored as uint16
_FILES = ("vocab.json", "merges.txt", "special_tokens.json")


def _empty_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


def _configure(tok: Tokenizer) -> Tokenizer:
    tok.encode_special_tokens = True
    return tok


def train_tokenizer(texts: Iterable[str], vocab_size: int = 16384) -> Tokenizer:
    """Train on texts in the given order; raise unless the vocabulary has exactly vocab_size."""
    if not 2 + 256 <= vocab_size <= _MAX_VOCAB:
        raise ValueError(f"vocab_size must be in [258, {_MAX_VOCAB}], got {vocab_size}")
    tok = _empty_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=0,
        special_tokens=[BOS, EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer)
    if tok.get_vocab_size() != vocab_size:
        raise ValueError(
            f"trainer returned vocab size {tok.get_vocab_size()}, expected {vocab_size}; "
            "the training sample is too small"
        )
    for token, token_id in SPECIALS.items():
        if tok.token_to_id(token) != token_id:
            raise ValueError(f"{token} must have id {token_id}")
    return _configure(tok)


def _canonical_parts(tok: Tokenizer) -> dict[str, str]:
    """vocab.json, merges.txt, and special_tokens.json contents derived from tok."""
    model = json.loads(tok.to_str())["model"]
    merges = "".join(f"{a} {b}\n" for a, b in model["merges"])
    return {
        "vocab.json": json.dumps(model["vocab"], sort_keys=True, ensure_ascii=False)
        + "\n",
        "merges.txt": merges,
        "special_tokens.json": json.dumps(SPECIALS, sort_keys=True) + "\n",
    }


def _hash_parts(parts: dict[str, str]) -> str:
    h = hashlib.sha256()
    for name in _FILES:
        data = parts[name].encode()
        h.update(name.encode() + b"\0" + len(data).to_bytes(8, "little") + data)
    return h.hexdigest()


def save_tokenizer(tok: Tokenizer, directory: str | os.PathLike) -> str:
    """Write tokenizer.json, vocab.json, merges.txt, special_tokens.json and tokenizer_hash.txt."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    parts = _canonical_parts(tok)
    for name, text in parts.items():
        (directory / name).write_text(text, encoding="utf-8")
    (directory / "tokenizer.json").write_text(tok.to_str(), encoding="utf-8")
    digest = _hash_parts(parts)
    (directory / "tokenizer_hash.txt").write_text(digest + "\n")
    return digest


def load_tokenizer(directory: str | os.PathLike) -> tuple[Tokenizer, str]:
    """Load tokenizer.json; raise ValueError unless it, the part files, and the hash agree."""
    directory = Path(directory)
    stored = (directory / "tokenizer_hash.txt").read_text().strip()
    files = {name: (directory / name).read_text(encoding="utf-8") for name in _FILES}
    if _hash_parts(files) != stored:
        raise ValueError(
            f"{directory}: tokenizer files do not match tokenizer_hash.txt"
        )
    tok = Tokenizer.from_str((directory / "tokenizer.json").read_text(encoding="utf-8"))
    if _hash_parts(_canonical_parts(tok)) != stored:
        raise ValueError(
            f"{directory}: tokenizer.json does not match tokenizer_hash.txt"
        )
    loaded, expected = json.loads(tok.to_str()), json.loads(_empty_tokenizer().to_str())
    for key in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
        if loaded[key] != expected[key]:
            raise ValueError(f"{directory}: unexpected tokenizer {key} {loaded[key]!r}")
    return _configure(tok), stored


def token_byte_lengths(tok: Tokenizer) -> np.ndarray:
    """UTF-8 byte length of each token id; special tokens count 0 bytes."""
    alphabet = set(pre_tokenizers.ByteLevel.alphabet())
    lengths = np.zeros(tok.get_vocab_size(), dtype=np.int64)
    for token, token_id in tok.get_vocab().items():
        if token in SPECIALS:
            continue
        if not set(token) <= alphabet:
            raise ValueError(f"token {token!r} is not a byte-level symbol string")
        lengths[token_id] = len(token)
    return lengths


def encode_docs(tok: Tokenizer, texts: list[str]) -> list[np.ndarray]:
    """Token ids of each text as uint16, with no special tokens added."""
    if tok.get_vocab_size() > _MAX_VOCAB:
        raise ValueError(f"vocab size {tok.get_vocab_size()} does not fit uint16")
    encodings = tok.encode_batch(list(texts), add_special_tokens=False)
    return [np.array(e.ids, dtype=np.uint16) for e in encodings]
