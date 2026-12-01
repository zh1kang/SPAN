import numpy as np
import pytest
from data_fixtures import make_docs

from span.data.tokenizer import (
    BOS,
    BOS_ID,
    EOS,
    EOS_ID,
    encode_docs,
    load_tokenizer,
    save_tokenizer,
    token_byte_lengths,
    train_tokenizer,
)

V = 300
SAMPLES = [
    "",
    "plain ascii text.",
    "  leading and trailing spaces  ",
    "\ttabs\tand\nnew\nlines\n\n",
    "日本語のテキスト",
    "emoji 😀👍🏽 mix",
    "combining é and ä",
    "\r\n windows line ends \r\n",
]


@pytest.fixture(scope="module")
def sample_texts():
    return [t for _, t in make_docs(80, seed=1)]


@pytest.fixture(scope="module")
def tok(sample_texts):
    return train_tokenizer(sample_texts, vocab_size=V)


def test_roundtrip_unicode_whitespace(tok, sample_texts):
    for text in SAMPLES + sample_texts[:10]:
        ids = tok.encode(text, add_special_tokens=False).ids
        assert tok.decode(ids, skip_special_tokens=False) == text
    seqs = encode_docs(tok, SAMPLES)
    assert all(s.dtype == np.uint16 for s in seqs)
    for text, seq in zip(SAMPLES, seqs):
        assert tok.decode(seq.tolist(), skip_special_tokens=False) == text


def test_specials(tok):
    assert (BOS, EOS) == ("<|bos|>", "<|eos|>")
    assert tok.token_to_id(BOS) == BOS_ID == 0
    assert tok.token_to_id(EOS) == EOS_ID == 1
    for seq in encode_docs(tok, SAMPLES + ["x"]):
        assert BOS_ID not in seq and EOS_ID not in seq
    text = f"a {BOS} b {EOS}c"
    (seq,) = encode_docs(tok, [text])
    assert BOS_ID not in seq and EOS_ID not in seq
    assert tok.decode(seq.tolist(), skip_special_tokens=False) == text


def test_vocab_size_exact_and_too_small_raises(tok):
    assert tok.get_vocab_size() == V
    with pytest.raises(ValueError, match="vocab"):
        train_tokenizer(["ab ab ab"], vocab_size=V)
    with pytest.raises(ValueError, match="65535"):
        train_tokenizer(["ab"], vocab_size=70000)


def test_hash_stable(tmp_path, sample_texts):
    a = save_tokenizer(train_tokenizer(sample_texts, V), tmp_path / "a")
    b = save_tokenizer(train_tokenizer(sample_texts, V), tmp_path / "b")
    assert a == b and len(a) == 64
    for name in ("vocab.json", "merges.txt", "special_tokens.json", "tokenizer.json"):
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()
    assert (tmp_path / "a" / "tokenizer_hash.txt").read_text().strip() == a
    c = save_tokenizer(train_tokenizer(sample_texts[1:], V), tmp_path / "c")
    assert c != a
    loaded, h = load_tokenizer(tmp_path / "a")
    assert h == a
    for text in SAMPLES:
        assert (
            loaded.encode(text, add_special_tokens=False).ids
            == train_tokenizer(sample_texts, V)
            .encode(text, add_special_tokens=False)
            .ids
        )
    assert encode_docs(loaded, [f"{BOS}"])[0].tolist() != [BOS_ID]


def test_load_rejects_tampered_merges(tmp_path, tok):
    save_tokenizer(tok, tmp_path / "t")
    merges = tmp_path / "t" / "merges.txt"
    lines = merges.read_text().splitlines()
    lines[0], lines[1] = lines[1], lines[0]
    merges.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="hash"):
        load_tokenizer(tmp_path / "t")

    save_tokenizer(tok, tmp_path / "u")
    (tmp_path / "u" / "tokenizer_hash.txt").write_text("0" * 64)
    with pytest.raises(ValueError, match="hash"):
        load_tokenizer(tmp_path / "u")


def test_token_byte_lengths_sum_to_utf8_bytes(tok, sample_texts):
    lengths = token_byte_lengths(tok)
    assert lengths.shape == (V,) and lengths.dtype == np.int64
    assert lengths[BOS_ID] == 0 and lengths[EOS_ID] == 0
    assert (lengths[2:] >= 1).all()
    texts = SAMPLES + sample_texts
    for text, seq in zip(texts, encode_docs(tok, texts)):
        assert lengths[seq].sum() == len(text.encode("utf-8"))
