"""Tiny synthetic FineWeb-Edu style parquet corpora for data-pipeline tests (no network)."""

import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from span.data import corpus
from span.data.corpus import DataConfig, MinHashConfig, doc_key

PARQUET_SUBDIR = "sample/10BT"


def _make_words(seed: int = 7, n: int = 400) -> list[str]:
    rng = np.random.default_rng(seed)
    letters = np.array(list("abcdefghijklmnopqrstuvwxyz"))
    words = {
        "".join(rng.choice(letters, size=int(rng.integers(2, 9)))) for _ in range(n)
    }
    return sorted(words) + ["é", "naïve", "日本", "😀", "x=1;", "{a}"]


WORDS = _make_words()


def random_text(rng: np.random.Generator, n_words: int) -> str:
    # Zipf-like word frequencies give BPE frequent pairs to merge.
    weights = 1.0 / np.arange(1, len(WORDS) + 1)
    picks = rng.choice(len(WORDS), size=n_words, p=weights / weights.sum())
    parts = []
    for i, w in enumerate(picks):
        parts.append(WORDS[w])
        parts.append("\n" if i % 37 == 36 else (". " if i % 11 == 10 else " "))
    return "".join(parts).rstrip(" ")


def make_docs(
    n: int, seed: int = 0, min_words: int = 8, max_words: int = 160, prefix: str = "d"
) -> list[tuple[str, str]]:
    rng = np.random.default_rng(seed)
    return [
        (
            f"<urn:uuid:{prefix}-{i:06d}>",
            random_text(rng, int(rng.integers(min_words, max_words))),
        )
        for i in range(n)
    ]


def mutate_words(text: str, n_changes: int, seed: int) -> str:
    """Replace n_changes words of text (split on single spaces) with a new word."""
    rng = np.random.default_rng(seed)
    parts = text.split(" ")
    for j in rng.choice(len(parts), size=n_changes, replace=False):
        parts[j] = "zzqx" + str(int(rng.integers(0, 10**6)))
    return " ".join(parts)


def find_id(prefix: str, predicate) -> str:
    """First id f"{prefix}-{i}" whose doc_key satisfies predicate."""
    for i in itertools.count():
        doc_id = f"<urn:uuid:{prefix}-{i}>"
        if predicate(doc_key(doc_id)):
            return doc_id
    raise AssertionError("unreachable")


def write_parquet(path: Path, docs: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "text": pa.array([t for _, t in docs], pa.string()),
            "id": pa.array([d for d, _ in docs], pa.string()),
            "dump": pa.array(["CC-MAIN-TEST"] * len(docs), pa.string()),
        }
    )
    pq.write_table(table, path)


def file_names(n_files: int, stem: str = "000") -> list[str]:
    return [f"{stem}_{i:05d}.parquet" for i in range(n_files)]


def fake_snapshot(docs, n_files: int, stem: str = "000", calls: list | None = None):
    """A snapshot_download stand-in that writes docs into n_files parquet files."""

    def snapshot_download(**kwargs):
        if calls is not None:
            calls.append(kwargs)
        local = Path(kwargs["local_dir"])
        for i, name in enumerate(file_names(n_files, stem)):
            write_parquet(local / PARQUET_SUBDIR / name, docs[i::n_files])
        return str(local)

    return snapshot_download


def fake_download(
    root: Path, docs, n_files: int, monkeypatch, stem: str = "000"
) -> Path:
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", fake_snapshot(docs, n_files, stem)
    )
    return corpus.download_fineweb_edu(root)


def tiny_config(n_files: int = 3, **overrides) -> DataConfig:
    values = {
        "num_files": n_files,
        "reserve_fraction": 0.35,
        "split_tokens": {"scorer": 2500, "calibration": 800, "dev": 300, "test": 300},
        "tokenizer_sample_bytes": 12000,
        "vocab_size": 300,
        "block_size": 16,
        "data_seed": 0,
        "minhash": MinHashConfig(),
        "required_train_tokens": 64,
    }
    values.update(overrides)
    return DataConfig(**values)


def write_config(path: Path, cfg: DataConfig) -> Path:
    path.write_text(json.dumps(cfg.to_json()))
    return path


def tiny_corpus(n: int = 240, seed: int = 0) -> list[tuple[str, str]]:
    """Random docs plus three exact copies of one text and near-duplicates across the band."""
    docs = make_docs(n, seed=seed)
    planted = random_text(np.random.default_rng(seed + 100), 60)
    docs += [(f"<urn:uuid:copy-{i}>", planted) for i in range(3)]
    return docs
