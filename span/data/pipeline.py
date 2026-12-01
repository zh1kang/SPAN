"""Data preparation and score-cache stages under one root (SPAN.md sections 5.2, 7, 10, 12.1).

Every output lives under root:
    raw/fineweb-edu/sample/10BT/*.parquet, raw/dataset_files.json   (download_fineweb_edu)
    data/config.json                    resolved DataConfig and its hash
    data/docs/                          doc ids, keys, content hashes, byte counts, exact-dup mask
    data/tokenizer/                     tokenizer files and the tokenizer sample (sample.json)
    data/tokens/                        tokens of every kept document, corpus order
    data/minhash/pairs.npy              near-duplicate pairs with at least one band document
    data/splits/                        split codes, SplitManifest per split, rows, dedup report
    data/blocks/                        per-split token stores, block files, packed stream,
                                        eval windows, reports
    data/prepare_manifest.json
    scorer/                             scorer, quantile table, score cache (fit_scorer_cache)

Each prepare stage is built in data/<stage>.tmp and renamed into place, with _stage.json listing
the sha256 of each file and the digests of the stages it read. A rerun verifies those hashes and
skips finished stages; a different config in the same root raises.
"""

import hashlib
import json
import os
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from span.data.blocks import (
    SplitTokens,
    eval_windows,
    full_block_index,
    open_blocks,
    shuffled_order,
    window_bytes,
    write_blocks,
    write_packed_stream,
    write_split_tokens,
)
from span.data.corpus import (
    SPLITS,
    DataConfig,
    DedupReport,
    assign_splits,
    content_hash,
    doc_key,
    exact_duplicates,
    iter_documents,
    minhash_signatures,
    near_duplicate_pairs,
    near_removed_counts,
    raw_dir,
    reserve_bound,
    split_code,
)
from span.data.manifests import (
    DocManifest,
    SplitManifest,
    check_all_disjoint,
    sha256_file,
)
from span.data.tokenizer import (
    BOS_ID,
    EOS_ID,
    encode_docs,
    load_tokenizer,
    save_tokenizer,
    token_byte_lengths,
    train_tokenizer,
)

BLOCK_SPLITS = ("train", "calibration", "dev", "test")
EVAL_SPLITS = ("dev", "test")
EOS_PACKING_NOTE = (
    "Faithful TST packs documents with EOS separators; this is an assumption, not a published "
    "TST detail (SPAN.md 6.1)."
)

_ENCODE_BATCH = 4096
_MINHASH_CHUNK = 8192
_STAGE_FILE = "_stage.json"
_UNSTABLE_KEYS = ("created", "root")


def data_dir(root: str | os.PathLike) -> Path:
    return Path(root).resolve() / "data"


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _file_hashes(directory: Path) -> dict[str, str]:
    return {
        p.relative_to(directory).as_posix(): sha256_file(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.name != _STAGE_FILE
    }


def _run_stage(
    data: Path, name: str, inputs: dict, build: Callable[[Path], None]
) -> dict:
    final = data / name
    if final.exists():
        record = json.loads((final / _STAGE_FILE).read_text())
        if record["inputs"] != inputs:
            raise ValueError(f"stage {name}: its inputs changed since it was built")
        if _file_hashes(final) != record["files"]:
            raise ValueError(f"stage {name}: files do not match their recorded sha256")
        return record
    tmp = data / f"{name}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)  # partial output of an interrupted run
    tmp.mkdir()
    build(tmp)
    record = {"stage": name, "inputs": inputs, "files": _file_hashes(tmp)}
    _write_json(tmp / _STAGE_FILE, record)
    os.replace(tmp, final)
    return record


def _check_config(data: Path, cfg: DataConfig) -> bool:
    """Raise if data holds another config; return whether data/config.json exists."""
    path = data / "config.json"
    if not path.exists():
        return False
    stored = json.loads(path.read_text())["config_hash"]
    if stored != cfg.config_hash():
        raise ValueError(
            f"{data} was prepared with config hash {stored}; this config has hash "
            f"{cfg.config_hash()}. Use a new root."
        )
    return True


def _dataset_files(root: Path, cfg: DataConfig) -> tuple[Path, list[dict]]:
    record = json.loads((raw_dir(root) / "dataset_files.json").read_text())
    if record["revision"] != cfg.revision:
        raise ValueError(
            f"downloaded revision {record['revision']} != config {cfg.revision}"
        )
    files = sorted(record["files"], key=lambda f: f["name"])
    if len(files) < cfg.num_files:
        raise ValueError(
            f"config needs {cfg.num_files} files, {len(files)} are recorded"
        )
    files = files[: cfg.num_files]
    local = raw_dir(root) / "fineweb-edu"
    for f in files:
        if sha256_file(local / f["name"]) != f["sha256"]:
            raise ValueError(f"{f['name']}: sha256 does not match dataset_files.json")
    return local, files


class _Docs:
    """The docs stage table: every document in corpus order."""

    def __init__(self, directory: Path):
        table = pq.read_table(directory / "docs.parquet")
        self.ids = table.column("doc_id").to_pylist()
        self.hashes = table.column("content_hash").to_pylist()
        self.keys = table.column("key").to_numpy()
        self.utf8_bytes = table.column("utf8_bytes").to_numpy()
        self.kept = table.column("kept").to_numpy(zero_copy_only=False)
        self.exact = json.loads((directory / "exact.json").read_text())


def prepare(root: str | os.PathLike, cfg: DataConfig) -> dict:
    """Run every prepare stage under root and return the prepare manifest.

    The manifest records the capacity check; the caller decides how to fail on it.
    """
    root = Path(root).resolve()
    data = data_dir(root)
    data.mkdir(parents=True, exist_ok=True)
    locked = _check_config(data, cfg)
    local, files = _dataset_files(root, cfg)
    if not locked:  # lock the root to this config only once its inputs verify
        _write_json(
            data / "config.json",
            {"config": cfg.to_json(), "config_hash": cfg.config_hash()},
        )
    names = [f["name"] for f in files]
    bound = reserve_bound(cfg.reserve_fraction)
    inputs = {"config": cfg.config_hash(), "dataset_files": _digest(files)}
    stages = {}

    def run(name, build):
        record = _run_stage(data, name, dict(inputs), build)
        stages[name] = record
        inputs[name] = _digest(record)
        return data / name

    def build_docs(out: Path) -> None:
        ids, hashes, keys, nbytes = [], [], [], []
        for doc in iter_documents(local, names):
            ids.append(doc.doc_id)
            hashes.append(content_hash(doc.text))
            keys.append(doc_key(doc.doc_id))
            nbytes.append(len(doc.text.encode("utf-8")))
        keys = np.array(keys, dtype=np.uint64)
        if len(np.unique(keys)) != len(keys):
            raise ValueError("two doc ids share a doc_key")
        kept, groups = exact_duplicates(keys, hashes)
        table = pa.table(
            {
                "doc_id": pa.array(ids, pa.string()),
                "content_hash": pa.array(hashes, pa.string()),
                "key": pa.array(keys, pa.uint64()),
                "utf8_bytes": pa.array(nbytes, pa.int64()),
                "kept": pa.array(kept, pa.bool_()),
            }
        )
        pq.write_table(table, out / "docs.parquet")
        exact = {"exact_groups": groups, "exact_removed": int((~kept).sum())}
        (out / "exact.json").write_text(json.dumps(exact, sort_keys=True) + "\n")

    docs = _Docs(run("docs", build_docs))

    def build_tokenizer(out: Path) -> None:
        candidates = np.flatnonzero(docs.kept & (docs.keys >= np.uint64(bound)))
        candidates = candidates[np.argsort(docs.keys[candidates], kind="stable")]
        cumulative = np.cumsum(docs.utf8_bytes[candidates])
        take = min(
            len(candidates),
            int(np.searchsorted(cumulative, cfg.tokenizer_sample_bytes)) + 1,
        )
        sample = candidates[:take]
        position = {int(i): p for p, i in enumerate(sample)}
        texts = [""] * len(sample)
        for i, doc in enumerate(iter_documents(local, names)):
            if i in position:
                texts[position[i]] = doc.text
        save_tokenizer(train_tokenizer(texts, cfg.vocab_size), out)
        record = {
            "doc_ids": [docs.ids[i] for i in sample],
            "doc_index": sample.tolist(),
            "utf8_bytes": int(docs.utf8_bytes[sample].sum()),
        }
        (out / "sample.json").write_text(json.dumps(record) + "\n")

    tokenizer_dir = run("tokenizer", build_tokenizer)
    tok, tok_hash = load_tokenizer(tokenizer_dir)
    byte_lengths = token_byte_lengths(tok)

    def build_tokens(out: Path) -> None:
        kept_index = np.flatnonzero(docs.kept)

        def sequences():
            texts = []

            def flush():
                for text, seq in zip(texts, encode_docs(tok, texts)):
                    if byte_lengths[seq].sum() != len(text.encode("utf-8")):
                        raise ValueError(
                            "token byte lengths do not sum to the UTF-8 length"
                        )
                    yield seq
                texts.clear()

            for i, doc in enumerate(iter_documents(local, names)):
                if docs.kept[i]:
                    texts.append(doc.text)
                    if len(texts) == _ENCODE_BATCH:
                        yield from flush()
            yield from flush()

        write_split_tokens(out, sequences(), docs.utf8_bytes[kept_index])
        np.save(out / "doc_index.npy", kept_index.astype(np.int64))

    tokens_dir = run("tokens", build_tokens)
    store = SplitTokens.open(tokens_dir)
    doc_index = np.load(tokens_dir / "doc_index.npy")
    keys = docs.keys[doc_index]

    def signatures(rows: np.ndarray) -> np.ndarray:
        return minhash_signatures([store.doc(r) for r in rows], cfg.minhash)

    def build_minhash(out: Path) -> None:
        band = np.flatnonzero(keys < np.uint64(bound))
        band_seqs = [store.doc(r) for r in band]
        index_sigs = np.concatenate(
            [np.zeros((0, cfg.minhash.num_perm), dtype=np.uint32)]
            + [
                signatures(band[c0 : c0 + _MINHASH_CHUNK])
                for c0 in range(0, len(band), _MINHASH_CHUNK)
            ]
        )
        found = [np.zeros((0, 2), dtype=np.int64)]
        for c0 in range(0, store.num_docs, _MINHASH_CHUNK):
            rows = np.arange(c0, min(store.num_docs, c0 + _MINHASH_CHUNK))
            pairs = near_duplicate_pairs(
                [store.doc(r) for r in rows],
                signatures(rows),
                band_seqs,
                index_sigs,
                cfg.minhash,
            )
            a, b = rows[pairs[:, 0]], band[pairs[:, 1]]
            keep = a != b
            found.append(
                np.stack([np.minimum(a, b)[keep], np.maximum(a, b)[keep]], axis=1)
            )
        np.save(out / "pairs.npy", np.unique(np.concatenate(found), axis=0))

    minhash_dir = run("minhash", build_minhash)
    pairs = np.load(minhash_dir / "pairs.npy")

    def build_splits(out: Path) -> None:
        codes = assign_splits(keys, store.lengths, pairs, cfg)
        np.save(out / "codes.npy", codes)
        manifests = {}
        for split in SPLITS:
            rows = np.flatnonzero(codes == split_code(split))
            rows = rows[np.argsort(keys[rows], kind="stable")]
            np.save(out / f"{split}_rows.npy", rows.astype(np.int64))
            ids = doc_index[rows]
            manifests[split] = SplitManifest(
                split,
                DocManifest([docs.ids[i] for i in ids], [docs.hashes[i] for i in ids]),
                store.lengths[rows].tolist(),
                store.doc_bytes[rows].tolist(),
            )
            manifests[split].save_json(out / f"{split}.json")
        check_all_disjoint(manifests)
        sample = json.loads((tokenizer_dir / "sample.json").read_text())["doc_index"]
        sample_rows = np.searchsorted(doc_index, np.asarray(sample, dtype=np.int64))
        report = DedupReport(
            exact_groups=docs.exact["exact_groups"],
            exact_removed=docs.exact["exact_removed"],
            near_pairs=len(pairs),
            near_removed=near_removed_counts(codes),
            tokenizer_sample_removed=int((codes[sample_rows] < 0).sum()),
        )
        (out / "dedup_report.json").write_text(
            json.dumps(report.to_json(), sort_keys=True)
        )

    splits_dir = run("splits", build_splits)
    T = cfg.block_size

    def build_blocks(out: Path) -> None:
        reports = {"block_reports": {}, "eval": {}}
        for split in SPLITS:
            rows = np.load(splits_dir / f"{split}_rows.npy")
            write_split_tokens(
                out / split, (store.doc(r) for r in rows), store.doc_bytes[rows]
            )
            tokens = SplitTokens.open(out / split)
            index, block_report = full_block_index(tokens.offsets, T)
            reports["block_reports"][split] = block_report.to_json()
            if split in BLOCK_SPLITS:
                order = (
                    shuffled_order(len(index), cfg.data_seed)
                    if split == "train"
                    else np.arange(len(index))
                )
                write_blocks(out / f"{split}_blocks.npy", tokens, index, order, T)
            if split == "train":
                write_packed_stream(
                    out / "train_packed.npy", tokens, np.arange(tokens.num_docs), EOS_ID
                )
                packed = int(tokens.lengths.sum()) + tokens.num_docs
                reports["packed"] = {
                    "tokens": packed,
                    "docs": tokens.num_docs,
                    "windows": {str(w): packed // w for w in (4 * T, T)},
                    "tail_tokens": {str(w): packed % w for w in (4 * T, T)},
                    "eos_packing_assumption": EOS_PACKING_NOTE,
                }
            if split in EVAL_SPLITS:
                windows = eval_windows(tokens.offsets, T)
                wbytes = window_bytes(tokens, windows, byte_lengths)
                per_doc = np.bincount(
                    windows[:, 0], weights=wbytes, minlength=tokens.num_docs
                )
                if not np.array_equal(per_doc.astype(np.int64), tokens.doc_bytes):
                    raise AssertionError(
                        f"{split} window bytes do not match document bytes"
                    )
                np.save(out / f"{split}_windows.npy", windows)
                np.save(out / f"{split}_window_bytes.npy", wbytes)
                reports["eval"][split] = {
                    "windows": len(windows),
                    "tokens": int(windows[:, 2].sum()),
                    "utf8_bytes": int(wbytes.sum()),
                    "max_len": T,
                }
        (out / "reports.json").write_text(json.dumps(reports, sort_keys=True) + "\n")

    blocks_dir = run("blocks", build_blocks)
    reports = json.loads((blocks_dir / "reports.json").read_text())
    manifests = {s: SplitManifest.load_json(splits_dir / f"{s}.json") for s in SPLITS}
    check_all_disjoint(manifests)
    sample = json.loads((tokenizer_dir / "sample.json").read_text())
    train_block_tokens = reports["block_reports"]["train"]["block_tokens"]
    manifest = {
        "config": cfg.to_json(),
        "config_hash": cfg.config_hash(),
        "revision": cfg.revision,
        "dataset_files": files,
        "tokenizer_hash": tok_hash,
        "tokenizer_sample": {
            "docs": len(sample["doc_ids"]),
            "utf8_bytes": sample["utf8_bytes"],
        },
        "stages": {name: _digest(record) for name, record in stages.items()},
        "files": {
            f"data/{name}/{rel}": digest
            for name, record in stages.items()
            for rel, digest in record["files"].items()
        },
        "splits": {
            split: {
                "docs": len(manifests[split]),
                "tokens": manifests[split].total_tokens,
                "utf8_bytes": sum(manifests[split].utf8_bytes),
                "manifest_digest": manifests[split].digest(),
                "block_report": reports["block_reports"][split],
                "blocks_file": f"data/blocks/{split}_blocks.npy"
                if split in BLOCK_SPLITS
                else None,
            }
            for split in SPLITS
        },
        "packed": reports["packed"] | {"file": "data/blocks/train_packed.npy"},
        "eval": reports["eval"],
        "dedup": json.loads((splits_dir / "dedup_report.json").read_text()),
        "capacity": {
            "required_train_tokens": cfg.required_train_tokens,
            "train_block_tokens": train_block_tokens,
            "pass": train_block_tokens >= cfg.required_train_tokens,
            "packed_tokens": reports["packed"]["tokens"],
        },
    }
    path = data / "prepare_manifest.json"
    if path.exists():
        stored = json.loads(path.read_text())
        if {k: v for k, v in stored.items() if k not in _UNSTABLE_KEYS} != manifest:
            raise ValueError(f"{path} does not match the verified stages")
        return stored
    manifest["created"] = datetime.now(UTC).isoformat()
    manifest["root"] = str(root)
    _write_json(path, manifest)
    return manifest


def _verified(root: Path, manifest: dict, rel: str) -> Path:
    path = root / rel
    if sha256_file(path) != manifest["files"][rel]:
        raise ValueError(f"{rel}: sha256 does not match prepare_manifest.json")
    return path


def fit_scorer_cache(
    root: str | os.PathLike, num_blocks: int | None = None, shard_blocks: int = 65536
) -> dict:
    """Fit the scorer and its calibration, then cache raw scores of the first train-block rows.

    The scorer is fit on scorer-split documents, with the train, calibration, dev, and test
    manifests as exclude; the normalizer and the partition quantile table are fit on calibration
    blocks. The quantile table uses entropy after a float16 round trip, the precision the score
    cache gives the trainer. The scorer does not depend on train documents, except through the
    tokenizer: a change to a tokenizer-sample document can change the vocabulary and so the
    scorer. Wall time and token counts are recorded as scorer cost, outside the training compute
    counter.
    """
    # span.grouping imports torch; prepare does not need it.
    from span.grouping import scores
    from span.grouping.partition import QuantileTable

    root = Path(root).resolve()
    data = data_dir(root)
    manifest = json.loads((data / "prepare_manifest.json").read_text())
    tok, tok_hash = load_tokenizer(data / "tokenizer")
    if tok_hash != manifest["tokenizer_hash"]:
        raise ValueError("tokenizer hash does not match prepare_manifest.json")
    manifests = {}
    for split in SPLITS:
        manifests[split] = SplitManifest.load_json(
            _verified(root, manifest, f"data/splits/{split}.json")
        )
    for name in ("tokens.u16", "offsets.i64", "doc_bytes.i64"):
        _verified(root, manifest, f"data/blocks/scorer/{name}")
    scorer_tokens = SplitTokens.open(data / "blocks" / "scorer")
    calibration = np.asarray(
        open_blocks(_verified(root, manifest, "data/blocks/calibration_blocks.npy"))
    )
    train_rel = "data/blocks/train_blocks.npy"
    train = open_blocks(_verified(root, manifest, train_rel))
    if len(calibration) == 0:
        raise ValueError("calibration split has no full blocks")
    n = len(train) if num_blocks is None else num_blocks
    if not 1 <= n <= len(train) or shard_blocks < 1:
        raise ValueError(
            f"num_blocks must be in [1, {len(train)}] and shard_blocks >= 1"
        )

    out = root / "scorer"
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it or use a new root")
    tmp = root / "scorer.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)  # partial output of an interrupted run
    (tmp / "score_cache").mkdir(parents=True)

    start = time.perf_counter()
    scorer = scores.fit_scorer(
        [np.asarray(scorer_tokens.doc(i)) for i in range(scorer_tokens.num_docs)],
        manifests["scorer"].docs,
        vocab_size=tok.get_vocab_size(),
        bos_id=BOS_ID,
        tokenizer_hash=tok_hash,
        exclude=[manifests[s].docs for s in ("train", "calibration", "dev", "test")],
    )
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    calibration_scores = scores.score_blocks(scorer, calibration)
    calibration_seconds = time.perf_counter() - start
    scorer = scores.fit_normalizer(
        scorer, calibration_scores, manifests["calibration"].docs
    )
    table = QuantileTable.fit(
        calibration_scores.entropy.astype(np.float16).astype(np.float64)
    )
    scores.save_scorer(tmp / "scorer.npz", scorer)
    np.save(tmp / "quantile_table.npy", table.levels)

    shards, train_seconds = [], 0.0
    for k, a in enumerate(range(0, n, shard_blocks)):
        b = min(n, a + shard_blocks)
        blocks = np.asarray(train[a:b])
        start = time.perf_counter()
        shard_scores = scores.score_blocks(scorer, blocks)
        train_seconds += time.perf_counter() - start
        name = f"shard_{k:05d}.npz"
        scores.save_score_cache(
            tmp / "score_cache" / name,
            shard_scores,
            scorer_hash=scorer.scorer_hash,
            blocks=blocks,
        )
        shards.append(
            {
                "rows": [a, b],
                "file": name,
                "sha256": sha256_file(tmp / "score_cache" / name),
                "blocks_digest": scores.blocks_digest(blocks),
            }
        )
    T = train.shape[1]
    index = {
        "scorer_hash": scorer.scorer_hash,
        "normalizer_hash": scorer.normalizer_hash,
        "scorer_file_sha256": sha256_file(tmp / "scorer.npz"),
        "tokenizer_hash": tok_hash,
        "train_blocks_file": train_rel,
        "train_blocks_sha256": manifest["files"][train_rel],
        "quantile_table_sha256": sha256_file(tmp / "quantile_table.npy"),
        "quantile_table": {"signal": "entropy", "float16_round_trip": True},
        "num_blocks": n,
        "shard_blocks": shard_blocks,
        "shards": shards,
        "scorer_cost": {
            "fit_tokens": scorer.fit_token_count,
            "fit_seconds": fit_seconds,
            "calibration_scored_tokens": int(calibration.size),
            "calibration_seconds": calibration_seconds,
            "train_scored_tokens": n * T,
            "train_seconds": train_seconds,
        },
    }
    _write_json(tmp / "score_cache" / "index.json", index)
    os.replace(tmp, out)
    return index
