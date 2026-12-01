"""Data package. Names load lazily, so importing the stream API does not import pyarrow or
tokenizers (training code imports span.data through span.grouping.scores)."""

import importlib

_EXPORTS = {
    "span.data.blocks": (
        "ArrayBlockStream",
        "BlockIterator",
        "BlockReport",
        "BlockStream",
        "PackedIterator",
        "SplitTokens",
        "StreamExhaustedError",
        "eval_windows",
        "full_block_index",
        "open_blocks",
        "open_packed_stream",
        "open_train_stream",
        "scorer_cost",
        "window_bytes",
    ),
    "span.data.corpus": (
        "SPLITS",
        "DataConfig",
        "DedupReport",
        "MinHashConfig",
        "configure_root_env",
    ),
    "span.data.manifests": (
        "DocManifest",
        "SplitManifest",
        "check_all_disjoint",
        "check_disjoint",
        "sha256_file",
    ),
    "span.data.tokenizer": ("BOS_ID", "EOS_ID", "load_tokenizer"),
    "span.data.pipeline": (
        "check_tokenizer",
        "data_identity",
        "load_train_scores",
        "open_eval_split",
        "open_train_stream",
        "scorer_cost",
    ),
}
_MODULE_OF = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = [
    "BOS_ID",
    "EOS_ID",
    "SPLITS",
    "ArrayBlockStream",
    "BlockIterator",
    "BlockReport",
    "BlockStream",
    "DataConfig",
    "DedupReport",
    "DocManifest",
    "MinHashConfig",
    "PackedIterator",
    "SplitManifest",
    "SplitTokens",
    "StreamExhaustedError",
    "check_all_disjoint",
    "check_disjoint",
    "check_tokenizer",
    "configure_root_env",
    "data_identity",
    "eval_windows",
    "full_block_index",
    "load_tokenizer",
    "load_train_scores",
    "open_blocks",
    "open_eval_split",
    "open_packed_stream",
    "open_train_stream",
    "scorer_cost",
    "sha256_file",
    "window_bytes",
]


def __getattr__(name: str):
    module = _MODULE_OF.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
