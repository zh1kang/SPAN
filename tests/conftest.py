"""Tiny trainer setups shared by the budget, resolution, trainer, and checkpoint tests."""

import copy
import json

import data_fixtures
import numpy as np
import pytest
import torch

from span.data import ArrayBlockStream
from span.data.tokenizer import BOS_ID
from span.grouping import QuantileTable, random_exact_partition
from span.model import Transformer
from span.training.config import ARMS, SCORE_ARMS, config_from_dict
from span.training.trainer import BlockScores, Trainer

V = 64
T = 16
BOS = 1
N_BLOCKS = 512
GROUPED_ARMS = tuple(arm for arm in ARMS if arm != "ntp")
MAIN_ARMS = (
    "ntp",
    "tst",
    "random_exact",
    "random_hist",
    "span_shuffled",
    "span_entropy",
)

TINY_MODEL = {
    "vocab_size": V,
    "n_layers": 2,
    "d_model": 32,
    "n_heads": 4,
    "d_ff": 64,
    "max_context": T,
}
POLICY = {
    "span_entropy": "causal_ngram_entropy",
    "span_shuffled": "causal_ngram_entropy",
    "span_surprise": "lagged_surprise",
    "span_repetition": "prefix_repetition",
}


def merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def config_dict(arm: str = "tst", **sections) -> dict:
    """A valid tiny run config as a plain dict; sections are merged over the defaults below."""
    base = {
        "arm": arm,
        "seed": 0,
        "model": dict(TINY_MODEL),
        "training": {
            "source_block_size": T,
            "ntp_blocks_per_update": 2,
            "ntp_blocks_per_microbatch": 1,
            # 10 NTP updates of 2 blocks each.
            "reference_source_tokens": 10 * 2 * T,
            "precision": "fp32",
            "peak_lr": 3e-3,
            "warmup_compute_fraction": 0.0,
            "checkpoint_interval_steps": 1000,
        },
        "span": {
            "mean_group_size": 4,
            "max_group_size": 8,
            "grouped_compute_fraction": 0.0 if arm == "ntp" else 0.5,
            "boundary_policy": POLICY.get(arm, "causal_ngram_entropy"),
        },
        "data": {
            "root": "root",
            "bos_id": BOS,
            "stream": "blocks",
            "scorer_identity": "synthetic-scorer-v1",
            "hist_pool_path": "pool.npy",
        },
    }
    return merge(base, sections)


def tiny_config(arm: str = "tst", **sections):
    return config_from_dict(config_dict(arm, **sections))


def block_tokens(n: int = N_BLOCKS, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(2, V, size=(n, T), dtype=np.int64)


def synthetic_scores(n: int = N_BLOCKS, identity: str = "synthetic-scorer-v1"):
    array = np.random.default_rng(1).random((n, T))
    calibration = np.random.default_rng(2).random((64, T))
    table = QuantileTable.fit(calibration, num_levels=257)
    return BlockScores(array=array, table=table, identity=identity)


def hist_pool(K: int = T // 4, smax: int = 8) -> np.ndarray:
    return random_exact_partition(
        T, K, smax, seed=123, block_indices=np.arange(32)
    ).lengths


def tiny_model(cfg, seed: int = 0, cls=Transformer):
    torch.manual_seed(seed)
    return cls(cfg.model)


def arm_inputs(arm: str, n: int = N_BLOCKS) -> dict:
    return {
        "scores": synthetic_scores(n) if arm in SCORE_ARMS else None,
        "hist_pool": hist_pool() if arm == "random_hist" else None,
    }


def make_trainer(
    cfg,
    out_dir,
    *,
    stream=None,
    model=None,
    model_seed: int = 0,
    n_blocks: int = N_BLOCKS,
    **kwargs,
):
    stream = stream if stream is not None else ArrayBlockStream(block_tokens(n_blocks))
    model = model if model is not None else tiny_model(cfg, model_seed)
    inputs = arm_inputs(cfg.arm, max(n_blocks, N_BLOCKS))
    inputs.update(kwargs)
    return Trainer(cfg, model, stream, out_dir, **inputs)


class RepeatingStream:
    """Test-only stream that cycles over a few blocks; the library stream never repeats."""

    def __init__(self, tokens: np.ndarray):
        self.tokens = np.asarray(tokens, dtype=np.int64)
        self.T = self.tokens.shape[1]
        self.cursor = 0

    def next_blocks(self, n: int):
        indices = (self.cursor + np.arange(n)) % len(self.tokens)
        self.cursor += n
        return indices.astype(np.int64), self.tokens[indices]

    def state_dict(self):
        return {"cursor": self.cursor}

    def load_state_dict(self, state):
        self.cursor = int(state["cursor"])


@pytest.fixture(scope="session")
def scored_root(tmp_path_factory):
    """Tiny prepared root with a scorer and a score cache in 7-row shards. Read-only: copy it
    before changing any file."""
    from span.data.pipeline import fit_scorer_cache, prepare

    root = tmp_path_factory.mktemp("scored") / "root"
    with pytest.MonkeyPatch.context() as mp:
        data_fixtures.fake_download(root, data_fixtures.tiny_corpus(), 3, mp)
    manifest = prepare(root, data_fixtures.tiny_config())
    assert manifest["capacity"]["pass"]
    fit_scorer_cache(root, shard_blocks=7)
    return root


def root_config_dict(root, arm: str = "ntp", **sections) -> dict:
    """A tiny run config for the prepared root of data_fixtures.tiny_config."""
    data_cfg = data_fixtures.tiny_config()
    scorer_identity = None
    if arm in SCORE_ARMS:
        index = root / "scorer" / "score_cache" / "index.json"
        scorer_identity = json.loads(index.read_text())["scorer_hash"]
    raw = config_dict(
        arm,
        data={
            "root": str(root),
            "bos_id": BOS_ID,
            "stream": "blocks",
            "scorer_identity": scorer_identity,
            "hist_pool_path": None,
        },
    )
    raw["model"].update(vocab_size=data_cfg.vocab_size, max_context=data_cfg.block_size)
    raw["training"]["source_block_size"] = data_cfg.block_size
    return merge(raw, sections)
