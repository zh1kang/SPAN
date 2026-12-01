"""Train one arm: scripts/train.py --config CONFIG --out OUT_DIR [--set KEY=VALUE ...].

Under torchrun (WORLD_SIZE > 1) this runs DDP. If OUT_DIR holds a checkpoint, the run resumes
from it after the config hash and scorer identity checks, so a requeued job continues.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from span.data import ArrayBlockStream
from span.grouping import QuantileTable
from span.model import Transformer
from span.training.config import SCORE_ARMS, RunConfig, dump_resolved, load_config
from span.training.trainer import CHECKPOINT_NAME, BlockScores, Trainer


def _parse_set(item: str) -> tuple[list[str], object]:
    key, sep, value = item.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"expected KEY=VALUE, got {item!r}")
    return key.split("."), yaml.safe_load(value)


def _overrides(items: list[tuple[list[str], object]]) -> dict:
    out: dict = {}
    for path, value in items:
        node = out
        for part in path[:-1]:
            if part in node and not isinstance(node[part], dict):
                raise ValueError(f"--set {'.'.join(path)} conflicts with another --set")
            node = node.setdefault(part, {})
        node[path[-1]] = value
    return out


def run(cfg: RunConfig, out_dir: Path) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    torch.manual_seed(cfg.seed)
    model = Transformer(cfg.model).to(device)
    stream = ArrayBlockStream(np.load(cfg.data.blocks_path, mmap_mode="r"))
    scores = None
    if cfg.arm in SCORE_ARMS:
        scores = BlockScores(
            array=np.load(cfg.data.scores_path, mmap_mode="r"),
            table=QuantileTable(np.load(cfg.data.quantile_table_path)),
            identity=cfg.data.scorer_identity,
        )
    hist_pool = np.load(cfg.data.hist_pool_path) if cfg.arm == "random_hist" else None

    if (out_dir / CHECKPOINT_NAME).exists():
        trainer = Trainer.resume(cfg, model, stream, out_dir, scores, hist_pool)
    else:
        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            dump_resolved(cfg, out_dir)
        trainer = Trainer(cfg, model, stream, out_dir, scores, hist_pool)
    trainer.train()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", required=True, type=Path, help="YAML or JSON config"
    )
    parser.add_argument("--out", required=True, type=Path, help="run output directory")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        type=_parse_set,
        metavar="KEY=VALUE",
        help="override a config key, for example data.blocks_path=/path/blocks.npy",
    )
    args = parser.parse_args(argv)
    cfg = load_config(args.config, _overrides(args.set))

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    try:
        run(cfg, args.out)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
