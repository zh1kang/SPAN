"""Measure training-step throughput per arm and microbatch size (SPAN.md section 10).

    throughput.py --config C [--config C ...] --root DATA_ROOT [--set KEY=VALUE ...]
        --microbatches M [M ...] [--warmup 2] [--repeats 5] --out JSON [--allow-local]

For each config and each M (which must divide training.ntp_blocks_per_update), a fresh Trainer
with ntp_blocks_per_microbatch = M reads the real train stream (and score cache for score
arms) of DATA_ROOT and runs warmup untimed steps, then repeats steps timed with synchronized
timers. NTP steps run in the singleton phase and grouped arms in the grouped phase (a step in
another phase is an error). Trainer files go to a temporary folder under $TMPDIR. An M that
runs out of CUDA memory is recorded with status "oom". Every value in JSON is measured:
tokens/s and positions/s are the update counters divided by the mean step time.
Runs only inside a Slurm job (slurm/throughput.sbatch) unless --allow-local is given.
"""

import argparse
import dataclasses
import gc
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from span.data.pipeline import (
    check_tokenizer,
    data_identity,
    load_train_scores,
    open_train_stream,
)
from span.evaluation import timing
from span.grouping import QuantileTable
from span.model import Transformer
from span.training.config import (
    config_hash,
    load_config,
    overrides_from_items,
    parse_set_item,
    score_signal,
)
from span.training.manifest import hardware, login_guard, write_json_atomic
from span.training.trainer import BlockScores, Trainer


def _set_item(text: str):
    try:
        path, value = parse_set_item(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    if path[0] == "data" and (len(path) == 1 or path[1] == "root"):
        raise argparse.ArgumentTypeError(f"{text}: data.root comes from --root")
    return path, value


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {text}")
    return value


def _trainer_inputs(cfg, root: Path) -> dict:
    """Stream, scores, and data identity as scripts/train.py builds them."""
    signal = score_signal(cfg)
    kwargs = {
        "stream": open_train_stream(
            root, cfg.data.stream, cfg.training.source_block_size
        )
    }
    if signal is not None:
        array, levels, index = load_train_scores(root, signal, cfg.data.scorer_identity)
        kwargs["scores"] = BlockScores(
            array=array, table=QuantileTable(levels), identity=index["scorer_hash"]
        )
    if cfg.arm == "random_hist":
        kwargs["hist_pool"] = np.load(cfg.data.hist_pool_path)
    kwargs["data_identity"] = data_identity(
        root, cfg.data.stream, signal, cfg.data.hist_pool_path
    )
    return kwargs


def _timed_steps(cfg, root: Path, device, warmup: int, repeats: int):
    """(timing.benchmark stats, StepMetrics of every step) of a fresh Trainer whose files go
    to a temporary folder; the model and optimizer are freed on return or on an error."""
    steps = []
    with tempfile.TemporaryDirectory(prefix="span-throughput-") as out_dir:
        inputs = _trainer_inputs(cfg, root)
        stream = inputs.pop("stream")
        torch.manual_seed(cfg.seed)
        model = Transformer(cfg.model).to(device)
        trainer = Trainer(cfg, model, stream, out_dir, **inputs)
        stats = timing.benchmark(
            lambda: steps.append(trainer.step()), device, warmup=warmup, repeats=repeats
        )
    return stats, steps


def measure(
    cfg, root: Path, microbatch: int, device, warmup: int, repeats: int
) -> dict:
    """One (arm, M) measurement with a fresh model, optimizer, and stream."""
    training = dataclasses.replace(cfg.training, ntp_blocks_per_microbatch=microbatch)
    cfg = dataclasses.replace(cfg, training=training)
    expected = "singleton" if cfg.arm == "ntp" else "grouped"
    row = {"arm": cfg.arm, "microbatch": microbatch, "phase": expected}
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    oom = False
    try:
        stats, steps = _timed_steps(cfg, root, device, warmup, repeats)
    except torch.cuda.OutOfMemoryError:
        oom = True
    if oom:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return row | {
            "status": "oom",
            "step_seconds": None,
            "update_source_tokens": None,
            "update_executed_positions": None,
            "source_tokens_per_s": None,
            "executed_positions_per_s": None,
            "peak_memory_allocated": None,
            "peak_memory_reserved": None,
        }
    phases = {s.phase for s in steps}
    if phases != {expected}:
        raise RuntimeError(
            f"arm {cfg.arm}: steps ran in phases {sorted(phases)}, need {expected}"
        )
    timed = steps[-1]
    mean = stats["mean"]
    cuda = device.type == "cuda"
    return row | {
        "status": "ok",
        "step_seconds": {k: stats[k] for k in ("mean", "std", "min", "times")},
        "update_source_tokens": timed.update_source_tokens,
        "update_executed_positions": timed.update_executed_positions,
        "source_tokens_per_s": timed.update_source_tokens / mean,
        "executed_positions_per_s": timed.update_executed_positions / mean,
        "peak_memory_allocated": torch.cuda.max_memory_allocated(device)
        if cuda
        else None,
        "peak_memory_reserved": torch.cuda.max_memory_reserved(device)
        if cuda
        else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", action="append", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path, help="prepared data root")
    parser.add_argument(
        "--set", action="append", default=[], type=_set_item, metavar="KEY=VALUE"
    )
    parser.add_argument("--microbatches", nargs="+", type=_positive, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=_positive, default=5)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--allow-local", action="store_true")
    args = parser.parse_args(argv)
    refusal = login_guard("throughput.py", "slurm/throughput.sbatch")
    if refusal and not args.allow_local:
        parser.exit(2, refusal)
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    root = args.root.resolve()
    items = [parse_set_item(f"data.root={root}"), *args.set]
    configs = []
    for path in args.config:
        try:
            cfg = load_config(path, overrides_from_items(items))
        except ValueError as error:
            parser.error(f"{path}: {error}")
        blocks = cfg.training.ntp_blocks_per_update
        bad = [m for m in args.microbatches if blocks % m]
        if bad:
            parser.error(
                f"{path}: --microbatches {bad} do not divide ntp_blocks_per_update={blocks}"
            )
        if any(cfg.arm == other.arm for other in configs):
            parser.error(f"{path}: arm {cfg.arm} is given twice")
        configs.append(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = hardware(device)
    results, hashes = [], {}
    for cfg in configs:
        check_tokenizer(root, cfg.data.bos_id, cfg.model.vocab_size)
        signal = score_signal(cfg)
        hashes[cfg.arm] = config_hash(
            cfg, data_identity(root, cfg.data.stream, signal, cfg.data.hist_pool_path)
        )
        for m in sorted(set(args.microbatches)):
            row = measure(cfg, root, m, device, args.warmup, args.repeats)
            results.append(row)
            print(
                f"{cfg.arm} M={m}: {row['status']} "
                f"source_tokens_per_s={row['source_tokens_per_s']}"
            )
    largest = {}
    for cfg in configs:
        fitting = [
            r["microbatch"]
            for r in results
            if r["arm"] == cfg.arm and r["status"] == "ok"
        ]
        largest[cfg.arm] = max(fitting) if fitting else None
    sizes = list(largest.values())
    report = {
        "device": str(device),
        "gpu_name": info["gpu_name"],
        "driver": info["gpu_driver"],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "config_hashes": hashes,
        "blocks_per_update": {c.arm: c.training.ntp_blocks_per_update for c in configs},
        "results": results,
        "largest_fitting": largest,
        "recommended_ntp_blocks_per_microbatch": None if None in sizes else min(sizes),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.out, report)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
