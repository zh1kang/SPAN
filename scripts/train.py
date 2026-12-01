"""Train one arm: scripts/train.py --config CONFIG --out OUT_DIR [--set KEY=VALUE ...].

Runs only inside a Slurm batch job or step (SLURM_JOB_ID and SLURMD_NODENAME set) unless
--allow-local is given. Data comes from the prepared root data.root; every file is checked
against prepare_manifest.json (and the score cache index for score arms) before it is read. Under torchrun (WORLD_SIZE > 1) this runs
DDP. If OUT_DIR holds a checkpoint, the run resumes from it after the config hash check (config
plus data identity), so a requeued job continues. --max-steps N stops after N optimizer steps
of this invocation with status "incomplete" in run_manifest.json.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from span.data.pipeline import (
    check_tokenizer,
    data_identity,
    load_train_scores,
    open_eval_split,
    open_train_stream,
    scorer_cost,
)
from span.evaluation.language_modeling import make_eval_hook
from span.grouping import QuantileTable
from span.model import Transformer
from span.training.config import RunConfig, dump_resolved, load_config, score_signal
from span.training.manifest import (
    git_state,
    hardware,
    login_guard,
    now,
    write_run_manifest,
)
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
        # A later section value (data={...}) would drop the keys set in it before.
        if path[-1] in node and isinstance(node[path[-1]], dict):
            raise ValueError(f"--set {'.'.join(path)} conflicts with another --set")
        node[path[-1]] = value
    return out


def run(
    cfg: RunConfig,
    out_dir: Path,
    *,
    max_steps: int | None,
    eval_batch_size: int | None,
    argv: list[str],
) -> None:
    started = now()
    rank = dist.get_rank() if dist.is_initialized() else 0
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    # Read once, before training: a copy without .git or SPAN_GIT_COMMIT, or a failing
    # nvidia-smi, stops the job here and not at its first checkpoint.
    git = git_state()
    hardware_info = hardware(device)

    # Every data check runs before the output directory is created.
    root = Path(cfg.data.root)
    T = cfg.training.source_block_size
    check_tokenizer(root, cfg.data.bos_id, cfg.model.vocab_size)
    signal = score_signal(cfg)
    stream = open_train_stream(root, cfg.data.stream, T)
    kwargs = {}
    if signal is not None:
        array, levels, index = load_train_scores(root, signal, cfg.data.scorer_identity)
        kwargs["scores"] = BlockScores(
            array=array, table=QuantileTable(levels), identity=index["scorer_hash"]
        )
        kwargs["scorer_cost"] = scorer_cost(index)
    if cfg.arm == "random_hist":
        kwargs["hist_pool"] = np.load(cfg.data.hist_pool_path)
    identity = data_identity(root, cfg.data.stream, signal, cfg.data.hist_pool_path)
    if cfg.training.eval_compute_fractions:
        tokens, byte_lengths = open_eval_split(root, "dev")
        batch_size = eval_batch_size or cfg.training.ntp_blocks_per_microbatch
        kwargs["eval_hook"] = make_eval_hook(tokens, byte_lengths, "dev", batch_size)

    start_step = None  # of this invocation, set once the checkpoint is loaded

    def write_manifest(trainer: Trainer) -> None:
        # After every checkpoint, so a job stopped at its time limit keeps its entry.
        write_run_manifest(
            out_dir,
            cfg=cfg,
            data_identity=identity,
            trainer=trainer,
            status="complete" if trainer.complete else "incomplete",
            argv=argv,
            started=started,
            start_step=start_step,
            git=git,
            hardware_info=hardware_info,
        )

    kwargs["checkpoint_hook"] = write_manifest
    torch.manual_seed(cfg.seed)
    model = Transformer(cfg.model).to(device)
    if (out_dir / CHECKPOINT_NAME).exists():
        trainer = Trainer.resume(
            cfg, model, stream, out_dir, data_identity=identity, **kwargs
        )
    else:
        trainer = Trainer(cfg, model, stream, out_dir, data_identity=identity, **kwargs)
    if rank == 0:
        # Rewritten on resume too: the resolved config names the current data root.
        out_dir.mkdir(parents=True, exist_ok=True)
        dump_resolved(cfg, out_dir)
    start_step = trainer.budget.optimizer_steps
    steps = trainer.train(max_steps=max_steps)
    if rank == 0 and not steps:
        # A run that was already complete takes no step and saves no checkpoint.
        write_manifest(trainer)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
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
        help="override a config key, for example data.root=/path/to/prepared/root",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        help="stop after N optimizer steps of this invocation (status incomplete)",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        help="windows per periodic-eval batch (default ntp_blocks_per_microbatch)",
    )
    parser.add_argument(
        "--allow-local",
        action="store_true",
        help="run outside a Slurm job (development machines only)",
    )
    args = parser.parse_args(argv)
    refusal = login_guard("train.py", "slurm/train.sbatch")
    if refusal and not args.allow_local:
        parser.exit(2, refusal)
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be >= 1")
    cfg = load_config(args.config, _overrides(args.set))

    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    try:
        run(
            cfg,
            args.out,
            max_steps=args.max_steps,
            eval_batch_size=args.eval_batch_size,
            argv=argv,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
