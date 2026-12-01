"""Evaluate a run's checkpoint: scripts/evaluate.py --run RUN_DIR --split {dev,test}.

Ordinary next-token evaluation of both streams (filtered blocks and the unfiltered stream) with
document-bootstrap CIs, for every arm. Reads RUN_DIR/config.resolved.json for the data root,
checks the checkpoint's config hash against the config and the data identity, writes
RUN_DIR/eval_<split>.json atomically, and records it in RUN_DIR/run_manifest.json. Runs only
inside a Slurm batch job or step (SLURM_JOB_ID and SLURMD_NODENAME set) unless --allow-local
is given.
"""

import argparse
import os
import sys
from pathlib import Path

import torch

from span.data.manifests import sha256_file
from span.data.pipeline import check_tokenizer, data_identity
from span.evaluation.language_modeling import evaluate_split
from span.model import Transformer
from span.training.config import (
    RESOLVED_NAME,
    config_hash,
    load_config,
    score_signal,
)
from span.training.manifest import (
    add_split_eval,
    login_guard,
    now,
    write_json_atomic,
)
from span.training.trainer import CHECKPOINT_NAME

SPLITS = ("dev", "test")


def evaluate_run(run: Path, split: str, batch_size: int | None) -> dict:
    cfg = load_config(run / RESOLVED_NAME)
    root = Path(cfg.data.root)
    check_tokenizer(root, cfg.data.bos_id, cfg.model.vocab_size)
    identity = data_identity(
        root, cfg.data.stream, score_signal(cfg), cfg.data.hist_pool_path
    )
    path = run / CHECKPOINT_NAME
    checkpoint_sha256 = sha256_file(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = config_hash(cfg, identity)
    if state["config_hash"] != expected:
        raise ValueError(
            f"{path}: config hash {state['config_hash']} differs from {expected} of "
            f"{RESOLVED_NAME} and the data under {root}"
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Transformer(cfg.model)
    model.load_state_dict(state["model"])
    model.to(device)
    T = cfg.training.source_block_size
    result = evaluate_split(
        model,
        root,
        split,
        T,
        cfg.data.bos_id,
        batch_size or cfg.training.ntp_blocks_per_microbatch,
        cfg.training.precision,
        ci=True,
    )
    return {
        "split": split,
        "step": state["step"],
        "checkpoint_sha256": checkpoint_sha256,
        "config_hash": expected,
        "max_window": T,
        "device": str(device),
        "precision": cfg.training.precision,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "finished": now(),
        **result,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, type=Path, help="run output directory")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument(
        "--batch-size",
        type=int,
        help="windows per batch (default ntp_blocks_per_microbatch); results do not depend on it",
    )
    parser.add_argument(
        "--allow-local",
        action="store_true",
        help="run outside a Slurm job (development machines only)",
    )
    args = parser.parse_args(argv)
    refusal = login_guard("evaluate.py", "slurm/eval.sbatch")
    if refusal and not args.allow_local:
        parser.exit(2, refusal)
    result = evaluate_run(args.run, args.split, args.batch_size)
    write_json_atomic(args.run / f"eval_{args.split}.json", result)
    add_split_eval(args.run, args.split, result)
    print(args.run / f"eval_{args.split}.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
