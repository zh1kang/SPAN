"""Partition split entropy with each causal rule and gain and report diagnostics with the gate.

    partition_diagnostics.py --root R [--split train|calibration] [--rule feedback budget fixed]
        [--gain G ...] [--num-blocks N] [--K 256] [--smax 8] [--bins 16]

--split train reads the train score cache; --split calibration rescores the calibration blocks
with scorer/scorer.npz. --gain values apply only to the feedback rule (default FEEDBACK_GAIN).
Writes R/reports/partition_diagnostics_<split>.json with one run per rule and gain, each with
its gate. Exits 0 whether or not a gate passes.
"""

import argparse
import math
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "calibration"), default="train")
    parser.add_argument("--rule", nargs="+", help="causal rules (default all)")
    parser.add_argument(
        "--gain", nargs="+", type=float, help="feedback gains (default FEEDBACK_GAIN)"
    )
    parser.add_argument(
        "--num-blocks", type=int, help="first N rows of the split (default all)"
    )
    parser.add_argument("--K", type=int, default=256, help="groups per block")
    parser.add_argument("--smax", type=int, default=8, help="maximum group size")
    parser.add_argument("--bins", type=int, default=16, help="block-position bins")
    args = parser.parse_args(argv)
    if args.gain and not all(math.isfinite(g) and g >= 0 for g in args.gain):
        parser.error(f"--gain values must be finite and >= 0, got {args.gain}")
    root = args.root.resolve()

    from span.data.corpus import configure_root_env

    configure_root_env(root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from span.evaluation.diagnostics import run_partition_diagnostics
    from span.grouping.partition import FEEDBACK_GAIN, RULES

    rules = tuple(args.rule or RULES)
    if not set(rules) <= set(RULES):
        parser.error(f"--rule values must be in {RULES}, got {list(rules)}")
    report = run_partition_diagnostics(
        root,
        args.num_blocks,
        args.K,
        args.smax,
        args.bins,
        rules=rules,
        gains=tuple(args.gain or (FEEDBACK_GAIN,)),
        split=args.split,
    )
    for run in report["runs"]:
        print(
            f"{run['rule']} gain={run['gain']}: gate pass {run['gate']['pass']} "
            f"{run['gate']['values']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
