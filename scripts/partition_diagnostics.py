"""Partition cached train-block entropy with the budget and fixed rules and report diagnostics.

    partition_diagnostics.py --root R [--num-blocks N] [--K 256] [--smax 8] [--bins 16]

Writes R/reports/partition_diagnostics.json with both rules and the gate on the budget rule.
Exits 0 whether or not the gate passes.
"""

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--num-blocks", type=int, help="first N cached rows (default all)"
    )
    parser.add_argument("--K", type=int, default=256, help="groups per block")
    parser.add_argument("--smax", type=int, default=8, help="maximum group size")
    parser.add_argument("--bins", type=int, default=16, help="block-position bins")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    from span.data.corpus import configure_root_env

    configure_root_env(root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from span.evaluation.diagnostics import run_partition_diagnostics

    report = run_partition_diagnostics(
        root, args.num_blocks, args.K, args.smax, args.bins
    )
    print(f"gate pass: {report['gate']['pass']} {report['gate']['values']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
