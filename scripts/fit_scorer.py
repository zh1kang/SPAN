"""Fit the n-gram scorer and calibration, then write the train-block score cache.

    fit_scorer.py --root R [--num-blocks N] [--shard-blocks M]   (offline; CPU Slurm job)

Reads R/data (from prepare_data.py prepare) and writes R/scorer only.
"""

import argparse
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--num-blocks",
        type=int,
        help="score the first N train-block rows (default all)",
    )
    parser.add_argument(
        "--shard-blocks", type=int, default=65536, help="rows per cache shard"
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    from span.data.corpus import configure_root_env

    configure_root_env(root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from span.data.pipeline import fit_scorer_cache

    index = fit_scorer_cache(
        root, num_blocks=args.num_blocks, shard_blocks=args.shard_blocks
    )
    print(f"scorer_hash {index['scorer_hash']}; {len(index['shards'])} cache shards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
