"""Download the pinned FineWeb-Edu files, or prepare splits, tokenizer, and blocks.

    prepare_data.py download --root R   (login or visualization node only: needs network)
    prepare_data.py prepare --root R [--config file.json]   (offline; CPU Slurm job on Della)

Every file is written beneath --root. Unset cache and temp variables point beneath --root.
prepare exits with status 1 after writing its manifest when the train blocks cannot hold
required_train_tokens.
"""

import argparse
import json
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser(
        "download", help="download sample/10BT at the pinned revision"
    )
    download.add_argument("--root", type=Path, required=True)
    prepare = commands.add_parser(
        "prepare", help="build splits, tokenizer, blocks, manifests"
    )
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument(
        "--config", type=Path, help="DataConfig JSON; missing keys use defaults"
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    from span.data.corpus import configure_root_env

    configure_root_env(root)
    if args.command == "download":
        from span.data.corpus import download_fineweb_edu

        print(download_fineweb_edu(root))
        return 0

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    from span.data.corpus import DataConfig
    from span.data.pipeline import data_dir
    from span.data.pipeline import prepare as run_prepare

    cfg = (
        DataConfig.from_json(json.loads(args.config.read_text()))
        if args.config
        else DataConfig()
    )
    capacity = run_prepare(root, cfg)["capacity"]
    print(data_dir(root) / "prepare_manifest.json")
    if not capacity["pass"]:
        print(
            f"capacity check failed: {capacity['train_block_tokens']} train-block tokens < "
            f"{capacity['required_train_tokens']} required",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
