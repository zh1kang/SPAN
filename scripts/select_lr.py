"""Choose the pilot peak LRs from dev NLL (SPAN.md section 8 "Pilot LR check").

    select_lr.py --runs DIR [DIR ...] [--out PATH] [--force-new-decision]

Each DIR holds run directories (for example $SPAN_RUNS/pilot_lr, which also holds the NTP seed 1
run for the noise floor). Reads only run_manifest.json, config.resolved.json, and the dev eval
records of metrics.jsonl; test results are never read. Writes PATH (default
<first DIR>/lr_decision.json) with the inputs, the noise floor, the rule trace, and the decision.

PATH is the decision of record. If it exists with the same content, nothing is written. If it
exists with other content, the exit status is nonzero unless --force-new-decision is given; then
the old file is kept as lr_decision.<UTC time>.json beside PATH before PATH is replaced. With
SPAN_BASE set (Della), PATH must be below SPAN_BASE. A missing, incomplete, or duplicate input
run is an error: the exit status is nonzero and no file is written.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from span.analysis.pilot import check_out_path, load_runs, select_lr
from span.training.manifest import write_json_atomic

FORCE = "--force-new-decision"


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _archive(out: Path) -> Path:
    """Hard link of out at <stem>.<UTC time><suffix>; raises if that name exists."""
    archive = out.with_name(f"{out.stem}.{_stamp()}{out.suffix}")
    try:
        os.link(out, archive)
    except FileExistsError:
        raise ValueError(f"{archive} exists; nothing was written") from None
    return archive


def _same(out: Path, result: dict) -> bool:
    """Whether out holds result; a file that is not JSON holds another record."""
    try:
        return json.loads(out.read_text()) == json.loads(json.dumps(result))
    except json.JSONDecodeError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", type=Path, required=True, metavar="DIR")
    parser.add_argument("--out", type=Path, help="default <first DIR>/lr_decision.json")
    parser.add_argument(
        FORCE,
        action="store_true",
        help="replace an existing PATH with other content; the old file is kept",
    )
    args = parser.parse_args(argv)
    try:
        out = check_out_path(args.out or args.runs[0] / "lr_decision.json")
        result = select_lr(load_runs(args.runs))
        for line in result["rule_trace"]:
            print(line)
        if out.exists():
            if _same(out, result):
                print(f"{out} is unchanged")
                return 0
            if not args.force_new_decision:
                raise ValueError(
                    f"{out} exists with another decision record; give {FORCE} to replace "
                    "it (the old file is kept)"
                )
            print(f"kept the old decision as {_archive(out)}")
    except (ValueError, KeyError) as error:
        print(f"select_lr: {error}", file=sys.stderr)
        return 1
    write_json_atomic(out, result)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
