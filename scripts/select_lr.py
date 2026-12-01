"""Choose the pilot peak LRs from dev NLL (SPAN.md section 8 "Pilot LR check").

    select_lr.py --runs DIR [DIR ...] [--out PATH]

Each DIR holds run directories (for example $SPAN_RUNS/pilot_lr and, when it exists,
$SPAN_RUNS/pilot_arms for the NTP seed 1 noise floor). Reads only run_manifest.json,
config.resolved.json, and the dev eval records of metrics.jsonl; test results are never read.
Writes PATH (default <first DIR>/lr_decision.json) with the inputs, the noise floor, the rule
trace, and the decision. A missing, incomplete, or duplicate input run is an error: the exit
status is nonzero and no file is written.
"""

import argparse
import sys
from pathlib import Path

from span.analysis.pilot import load_runs, select_lr
from span.training.manifest import write_json_atomic


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", type=Path, required=True, metavar="DIR")
    parser.add_argument("--out", type=Path, help="default <first DIR>/lr_decision.json")
    args = parser.parse_args(argv)
    out = args.out or args.runs[0] / "lr_decision.json"
    try:
        result = select_lr(load_runs(args.runs))
    except (ValueError, KeyError) as error:
        print(f"select_lr: {error}", file=sys.stderr)
        return 1
    write_json_atomic(out, result)
    for line in result["rule_trace"]:
        print(line)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
