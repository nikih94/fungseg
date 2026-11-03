"""Run all YAML training configs recursively in one experiments/ group sequentially."""
from __future__ import annotations

import argparse
import sys

from src.utils.experiment_runner import run_queue


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", help="Group name or experiments/<group> path")
    parser.add_argument("--validate-only", action="store_true", help="Check every config and its data, without training")
    parser.add_argument("--timeout-hours", type=float, help="Maximum hours per training process (default: unlimited)")
    parser.add_argument("--force", action="store_true", help="Rerun configs with recorded successes")
    parser.add_argument("--skip-comparison", action="store_true",
                        help="Skip queue comparison reports after successes and at queue end (use for leave-one-out groups)")
    args = parser.parse_args()
    try:
        return run_queue(args.group, validate_only=args.validate_only, timeout_hours=args.timeout_hours,
                         force=args.force, skip_comparison=args.skip_comparison)
    except KeyboardInterrupt:
        print("Experiment queue interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Experiment queue error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
