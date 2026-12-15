"""
CLI entry point for the IFBench adapter.

Usage (from src/ifbench/):
    uv run ifbench --output-dir ../../datasets/ifbench
    uv run ifbench --output-dir ../../datasets/ifbench --limit 5
    uv run ifbench --split parity --output-dir ../../datasets/ifbench-parity
    uv run ifbench --task-ids ifbench__007 ifbench__123
"""

import argparse
import logging
from pathlib import Path

from .adapter import IFBenchAdapter

# Default output dir: <repo>/datasets/<adapter_id>
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[4] / "datasets" / "ifbench"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Harbor tasks for the IFBench benchmark."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated tasks",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Generate only the first N tasks",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing tasks",
    )
    parser.add_argument(
        "--task-ids",
        nargs="+",
        default=None,
        help="Only generate these task IDs (e.g. ifbench__007, 007 or 7)",
    )
    parser.add_argument(
        "--split",
        choices=["full", "parity"],
        default="full",
        help="'full' generates every adapted task; 'parity' generates the "
        "tasks used for parity (currently the same set)",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        default=None,
        help="Local copy of upstream IFBench_test.jsonl (downloaded from the "
        "pinned upstream commit when omitted)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    adapter = IFBenchAdapter(
        args.output_dir,
        overwrite=args.overwrite,
        limit=args.limit,
        task_ids=args.task_ids,
        split=args.split,
        data_file=args.data_file,
    )

    adapter.run()


if __name__ == "__main__":
    main()
