"""Generate MMLU-Pro tasks in Harbor format.

    uv run mmlu-pro --output-dir ../../datasets/mmlu-pro
    uv run mmlu-pro --split parity --output-dir ../../datasets/mmlu-pro-parity
"""

import argparse
import logging
from pathlib import Path

from .adapter import MMLUProAdapter

# Default output dir: <repo>/datasets/<adapter_id>
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[4] / "datasets" / "mmlu-pro"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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
        help="Only generate these task IDs (e.g. 70, 00070 or mmlu-pro__00070)",
    )
    parser.add_argument(
        "--split",
        choices=("full", "parity"),
        default="full",
        help="full: all 12,032 test questions; parity: the fixed 420-question subset",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory with test.parquet, instead of downloading the pinned revision",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    adapter = MMLUProAdapter(
        args.output_dir,
        overwrite=args.overwrite,
        limit=args.limit,
        task_ids=args.task_ids,
        split=args.split,
        data_dir=args.data_dir,
    )

    adapter.run()


if __name__ == "__main__":
    main()
