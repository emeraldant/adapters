"""Generate GraphWalks tasks in Harbor format.

uv run graphwalks --output-dir ../../datasets/graphwalks
"""

import argparse
import logging
from pathlib import Path

from .adapter import SPLITS, GraphWalksAdapter

# Default output dir: <repo>/datasets/<adapter_id>
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[4] / "datasets" / "graphwalks"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to write generated tasks",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Generate only the first N tasks"
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing tasks"
    )
    parser.add_argument(
        "--task-ids",
        nargs="+",
        default=None,
        help="Only generate these task IDs (e.g. 7, 0007 or graphwalks__0007)",
    )
    parser.add_argument(
        "--split",
        choices=[*SPLITS, "parity"],
        default="128k_and_shorter",
        help="128k_and_shorter (750 questions), 256k_to_1mil (400 questions) or "
        "parity (the 150 parity questions: every fifth one of 128k_and_shorter)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory with the pinned parquet files, instead of downloading them",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    GraphWalksAdapter(
        args.output_dir,
        overwrite=args.overwrite,
        limit=args.limit,
        task_ids=args.task_ids,
        split=args.split,
        data_dir=args.data_dir,
    ).run()


if __name__ == "__main__":
    main()
