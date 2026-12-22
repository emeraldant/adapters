"""Generate ERQA tasks in Harbor format.

uv run erqa --output-dir ../../datasets/erqa
"""

import argparse
import logging
from pathlib import Path

from .adapter import ERQAAdapter

# Default output dir: <repo>/datasets/<adapter_id>
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[4] / "datasets" / "erqa"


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
        help="Only generate these task IDs (e.g. 7, 007 or erqa__007)",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        default=None,
        help="Local erqa.tfrecord of the pinned commit, instead of downloading it",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    ERQAAdapter(
        args.output_dir,
        overwrite=args.overwrite,
        limit=args.limit,
        task_ids=args.task_ids,
        data_file=args.data_file,
    ).run()


if __name__ == "__main__":
    main()
