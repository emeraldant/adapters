"""Generate ChartMuseum tasks in Harbor format.

uv run chartmuseum --output-dir ../../datasets/chartmuseum
uv run chartmuseum --split parity --output-dir ../../datasets/chartmuseum-parity
"""

import argparse
import logging
from pathlib import Path

from .adapter import ChartMuseumAdapter

# Default output: <repo>/datasets/chartmuseum, or chartmuseum-parity for the subset
DATASETS_DIR = Path(__file__).resolve().parents[4] / "datasets"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write generated tasks (default: datasets/chartmuseum, "
        "or datasets/chartmuseum-parity for the subset)",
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
        help="Only generate these task IDs (e.g. 12, 0012 or chartmuseum__0012)",
    )
    parser.add_argument(
        "--split",
        choices=("test", "parity"),
        default="test",
        help="test: all 1,000 questions; parity: the fixed 200-question subset "
        "used for parity",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Local copy of the Hugging Face dataset repository (data/ and "
        "images/), instead of downloading the files",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    name = "chartmuseum" if args.split == "test" else "chartmuseum-parity"
    ChartMuseumAdapter(
        args.output_dir or DATASETS_DIR / name,
        overwrite=args.overwrite,
        limit=args.limit,
        task_ids=args.task_ids,
        split=args.split,
        data_dir=args.data_dir,
    ).run()


if __name__ == "__main__":
    main()
