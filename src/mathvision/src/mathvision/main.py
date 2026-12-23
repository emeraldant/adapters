"""Generate MATH-Vision tasks in Harbor format.

uv run mathvision --output-dir ../../datasets/mathvision
uv run mathvision --split testmini --output-dir ../../datasets/mathvision-testmini
"""

import argparse
import logging
from pathlib import Path

from .adapter import MathVisionAdapter

# Default output: <repo>/datasets/mathvision, or mathvision-testmini for the subset
DATASETS_DIR = Path(__file__).resolve().parents[4] / "datasets"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write generated tasks (default: datasets/mathvision, "
        "or datasets/mathvision-testmini for the subset)",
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
        help="Only generate these task IDs (e.g. 12, 0012 or mathvision__0012)",
    )
    parser.add_argument(
        "--split",
        choices=("test", "testmini", "parity"),
        default="test",
        help="test: the whole test split (3,037 tasks; three questions that cannot "
        "be solved under upstream's scorer are left out); testmini: upstream's "
        "304-problem subset, used for parity; parity: the same as testmini",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory with test.jsonl, testmini.jsonl and images.zip, instead of "
        "downloading them",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    name = "mathvision" if args.split == "test" else "mathvision-testmini"
    MathVisionAdapter(
        args.output_dir or DATASETS_DIR / name,
        overwrite=args.overwrite,
        limit=args.limit,
        task_ids=args.task_ids,
        split=args.split,
        data_dir=args.data_dir,
    ).run()


if __name__ == "__main__":
    main()
