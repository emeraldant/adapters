"""Generate MultiChallenge tasks in Harbor format.

uv run multichallenge --output-dir ../../datasets/multichallenge
uv run multichallenge --split parity --output-dir ../../datasets/multichallenge-parity
"""

import argparse
import logging
from pathlib import Path

from .adapter import SPLITS, MultichallengeAdapter

# Default output: <repo>/datasets/multichallenge, or multichallenge-parity for the subset
DATASETS_DIR = Path(__file__).resolve().parents[4] / "datasets"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write generated tasks (default: datasets/multichallenge, "
        "or datasets/multichallenge-parity for the subset)",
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
        help="Only generate these question ids (with or without multichallenge__)",
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        default="test",
        help="test: all 266 conversations; parity: the 120-question parity subset",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory with the dataset's parquet file, instead of downloading it",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    name = "multichallenge" if args.split == "test" else "multichallenge-parity"
    MultichallengeAdapter(
        args.output_dir or DATASETS_DIR / name,
        overwrite=args.overwrite,
        limit=args.limit,
        task_ids=args.task_ids,
        split=args.split,
        data_dir=args.data_dir,
    ).run()


if __name__ == "__main__":
    main()
