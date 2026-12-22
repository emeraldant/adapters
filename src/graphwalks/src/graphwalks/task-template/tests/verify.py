"""GraphWalks verifier for a single Harbor task.

Scores ``/app/answer.txt`` with the extraction and grading code published on
the dataset card (``grading_upstream.py``), as if the file's content were a
model response. The reward is the F1 score between the node set on the last
line and the reference node set, a number from 0 to 1.

Upstream reads the text after the last line break. Files normally end with a
line break, which would leave nothing to read, so trailing line breaks are
removed first. Nothing else is changed.

A missing file or one over MAX_ANSWER_BYTES scores 0. If this script fails, it
exits non-zero and writes no reward.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grading_upstream import grade  # noqa: E402

MAX_ANSWER_BYTES = 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-data", type=Path, required=True)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--reward-file", type=Path, required=True)
    parser.add_argument("--details-file", type=Path, default=None)
    args = parser.parse_args()

    task = json.loads(args.task_data.read_text(encoding="utf-8"))
    last_line: str | None = None
    if not args.answer.is_file():
        print(f"No answer file at {args.answer}; scoring 0.")
        result = {"f1": 0.0, "status": "missing-file"}
    elif args.answer.stat().st_size > MAX_ANSWER_BYTES:
        print(f"Answer file is larger than {MAX_ANSWER_BYTES} bytes; not parsed.")
        result = {"f1": 0.0, "status": "too-large"}
    else:
        # "utf-8-sig" drops one leading byte-order mark.
        content = args.answer.read_bytes().decode("utf-8-sig", errors="replace")
        content = content.rstrip("\r\n")
        last_line = content.split("\n")[-1]
        result = {**grade(content, task["answer_nodes"]), "status": "graded"}

    reward = float(result["f1"])
    result = {
        "id": task["id"],
        "problem_type": task["problem_type"],
        "expected": task["answer_nodes"],
        "last_line": None if last_line is None else last_line[:2000],
        **result,
    }
    if args.details_file is not None:
        args.details_file.parent.mkdir(parents=True, exist_ok=True)
        args.details_file.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    args.reward_file.parent.mkdir(parents=True, exist_ok=True)
    args.reward_file.write_text(f"{reward}\n", encoding="utf-8")
    print(json.dumps(result))
    print(f"reward: {reward}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
