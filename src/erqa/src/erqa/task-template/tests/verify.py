"""ERQA verifier for a single Harbor task.

Compares ``/app/answer.txt`` with the reference letter the way the upstream
harness (``eval_harness.py`` in https://github.com/embodiedreasoning/ERQA)
compares a model response: remove every ".", strip whitespace, lower-case,
then require equality.

This is an exact match: "B", "b", "B." and " B\n" count for reference B, and
"(B)", "**B**" or "B. Left" do not. Upstream scores them the same way, and the
instruction asks for the single letter and nothing else.

Reward: 1 if correct, else 0. A missing file or one over MAX_ANSWER_BYTES
scores 0. If this script fails, it exits non-zero and writes no reward.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MAX_ANSWER_BYTES = 64 * 1024


def upstream_match(response_text: str, answer: str) -> bool:
    """The comparison in upstream ``eval_harness.py`` ``main()``."""
    return response_text.replace(".", "").strip().lower() == answer.strip().lower()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-data", type=Path, required=True)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--reward-file", type=Path, required=True)
    parser.add_argument("--details-file", type=Path, default=None)
    args = parser.parse_args()

    task = json.loads(args.task_data.read_text(encoding="utf-8"))
    content: str | None = None
    if not args.answer.is_file():
        print(f"No answer file at {args.answer}; scoring as incorrect.")
        result = {"correct": False, "method": "missing-file"}
    elif args.answer.stat().st_size > MAX_ANSWER_BYTES:
        print(f"Answer file is larger than {MAX_ANSWER_BYTES} bytes; not parsed.")
        result = {"correct": False, "method": "too-large"}
    else:
        # "utf-8-sig" drops one leading byte-order mark.
        content = args.answer.read_bytes().decode("utf-8-sig", errors="replace")
        result = {
            "correct": upstream_match(content, task["answer"]),
            "method": "upstream",
        }

    result = {
        "index": task["index"],
        "question_type": task["question_type"],
        "expected": task["answer"],
        "answer_file": None if content is None else content[:200],
        **result,
    }
    reward = 1 if result["correct"] else 0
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
