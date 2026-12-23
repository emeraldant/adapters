"""Grade saved MultiChallenge parity replies again with the tasks' own verifier.

    OPENAI_API_KEY=... OPENAI_BASE_URL=https://openrouter.ai/api/v1 \
        JUDGE_MODEL_NAME=openai/gpt-4o-2024-08-06 \
        python rescore.py --tasks-dir ../../datasets/<generated tasks> \
        --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

Every saved reply is graded by ``tests/verify.py`` of the generated task, and
the reward is compared with the recorded one: for the original side that is the
verdict of upstream's own evaluator, so this checks the two graders against each
other on the same replies. Each reply costs one judge call. The judge is not
fully deterministic even at temperature 0, so single differences can occur.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def grade(tasks_dir: Path, question: str, reply: bytes) -> float | None:
    """The reward, or None if the verifier failed (its message goes to stderr)."""
    tests = tasks_dir / f"multichallenge__{question}" / "tests"
    with tempfile.TemporaryDirectory() as tmp:
        reply_file, reward_file = Path(tmp) / "reply.txt", Path(tmp) / "reward.txt"
        reply_file.write_bytes(reply)
        done = subprocess.run(
            [
                *(sys.executable, "-I", str(tests / "verify.py")),
                *("--task-data", str(tests / "task_data.json")),
                *("--reply", str(reply_file), "--reward-file", str(reward_file)),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            # As task.toml sets it for the verifier.
            env={
                **os.environ,
                "MODEL_NAME": os.environ.get("JUDGE_MODEL_NAME", "gpt-4o-2024-08-06"),
            },
        )
        return float(reward_file.read_text()) if done.returncode == 0 else None


def original_outputs(run: Path) -> list[tuple[str, bytes, float]]:
    with (run / "results.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [
        (
            row["question_id"],
            (row["response"] or "").encode("utf-8"),
            float(row["passed"]),
        )
        for row in rows
        if row["request_error"] is None
    ]


def harbor_outputs(run: Path) -> list[tuple[str, bytes, float]]:
    """Outputs of the scored trials; others are left out, as in aggregate.py."""
    outputs = []
    trials = sorted(run.glob("multichallenge__*/")) or sorted(
        run.glob("*/multichallenge__*/")
    )
    for trial in trials:
        result_file = trial / "result.json"
        if not result_file.is_file():
            continue
        result = json.loads(result_file.read_text(encoding="utf-8"))
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        if result.get("exception_info") or rewards.get("reward") is None:
            continue
        reply = (trial / "agent" / "reply.txt").read_bytes()
        task_name = result["task_name"].split("multichallenge__")[1]
        outputs.append((task_name, reply, float(rewards["reward"])))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--original", nargs="*", type=Path, default=[])
    parser.add_argument("--harbor", nargs="*", type=Path, default=[])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks_dir = args.tasks_dir.resolve()
    for run in [*args.original, *args.harbor]:
        if not run.is_dir():
            parser.error(f"no such directory: {run}")

    def check(run: Path, outputs: list[tuple[str, bytes, float]]) -> dict:
        with ThreadPoolExecutor(args.workers) as pool:
            rewards = list(pool.map(lambda o: grade(tasks_dir, o[0], o[1]), outputs))
        failed = [o[0] for o, r in zip(outputs, rewards, strict=True) if r is None]
        differences = [
            {"question": question, "recorded": recorded, "regraded": reward}
            for (question, _, recorded), reward in zip(outputs, rewards, strict=True)
            if reward is not None and abs(reward - recorded) > 1e-9
        ]
        return {
            "run": str(run),
            "outputs": len(outputs),
            "same_score": len(outputs) - len(differences) - len(failed),
            "failed": failed,
            "differences": differences,
        }

    report = {
        "original_runs": [check(run, original_outputs(run)) for run in args.original],
        "harbor_runs": [check(run, harbor_outputs(run)) for run in args.harbor],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
