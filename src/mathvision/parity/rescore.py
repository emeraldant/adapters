"""Re-grade saved MATH-Vision parity outputs with the tasks' own verifier.

    python rescore.py --tasks-dir ../../datasets/<generated tasks> \
        --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

No model is called. Every saved original-side response is written to a file and
graded by ``tests/verify.py`` of the generated task, and the reward is compared
with the score the upstream code gave at run time. Every saved Harbor
``answer.txt`` is graded again and compared with the recorded reward.

Every run must have exactly one scored output for each question in
``parity_question_ids.txt``. Missing, repeated and unexpected questions are
listed in the report. The exit status is 1 if there are any, or if a score
changed.

Needs the packages in the tasks' ``tests/requirements.txt``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

QUESTION_IDS = Path(__file__).resolve().parent / "parity_question_ids.txt"


def grade(tasks_dir: Path, question: int, answer: bytes) -> float:
    tests = tasks_dir / f"mathvision__{question:04d}" / "tests"
    with tempfile.TemporaryDirectory() as tmp:
        answer_file, reward_file = Path(tmp) / "answer.txt", Path(tmp) / "reward.txt"
        answer_file.write_bytes(answer)
        subprocess.run(
            [
                *(sys.executable, "-I", str(tests / "verify.py")),
                *("--task-data", str(tests / "task_data.json")),
                *("--answer", str(answer_file), "--reward-file", str(reward_file)),
            ],
            check=True,
            capture_output=True,
        )
        return float(reward_file.read_text())


def original_outputs(run: Path) -> list[tuple[int, bytes, float]]:
    with (run / "results.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [
        (int(row["id"]), row["response"].encode("utf-8"), float(row["correct"]))
        for row in rows
        if row["request_error"] is None
    ]


def harbor_outputs(run: Path) -> list[tuple[int, bytes, float]]:
    """Outputs of the scored trials.

    Trials that ended without a score are left out here, as in aggregate.py. If a
    question has no scored trial at all, the report lists it as missing.
    """
    outputs = []
    trials = sorted(run.glob("mathvision__*/")) or sorted(run.glob("*/mathvision__*/"))
    for trial in trials:
        result_file = trial / "result.json"
        if not result_file.is_file():
            continue
        result = json.loads(result_file.read_text(encoding="utf-8"))
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        if result.get("exception_info") or rewards.get("reward") is None:
            continue
        answer = (trial / "agent" / "answer.txt").read_bytes()
        outputs.append(
            (int(trial.name.split("__")[1]), answer, float(rewards["reward"]))
        )
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks-dir", type=Path, required=True)
    parser.add_argument("--original", nargs="*", type=Path, default=[])
    parser.add_argument("--harbor", nargs="*", type=Path, default=[])
    parser.add_argument("--question-ids", type=Path, default=QUESTION_IDS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tasks_dir = args.tasks_dir.resolve()
    for run in [*args.original, *args.harbor]:
        if not run.is_dir():
            parser.error(f"no such directory: {run}")
    expected = {int(line) for line in args.question_ids.read_text().split()}

    def check(run: Path, outputs: list[tuple[int, bytes, float]]) -> dict:
        seen = Counter(question for question, _, _ in outputs)
        outputs = [output for output in outputs if output[0] in expected]
        with ThreadPoolExecutor(args.workers) as pool:
            rewards = list(pool.map(lambda o: grade(tasks_dir, o[0], o[1]), outputs))
        differences = [
            {"question": question, "recorded": recorded, "regraded": reward}
            for (question, _, recorded), reward in zip(outputs, rewards, strict=True)
            if abs(reward - recorded) > 1e-9
        ]
        return {
            "run": str(run),
            "missing": sorted(expected - set(seen)),
            "repeated": sorted(q for q, count in seen.items() if count > 1),
            "unexpected": sorted(set(seen) - expected),
            "outputs": len(outputs),
            "same_score": len(outputs) - len(differences),
            "differences": differences,
        }

    report = {
        "original_runs": [check(run, original_outputs(run)) for run in args.original],
        "harbor_runs": [check(run, harbor_outputs(run)) for run in args.harbor],
    }
    print(json.dumps(report, indent=2))
    problems = ("missing", "repeated", "unexpected", "differences")
    runs = [*report["original_runs"], *report["harbor_runs"]]
    return int(any(run[key] for run in runs for key in problems))


if __name__ == "__main__":
    sys.exit(main())
