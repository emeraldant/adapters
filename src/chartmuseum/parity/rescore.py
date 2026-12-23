"""Re-grade saved ChartMuseum parity outputs with the tasks' own verifier.

    python rescore.py --tasks-dir ../../datasets/<generated tasks> \
        --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

The models are not queried again, but the judge is: this needs the variables of
the tasks' ``[verifier.env]`` (OPENAI_API_KEY, OPENAI_BASE_URL and
CHARTMUSEUM_JUDGE_MODEL)
and costs one judge call per answer. Every saved original-side response is
turned into an answer file as the parity agent does and graded by
``tests/verify.py`` of the generated task, and the reward is compared with the
score the upstream code gave at run time. Every saved Harbor ``answer.txt`` is
graded again and compared with the recorded reward. The judge does not always
give the same verdict twice, so a few differences are possible with identical
code.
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


def grade(tasks_dir: Path, question: int, answer: bytes) -> float | None:
    """The reward, or None if the verifier failed (its message goes to stderr)."""
    tests = tasks_dir / f"chartmuseum__{question:04d}" / "tests"
    with tempfile.TemporaryDirectory() as tmp:
        answer_file, reward_file = Path(tmp) / "answer.txt", Path(tmp) / "reward.txt"
        answer_file.write_bytes(answer)
        done = subprocess.run(
            [
                *(sys.executable, "-I", str(tests / "verify.py")),
                *("--task-data", str(tests / "task_data.json")),
                *("--answer", str(answer_file), "--reward-file", str(reward_file)),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            # As task.toml sets it for the verifier.
            env={
                **os.environ,
                "MODEL_NAME": os.environ.get("CHARTMUSEUM_JUDGE_MODEL", ""),
            },
        )
        return float(reward_file.read_text()) if done.returncode == 0 else None


def original_outputs(run: Path) -> list[tuple[int, bytes, float]]:
    with (run / "results.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [
        (
            int(row["index"]),
            row["response"].encode("utf-8") if "<answer>" in row["response"] else b"",
            float(row["correct"]),
        )
        for row in rows
        if row["request_error"] is None
    ]


def harbor_outputs(run: Path) -> list[tuple[int, bytes, float]]:
    """Outputs of the scored trials; others are left out, as in aggregate.py."""
    outputs = []
    trials = sorted(run.glob("chartmuseum__*/")) or sorted(
        run.glob("*/chartmuseum__*/")
    )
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

    def check(run: Path, outputs: list[tuple[int, bytes, float]]) -> dict:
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
