"""Re-grade saved MMLU-Pro parity outputs with the adapter verifier.

    python rescore.py --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

No model is called. Original side: every saved model response is passed
through ``read_letter`` from the task's ``tests/verify.py`` and the letter is
compared with the one upstream's ``single_request`` extracted at run time.
Harbor side: every saved ``answer.txt`` is graded again with ``evaluate`` and
compared with the trial's recorded reward. It prints, per run, the counts and
the question ids whose result differs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

VERIFY = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "mmlu_pro"
    / "task-template"
    / "tests"
    / "verify.py"
)


def _load_verify():
    spec = importlib.util.spec_from_file_location("mmlu_pro_verify", VERIFY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def original_run(run_dir: Path, verify) -> dict:
    rows = [
        json.loads(line)
        for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    differences = []
    for row in rows:
        letter, _ = verify.read_letter(row.get("model_outputs") or "")
        if letter != row["pred"]:
            differences.append(row["question_id"])
    return {
        "run": str(run_dir),
        "responses": len(rows),
        "same_letter_as_upstream": len(rows) - len(differences),
        "differences": differences,
    }


def harbor_run(job_dir: Path, verify) -> dict:
    trials = sorted(job_dir.glob("mmlu-pro__*/"))
    if not trials:
        (job_dir,) = [path for path in job_dir.iterdir() if path.is_dir()]
        trials = sorted(job_dir.glob("mmlu-pro__*/"))
    checked, differences = 0, []
    for trial in trials:
        details = trial / "verifier" / "mmlu_pro_result.json"
        result = json.loads((trial / "result.json").read_text(encoding="utf-8"))
        reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if not details.is_file() or reward is None:
            continue
        recorded = json.loads(details.read_text(encoding="utf-8"))
        answer = trial / "agent" / "answer.txt"
        content = (
            answer.read_bytes().decode("utf-8-sig", errors="replace")
            if answer.is_file()
            else None
        )
        task = {
            "question_id": recorded["question_id"],
            "category": recorded["category"],
            "answer": recorded["expected"],
        }
        regraded = 1.0 if verify.evaluate(task, content)["correct"] else 0.0
        checked += 1
        if regraded != reward:
            differences.append(recorded["question_id"])
    return {
        "run": str(job_dir),
        "trials": checked,
        "same_reward": checked - len(differences),
        "differences": differences,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", nargs="*", type=Path, default=[])
    parser.add_argument("--harbor", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    verify = _load_verify()
    report = {
        "original_runs": [original_run(path, verify) for path in args.original],
        "harbor_runs": [harbor_run(path, verify) for path in args.harbor],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
