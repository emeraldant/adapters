"""Re-grade saved IFBench parity responses with the adapter verifier.

    python rescore.py --data-file IFBench_test.jsonl \
        --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

Run it with the Python environment whose checker versions you want to test
(for the task image: the versions in ``tests/constraints.txt``). No model is
called. For every saved response it runs ``evaluate`` from the task's
``tests/verify.py`` and compares the result with what was recorded at run
time: upstream ``run_eval`` output on the original side, the trial reward on
the Harbor side. It prints, per run, the passes recorded and re-graded, the
keys whose result differs, and the package versions used.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
from pathlib import Path

VERIFY = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "ifbench"
    / "task-template"
    / "tests"
    / "verify.py"
)


def _load_verify():
    spec = importlib.util.spec_from_file_location("ifbench_verify", VERIFY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._require_nltk_resources()
    return module


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"expected one {pattern} in {directory}, found {len(matches)}")
    return matches[0]


def original_run(run_dir: Path, tasks: dict[int, dict], verify) -> dict:
    key_of = {task["prompt"]: key for key, task in tasks.items()}
    recorded = {}
    for mode in ("loose", "strict"):
        for row in _jsonl(_one(run_dir / "eval", f"*eval_results_{mode}.jsonl")):
            recorded.setdefault(key_of[row["prompt"]], {})[mode] = bool(
                row["follow_all_instructions"]
            )
    regraded = {}
    for row in _jsonl(_one(run_dir, "*responses.jsonl")):
        key = key_of[row["prompt"]]
        result = verify.evaluate(tasks[key], row.get("response") or "")
        regraded[key] = {
            "loose": result["follow_all_instructions_loose"],
            "strict": result["follow_all_instructions_strict"],
        }
    return _compare(str(run_dir), recorded, regraded)


def harbor_run(job_dir: Path, tasks: dict[int, dict], verify) -> dict:
    trials = sorted(job_dir.glob("ifbench__*__*"))
    if not trials:
        job_dir = _one(job_dir, "*/")
        trials = sorted(job_dir.glob("ifbench__*__*"))
    recorded, regraded = {}, {}
    for trial in trials:
        key = int(trial.name.split("__")[1])
        reward = float((trial / "verifier" / "reward.txt").read_text().strip())
        details = json.loads((trial / "verifier" / "ifbench_result.json").read_text())
        recorded[key] = {
            "loose": reward == 1.0,
            "strict": bool(details["follow_all_instructions_strict"]),
        }
        response = trial / "agent" / "response.txt"
        text = (
            response.read_bytes().decode("utf-8-sig", errors="replace")
            if response.is_file()
            else None
        )
        result = verify.evaluate(tasks[key], text)
        regraded[key] = {
            "loose": result["follow_all_instructions_loose"],
            "strict": result["follow_all_instructions_strict"],
        }
    return _compare(str(job_dir), recorded, regraded)


def _compare(run: str, recorded: dict, regraded: dict) -> dict:
    if set(recorded) != set(regraded):
        raise SystemExit(f"{run}: recorded and saved responses cover different prompts")
    return {
        "run": run,
        "n": len(regraded),
        "recorded_loose_pass": sum(r["loose"] for r in recorded.values()),
        "regraded_loose_pass": sum(r["loose"] for r in regraded.values()),
        "recorded_strict_pass": sum(r["strict"] for r in recorded.values()),
        "regraded_strict_pass": sum(r["strict"] for r in regraded.values()),
        "loose_differences": sorted(
            key for key in regraded if regraded[key]["loose"] != recorded[key]["loose"]
        ),
        "strict_differences": sorted(
            key
            for key in regraded
            if regraded[key]["strict"] != recorded[key]["strict"]
        ),
    }


def _summary(runs: list[dict], field: str) -> str:
    scores = [100 * run[field] / run["n"] for run in runs]
    if len(scores) < 2:
        return f"{scores[0]:.2f}"
    sem = statistics.stdev(scores) / len(scores) ** 0.5
    return f"{statistics.mean(scores):.2f} +/- {sem:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-file", type=Path, required=True, help="IFBench_test.jsonl"
    )
    parser.add_argument("--original", nargs="*", type=Path, default=[])
    parser.add_argument("--harbor", nargs="*", type=Path, default=[])
    args = parser.parse_args()

    verify = _load_verify()
    tasks = {int(row["key"]): row for row in _jsonl(args.data_file)}
    report: dict = {"checker_versions": verify._checker_versions()}
    for side, runner, paths in (
        ("original", original_run, args.original),
        ("harbor", harbor_run, args.harbor),
    ):
        if not paths:
            continue
        runs = [runner(path, tasks, verify) for path in paths]
        report[f"{side}_runs"] = runs
        report[side] = {
            "responses": sum(run["n"] for run in runs),
            "recorded": _summary(runs, "recorded_loose_pass"),
            "regraded": _summary(runs, "regraded_loose_pass"),
            "loose_differences": sum(len(run["loose_differences"]) for run in runs),
            "strict_differences": sum(len(run["strict_differences"]) for run in runs),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
