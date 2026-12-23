"""Summarise ChartMuseum parity runs: per-run accuracy, mean +/- sample SEM, overlap.

    python aggregate.py --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

An original-side run directory is what ``run_original.py`` writes
(``results.jsonl``). A Harbor run directory is a job directory, or a directory
holding exactly one job directory. Scores are in percent.

A Harbor trial with an exception or without a reward, and an original-side row
whose request got no response, are listed under ``invalid`` and left out of
``n``, so neither is counted as a wrong answer. A response that came back with
no answer in it is scored 0.

A run is complete only when each expected question (the 200 row numbers in
``parity_question_ids.txt``) has exactly one scored result and nothing else is
scored. The range overlap is
only computed when every run is complete and both sides have the same number of
runs, at least two.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def expected_ids() -> set[int]:
    """The 200 questions of the parity subset."""
    path = Path(__file__).resolve().parent / "parity_question_ids.txt"
    return {int(line) for line in path.read_text().split()}


def finish(
    run: Path,
    scores: list[tuple[int, float]],
    invalid: list,
    calls: list,
    judge_cost: float,
) -> dict:
    counts = collections.Counter(question for question, _ in scores)
    expected = expected_ids()
    summary = {
        "run": str(run),
        "n": len(scores),
        "score": round(100 * sum(s for _, s in scores) / len(scores), 4)
        if scores
        else None,
        "correct": sum(score == 1.0 for _, score in scores),
        "invalid": invalid,
        "missing_ids": sorted(expected - set(counts)),
        "unexpected_ids": sorted(set(counts) - expected),
        "duplicate_ids": sorted(i for i, count in counts.items() if count > 1),
    }
    summary["complete"] = not (
        summary["missing_ids"] or summary["unexpected_ids"] or summary["duplicate_ids"]
    )
    for key in ("served_model", "provider", "finish_reason"):
        summary[key] = dict(
            collections.Counter(str(call.get(key)) for call in calls).most_common()
        )
    summary["cost_usd"] = round(
        sum((call.get("usage") or {}).get("cost") or 0.0 for call in calls), 4
    )
    summary["judge_cost_usd"] = round(judge_cost, 4)
    return summary


def original_run(run: Path) -> dict:
    with (run / "results.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    good = [row for row in rows if row["request_error"] is None]
    judge = json.loads((run / "summary.json").read_text())["judge_usage"]
    return finish(
        run,
        [(int(row["index"]), float(row["correct"])) for row in good],
        [int(row["index"]) for row in rows if row["request_error"] is not None],
        good,
        judge.get("cost") or 0.0,
    )


def harbor_run(run: Path) -> dict:
    trials = sorted(run.glob("chartmuseum__*/")) or sorted(
        run.glob("*/chartmuseum__*/")
    )
    if len({trial.parent for trial in trials}) != 1:
        raise SystemExit(f"{run}: expected the trials of exactly one job")
    scores, invalid, calls = [], [], []
    judge_cost = 0.0
    for trial in trials:
        result_path = trial / "result.json"
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        exception = result.get("exception_info")
        if exception or rewards.get("reward") is None:
            kind = (exception or {}).get("exception_type")
            invalid.append({"trial": trial.name, "exception": kind})
            continue
        scores.append((int(trial.name.split("__")[1]), float(rewards["reward"])))
        calls.append(json.loads((trial / "agent" / "llm_call.json").read_text()))
        verdict = json.loads(
            (trial / "verifier" / "chartmuseum_result.json").read_text()
        )
        judge_cost += (verdict.get("judge_usage") or {}).get("cost") or 0.0
    return finish(run, scores, invalid, calls, judge_cost)


def summarise(runs: list[dict]) -> dict:
    scores = [run["score"] for run in runs]
    out: dict = {"runs": scores, "complete": all(run["complete"] for run in runs)}
    if len(scores) >= 2 and None not in scores:
        mean, sem = (
            statistics.mean(scores),
            statistics.stdev(scores) / len(scores) ** 0.5,
        )
        out.update(mean=mean, sample_sem=sem, reported=f"{mean:.2f} ± {sem:.2f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", nargs="*", type=Path, default=[])
    parser.add_argument("--harbor", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    report: dict = {
        "expected_questions": len(expected_ids()),
        "original_runs": [original_run(path) for path in args.original],
        "harbor_runs": [harbor_run(path) for path in args.harbor],
    }
    for side in ("original", "harbor"):
        if report[f"{side}_runs"]:
            report[side] = summarise(report[f"{side}_runs"])
    if "original" in report and "harbor" in report:
        original, harbor = report["original"], report["harbor"]
        report["ranges_overlap"] = (
            max(original["runs"]) >= min(harbor["runs"])
            and max(harbor["runs"]) >= min(original["runs"])
            if original["complete"]
            and harbor["complete"]
            and len(original["runs"]) == len(harbor["runs"]) >= 2
            else None
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
