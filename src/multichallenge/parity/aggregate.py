"""Summarise MultiChallenge parity runs: scores, mean +/- sample SEM, overlap.

    python aggregate.py --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

An original-side run directory is what ``run_original.py`` writes
(``results.jsonl``). A Harbor run directory is a job directory, or a directory
holding exactly one job directory. Scores are in percent.

The score of a run is upstream's overall score, the mean of the four axis
scores. The parity subset has the same number of questions in every axis, so
there it equals the share of replies that pass (Harbor's mean reward), which is
reported as ``pass_rate``.

A Harbor trial with an exception or without a reward, and an original-side row
whose model or judge request failed, are listed under ``invalid`` and left out
of ``n``, so neither is counted as a failed criterion.

A run is complete only when each expected question (the 120 ids in
``parity_question_ids.txt``) has exactly one scored result and nothing else is
scored. The range overlap is only computed when every run is complete and both
sides have the same number of runs, at least two. ``empty_replies`` counts scored
replies without text: a task scores them 0, upstream asks the judge about them.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def expected_ids() -> set[str]:
    """The 120 questions of the parity subset."""
    path = Path(__file__).resolve().parent / "parity_question_ids.txt"
    return set(path.read_text().split())


def finish(
    run: Path,
    scores: list[tuple[str, str, float]],
    invalid: list,
    calls: list,
    empty: int,
) -> dict:
    """``scores`` holds (question id, axis, 0 or 1), ``calls`` the model and
    judge call records."""
    counts = collections.Counter(question for question, _, _ in scores)
    expected = expected_ids()
    by_axis: dict[str, list[float]] = {}
    for _, axis, score in scores:
        by_axis.setdefault(axis, []).append(score)
    axis_scores = {axis: 100 * statistics.mean(s) for axis, s in by_axis.items()}
    summary = {
        "run": str(run),
        "n": len(scores),
        "score": round(statistics.mean(axis_scores.values()), 4) if scores else None,
        "pass_rate": round(100 * statistics.mean(s for _, _, s in scores), 4)
        if scores
        else None,
        "axis_scores": {axis: round(axis_scores[axis], 4) for axis in sorted(by_axis)},
        "passed": sum(score == 1.0 for _, _, score in scores),
        "empty_replies": empty,
        "invalid": invalid,
        "missing_ids": sorted(expected - set(counts)),
        "unexpected_ids": sorted(set(counts) - expected),
        "duplicate_ids": sorted(i for i, count in counts.items() if count > 1),
    }
    summary["complete"] = not (
        summary["missing_ids"] or summary["unexpected_ids"] or summary["duplicate_ids"]
    )
    for role in ("model", "judge"):
        records = [call[role] for call in calls if call.get(role)]
        summary[role] = {
            key: dict(collections.Counter(str(r.get(key)) for r in records))
            for key in ("served_model", "provider", "finish_reason")
        }
        summary[role]["cost_usd"] = round(
            sum((r.get("usage") or {}).get("cost") or 0.0 for r in records), 4
        )
    return summary


def original_run(run: Path) -> dict:
    with (run / "results.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    good = [row for row in rows if row["request_error"] is None]
    return finish(
        run,
        [(row["question_id"], row["axis"], float(row["passed"])) for row in good],
        [row["question_id"] for row in rows if row["request_error"] is not None],
        [{"model": row["call"], "judge": row["judge_call"]} for row in good],
        sum(not (row["response"] or "").strip() for row in good),
    )


def harbor_run(run: Path) -> dict:
    trials = sorted(run.glob("multichallenge__*/")) or sorted(
        run.glob("*/multichallenge__*/")
    )
    if len({trial.parent for trial in trials}) != 1:
        raise SystemExit(f"{run}: expected the trials of exactly one job")
    scores, invalid, calls, empty = [], [], [], 0
    for trial in trials:
        result_path = trial / "result.json"
        result = json.loads(result_path.read_text()) if result_path.is_file() else {}
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        exception = result.get("exception_info")
        if exception or rewards.get("reward") is None:
            kind = (exception or {}).get("exception_type")
            invalid.append({"trial": trial.name, "exception": kind})
            continue
        details = json.loads(
            (trial / "verifier" / "multichallenge_result.json").read_text(
                encoding="utf-8"
            )
        )
        scores.append(
            (details["question_id"], details["axis"], float(rewards["reward"]))
        )
        empty += details.get("not_judged") == "empty reply"
        # Only the parity agent writes llm_call.json.
        call_file = trial / "agent" / "llm_call.json"
        calls.append(
            {
                "model": json.loads(call_file.read_text())
                if call_file.is_file()
                else None,
                "judge": {
                    "served_model": details.get("judge_model"),
                    "provider": details.get("judge_provider"),
                    "finish_reason": details.get("not_judged", "judged"),
                    "usage": details.get("judge_usage"),
                },
            }
        )
    return finish(run, scores, invalid, calls, empty)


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
