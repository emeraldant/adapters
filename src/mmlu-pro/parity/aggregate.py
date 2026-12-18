"""Summarise MMLU-Pro parity runs: per-run accuracy, mean +/- sample SEM, overlap.

    python aggregate.py \
        --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

An original-side run directory is what ``run_original.py`` writes
(``results.jsonl``). A Harbor run directory is a job directory (one
``mmlu-pro__NNNNN__*`` directory per trial); a directory holding exactly one
job directory is also accepted. Accuracy is reported in percent.

A Harbor trial with an exception or without a verifier reward (an
environment, agent-request or verifier error) is listed under
``invalid_trials`` and left out of ``n``, so it is never counted as a wrong
answer. On the original side, a row whose request got no response is listed
under ``invalid_rows`` and left out of ``n`` the same way; a response that came
back with no answer text (``finish_reason`` "length") is scored as wrong.

Every run is checked against the question ids in ``--question-ids`` (default:
``parity_question_ids.txt`` next to this script): the ids that have no scored
result (``missing_ids``), scored ids outside the list (``unexpected_ids``) and
ids scored more than once (``duplicate_ids``) are reported. A run is complete
only when every listed id has exactly one scored result and there is nothing
else, and the range overlap is only computed when every run is complete.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

DEFAULT_IDS = Path(__file__).resolve().parent / "parity_question_ids.txt"


def _request_failed(row: dict) -> bool:
    """True when the original-side request got no response at all."""
    if "request_error" in row:
        return row["request_error"] is not None
    # Rows written before run_original.py recorded request_error: upstream's
    # single_request also reported a response with content None as failed, but
    # such a row has the finish_reason of the response it did get.
    return bool(row["request_failed"]) and row.get("finish_reason") is None


def check_ids(summary: dict, scored_ids: list[int], expected: set[int]) -> None:
    counts = collections.Counter(scored_ids)
    summary["missing_ids"] = sorted(expected - set(counts))
    summary["unexpected_ids"] = sorted(set(counts) - expected)
    summary["duplicate_ids"] = sorted(i for i, c in counts.items() if c > 1)
    summary["complete"] = not (
        summary["missing_ids"] or summary["unexpected_ids"] or summary["duplicate_ids"]
    )


def original_run(run_dir: Path, expected: set[int]) -> dict:
    with (run_dir / "results.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    invalid = [row for row in rows if _request_failed(row)]
    scored = [row for row in rows if not _request_failed(row)]
    summary = {
        "run": str(run_dir),
        "n": len(scored),
        "correct": sum(bool(row["correct"]) for row in scored),
        "invalid_rows": [
            {"question_id": row["question_id"], "error": row.get("request_error")}
            for row in invalid
        ],
        "no_letter_extracted": sum(row["pred"] is None for row in scored),
        "providers": dict(
            collections.Counter(str(row.get("provider")) for row in rows).most_common()
        ),
        "finish_reasons": dict(
            collections.Counter(str(row.get("finish_reason")) for row in rows).most_common()
        ),
        "cost_usd": round(
            sum((row.get("usage") or {}).get("cost") or 0.0 for row in rows), 4
        ),
    }
    check_ids(summary, [int(row["question_id"]) for row in scored], expected)
    return summary


def harbor_run(job_dir: Path, expected: set[int]) -> dict:
    trials = sorted(job_dir.glob("mmlu-pro__*/"))
    if not trials:
        (job_dir,) = [path for path in job_dir.iterdir() if path.is_dir()]
        trials = sorted(job_dir.glob("mmlu-pro__*/"))
    summary = {
        "run": str(job_dir),
        "n": 0,
        "correct": 0,
        "no_letter_extracted": 0,
        "exceptions": 0,
        "invalid_trials": [],
        "cost_usd": 0.0,
    }
    providers: collections.Counter[str] = collections.Counter()
    finish_reasons: collections.Counter[str] = collections.Counter()
    scored_ids: list[int] = []
    for trial in trials:
        result_path = trial / "result.json"
        if not result_path.is_file():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        summary["exceptions"] += bool(result.get("exception_info"))
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        if rewards.get("reward") is None or result.get("exception_info"):
            exception = result.get("exception_info") or {}
            summary["invalid_trials"].append(
                {"trial": trial.name, "exception": exception.get("exception_type")}
            )
            continue
        summary["n"] += 1
        summary["correct"] += rewards.get("reward") == 1.0
        scored_ids.append(int(trial.name.split("__")[1]))
        call = trial / "agent" / "mmlu_pro_llm_call.json"
        if call.is_file():
            log = json.loads(call.read_text(encoding="utf-8"))
            summary["no_letter_extracted"] += log.get("extracted") is None
            providers[str(log.get("provider"))] += 1
            finish_reasons[str(log.get("finish_reason"))] += 1
        summary["cost_usd"] += (result.get("agent_result") or {}).get("cost_usd") or 0.0
    summary["cost_usd"] = round(summary["cost_usd"], 4)
    summary["providers"] = dict(providers.most_common())
    summary["finish_reasons"] = dict(finish_reasons.most_common())
    check_ids(summary, scored_ids, expected)
    return summary


def summarise(runs: list[dict]) -> dict:
    scores = [round(100 * run["correct"] / run["n"], 4) if run["n"] else 0.0 for run in runs]
    incomplete = [run["run"] for run in runs if not run["complete"]]
    out: dict = {"runs": scores, "complete": not incomplete, "incomplete_runs": incomplete}
    if len(scores) >= 2:
        mean = statistics.mean(scores)
        sem = statistics.stdev(scores) / len(scores) ** 0.5
        out.update(mean=mean, sample_sem=sem, reported=f"{mean:.2f} ± {sem:.2f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", nargs="*", type=Path, default=[])
    parser.add_argument("--harbor", nargs="*", type=Path, default=[])
    parser.add_argument(
        "--question-ids",
        type=Path,
        default=DEFAULT_IDS,
        help="question ids each run should score once (default: the parity subset)",
    )
    args = parser.parse_args()
    expected = {int(line) for line in args.question_ids.read_text().split()}

    report: dict = {
        "expected_questions": len(expected),
        "original_runs": [original_run(path, expected) for path in args.original],
        "harbor_runs": [harbor_run(path, expected) for path in args.harbor],
    }
    for side in ("original", "harbor"):
        if report[f"{side}_runs"]:
            report[side] = summarise(report[f"{side}_runs"])
    if "original" in report and "harbor" in report:
        if report["original"]["complete"] and report["harbor"]["complete"]:
            original, harbor = report["original"]["runs"], report["harbor"]["runs"]
            report["ranges_overlap"] = max(original) >= min(harbor) and max(
                harbor
            ) >= min(original)
        else:
            report["ranges_overlap"] = None
            report["note"] = "overlap not computed: at least one run is incomplete"
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
