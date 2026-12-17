"""Summarise MMLU-Pro parity runs: per-run accuracy, mean +/- sample SEM, overlap.

    python aggregate.py \
        --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

An original-side run directory is what ``run_original.py`` writes
(``results.jsonl``). A Harbor run directory is a job directory (one
``mmlu-pro__NNNNN__*`` directory per trial); a directory holding exactly one
job directory is also accepted. Accuracy is reported in percent.

A Harbor trial without a verifier reward (for example an environment or
verifier error) is listed under ``invalid_trials`` and left out of ``n``, so it
is never counted as a wrong answer. A run with fewer scored questions than
``--expected`` (default 420, the parity subset) is reported as incomplete, and
the range overlap is only computed when every run is complete.
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def original_run(run_dir: Path) -> dict:
    with (run_dir / "results.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {
        "run": str(run_dir),
        "n": len(rows),
        "correct": sum(bool(row["correct"]) for row in rows),
        "request_failed": sum(bool(row["request_failed"]) for row in rows),
        "no_letter_extracted": sum(
            row["pred"] is None and not row["request_failed"] for row in rows
        ),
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


def harbor_run(job_dir: Path) -> dict:
    trials = sorted(job_dir.glob("mmlu-pro__*/"))
    if not trials:
        (job_dir,) = [path for path in job_dir.iterdir() if path.is_dir()]
        trials = sorted(job_dir.glob("mmlu-pro__*/"))
    summary = {
        "run": str(job_dir),
        "n": 0,
        "correct": 0,
        "request_failed": 0,
        "no_letter_extracted": 0,
        "exceptions": 0,
        "invalid_trials": [],
        "cost_usd": 0.0,
    }
    providers: collections.Counter[str] = collections.Counter()
    finish_reasons: collections.Counter[str] = collections.Counter()
    for trial in trials:
        result_path = trial / "result.json"
        if not result_path.is_file():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        summary["exceptions"] += bool(result.get("exception_info"))
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        if rewards.get("reward") is None:
            exception = result.get("exception_info") or {}
            summary["invalid_trials"].append(
                {"trial": trial.name, "exception": exception.get("exception_type")}
            )
            continue
        summary["n"] += 1
        summary["correct"] += rewards.get("reward") == 1.0
        call = trial / "agent" / "mmlu_pro_llm_call.json"
        if call.is_file():
            log = json.loads(call.read_text(encoding="utf-8"))
            summary["request_failed"] += bool(log.get("error"))
            summary["no_letter_extracted"] += (
                not log.get("error") and log.get("extracted") is None
            )
            providers[str(log.get("provider"))] += 1
            finish_reasons[str(log.get("finish_reason"))] += 1
        summary["cost_usd"] += (result.get("agent_result") or {}).get("cost_usd") or 0.0
    summary["cost_usd"] = round(summary["cost_usd"], 4)
    summary["providers"] = dict(providers.most_common())
    summary["finish_reasons"] = dict(finish_reasons.most_common())
    return summary


def summarise(runs: list[dict], expected: int) -> dict:
    scores = [round(100 * run["correct"] / run["n"], 4) if run["n"] else 0.0 for run in runs]
    incomplete = [run["run"] for run in runs if run["n"] != expected]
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
        "--expected",
        type=int,
        default=420,
        help="scored questions each run should have (420 for the parity subset)",
    )
    args = parser.parse_args()

    report: dict = {
        "original_runs": [original_run(path) for path in args.original],
        "harbor_runs": [harbor_run(path) for path in args.harbor],
    }
    for side in ("original", "harbor"):
        if report[f"{side}_runs"]:
            report[side] = summarise(report[f"{side}_runs"], args.expected)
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
