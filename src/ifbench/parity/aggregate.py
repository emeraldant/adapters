"""Summarise IFBench parity runs: per-run scores, mean +/- sample SEM, overlap.

    python aggregate.py \
        --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

An original-side run directory is what ``run_original.sh`` writes
(``responses.jsonl``, ``generate.log`` and ``eval/*eval_results_{loose,strict}.jsonl``). A Harbor
run directory is a job directory (it contains one ``ifbench__NNN__*`` directory
per trial); a directory holding exactly one job directory is also accepted.

The score is prompt-level loose accuracy in percent: the share of prompts for
which every instruction is followed under the loose criterion.
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
from pathlib import Path


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"expected one {pattern} in {directory}, found {len(matches)}")
    return matches[0]


def original_run(run_dir: Path) -> dict:
    responses = _jsonl(_one(run_dir, "*responses.jsonl"))
    loose = _jsonl(_one(run_dir / "eval", "*eval_results_loose.jsonl"))
    strict = _jsonl(_one(run_dir / "eval", "*eval_results_strict.jsonl"))
    return {
        "run": str(run_dir),
        "n": len(loose),
        "loose_pass": sum(bool(r["follow_all_instructions"]) for r in loose),
        "strict_pass": sum(bool(r["follow_all_instructions"]) for r in strict),
        "empty_responses": sum(
            1 for r in responses if not (r.get("response") or "").strip()
        ),
        "api_errors": _logged_errors(run_dir / "generate.log"),
    }


def _logged_errors(log: Path) -> int | None:
    """Failed requests as printed by upstream generate_responses.py ("Errors: N").

    Upstream stores an empty response for a failed request, so these are also
    counted in ``empty_responses``. ``None`` means the log is not there.
    """
    if not log.is_file():
        return None
    match = re.search(
        r"^Errors: (\d+)",
        log.read_text(encoding="utf-8", errors="replace"),
        re.MULTILINE,
    )
    return int(match.group(1)) if match else 0


def harbor_run(job_dir: Path) -> dict:
    trials = sorted(job_dir.glob("ifbench__*/"))
    if not trials:
        job_dir = _one(job_dir, "*/")
        trials = sorted(job_dir.glob("ifbench__*/"))
    summary = {
        "run": str(job_dir),
        "n": 0,
        "loose_pass": 0,
        "strict_pass": 0,
        "empty_responses": 0,
        "exceptions": 0,
        "invalid_trials": [],
        "api_errors": 0,
        "cost_usd": 0.0,
    }
    providers: collections.Counter[str] = collections.Counter()
    finish_reasons: collections.Counter[str] = collections.Counter()
    for trial in trials:
        result_path = trial / "result.json"
        result = (
            json.loads(result_path.read_text(encoding="utf-8"))
            if result_path.is_file()
            else {}
        )
        summary["exceptions"] += bool(result.get("exception_info"))
        rewards = (result.get("verifier_result") or {}).get("rewards") or {}
        if "reward" not in rewards:
            # No verifier result (for example RewardFileNotFoundError after a
            # verifier failure). Not a score of 0: kept out of n and listed.
            exception = (result.get("exception_info") or {}).get("exception_type")
            summary["invalid_trials"].append(
                {"trial": trial.name, "reason": exception or "no verifier reward"}
            )
            continue
        summary["n"] += 1
        summary["loose_pass"] += rewards["reward"] == 1.0
        details = trial / "verifier" / "ifbench_result.json"
        if details.is_file():
            strict = json.loads(details.read_text(encoding="utf-8"))
            summary["strict_pass"] += bool(strict.get("follow_all_instructions_strict"))
        response = trial / "agent" / "response.txt"
        if not response.is_file() or not response.read_text(encoding="utf-8").strip():
            summary["empty_responses"] += 1
        call = trial / "agent" / "ifbench_llm_call.json"
        if call.is_file():
            log = json.loads(call.read_text(encoding="utf-8"))
            summary["api_errors"] += bool(log.get("error"))
            providers[str(log.get("provider"))] += 1
            finish_reasons[str(log.get("finish_reason"))] += 1
        summary["cost_usd"] += (result.get("agent_result") or {}).get("cost_usd") or 0.0
    summary["cost_usd"] = round(summary["cost_usd"], 4)
    summary["providers"] = dict(providers.most_common())
    summary["finish_reasons"] = dict(finish_reasons.most_common())
    return summary


def summarise(runs: list[dict], expected: int) -> dict:
    """Per-run scores over scored trials, and whether every run is complete.

    A run is complete when it has ``expected`` scored prompts and no invalid
    trial. Scores of incomplete runs are still listed, but ``complete`` is
    false and the caller does not compute range overlap from them.
    """
    scores = [
        round(100 * run["loose_pass"] / run["n"], 4) if run["n"] else None
        for run in runs
    ]
    incomplete = [
        {
            "run": run["run"],
            "scored": run["n"],
            "expected": expected,
            "invalid_trials": len(run.get("invalid_trials", [])),
        }
        for run in runs
        if run["n"] != expected or run.get("invalid_trials")
    ]
    out: dict = {"runs": scores, "complete": not incomplete}
    if incomplete:
        out["incomplete_runs"] = incomplete
        return out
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
        "--expected", type=int, default=299, help="scored prompts a complete run has"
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
            report["ranges_overlap_note"] = (
                "not computed: at least one run is incomplete (see incomplete_runs)"
            )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
