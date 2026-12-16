"""Paired breakdown of request failures and empty completions in IFBench parity runs.

    python error_breakdown.py --data-file IFBench_test.jsonl \
        --original out/run1 out/run2 out/run3 \
        --harbor jobs/<job1> jobs/<job2> jobs/<job3>

Runs are paired by position (round 1 = first original run and first Harbor
run). For each round it reports, per side, the prompts whose request failed
(transport error, stored as an empty response on both sides) and the prompts
that returned no answer text without a request error (usually because the
model reached the token limit). It then recomputes prompt-level loose accuracy with only the
pairs in which either side had a request failure removed. Empty responses
without a request error stay in on both sides.
"""

from __future__ import annotations

import argparse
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


def original_run(run_dir: Path, key_of: dict[str, int]) -> dict[int, dict]:
    """key -> {passed, empty, failed} for one upstream run directory."""
    loose = _jsonl(_one(run_dir / "eval", "*eval_results_loose.jsonl"))
    responses = {r["prompt"]: r for r in _jsonl(_one(run_dir, "*responses.jsonl"))}
    failed = {
        int(m.group(1))
        for m in re.finditer(
            r"^\s*- Key (\d+):", (run_dir / "generate.log").read_text(), re.MULTILINE
        )
    }
    out = {}
    for row in loose:
        key = key_of[row["prompt"]]
        text = responses[row["prompt"]].get("response") or ""
        out[key] = {
            "passed": bool(row["follow_all_instructions"]),
            "empty": not text.strip(),
            "failed": key in failed,
        }
    return out


def harbor_run(job_dir: Path) -> dict[int, dict]:
    """key -> {passed, empty, failed} for one Harbor job directory."""
    trials = sorted(job_dir.glob("ifbench__*__*"))
    if not trials:
        job_dir = _one(job_dir, "*/")
        trials = sorted(job_dir.glob("ifbench__*__*"))
    out = {}
    for trial in trials:
        key = int(trial.name.split("__")[1])
        call = json.loads((trial / "agent" / "ifbench_llm_call.json").read_text())
        response = trial / "agent" / "response.txt"
        text = (
            response.read_text(encoding="utf-8", errors="replace")
            if response.is_file()
            else ""
        )
        reward = float((trial / "verifier" / "reward.txt").read_text().strip())
        out[key] = {
            "passed": reward == 1.0,
            "empty": not text.strip(),
            "failed": bool(call.get("error")),
        }
    return out


def _pct(run: dict[int, dict], keys: set[int]) -> float:
    return 100.0 * sum(run[k]["passed"] for k in keys) / len(keys)


def _mean_sem(values: list[float]) -> str:
    sem = statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.2f} +/- {sem:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data-file",
        type=Path,
        required=True,
        help="IFBench_test.jsonl (maps prompts to keys)",
    )
    parser.add_argument("--original", nargs="+", type=Path, required=True)
    parser.add_argument("--harbor", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    if len(args.original) != len(args.harbor):
        raise SystemExit("need the same number of original and Harbor runs")

    key_of = {row["prompt"]: int(row["key"]) for row in _jsonl(args.data_file)}

    rounds, all_o, all_h, kept_o, kept_h = [], [], [], [], []
    for index, (o_dir, h_dir) in enumerate(zip(args.original, args.harbor), 1):
        o, h = original_run(o_dir, key_of), harbor_run(h_dir)
        if set(o) != set(h):
            raise SystemExit(
                f"round {index}: the two sides do not cover the same prompts"
            )
        keys = set(o)
        o_failed = sorted(k for k in keys if o[k]["failed"])
        h_failed = sorted(k for k in keys if h[k]["failed"])
        kept = keys - set(o_failed) - set(h_failed)
        all_o.append(_pct(o, keys))
        all_h.append(_pct(h, keys))
        kept_o.append(_pct(o, kept))
        kept_h.append(_pct(h, kept))
        rounds.append(
            {
                "round": index,
                "pairs": len(keys),
                "original_request_failures": o_failed,
                "harbor_request_failures": h_failed,
                "original_empty_without_request_error": sum(
                    o[k]["empty"] and not o[k]["failed"] for k in keys
                ),
                "harbor_empty_without_request_error": sum(
                    h[k]["empty"] and not h[k]["failed"] for k in keys
                ),
                "both_empty_without_request_error": sum(
                    o[k]["empty"]
                    and h[k]["empty"]
                    and not o[k]["failed"]
                    and not h[k]["failed"]
                    for k in keys
                ),
                "failed_requests_scored_as_pass": sum(o[k]["passed"] for k in o_failed)
                + sum(h[k]["passed"] for k in h_failed),
                "all_pairs": {
                    "original": round(all_o[-1], 4),
                    "harbor": round(all_h[-1], 4),
                },
                "pairs_without_request_failures": len(kept),
                "without_request_failures": {
                    "original": round(kept_o[-1], 4),
                    "harbor": round(kept_h[-1], 4),
                },
            }
        )
    print(
        json.dumps(
            {
                "rounds": rounds,
                "all_pairs": {"original": _mean_sem(all_o), "harbor": _mean_sem(all_h)},
                "without_request_failures": {
                    "original": _mean_sem(kept_o),
                    "harbor": _mean_sem(kept_h),
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
