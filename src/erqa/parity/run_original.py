"""Original-side parity run for the ERQA adapter.

Runs ``main()`` of upstream ``eval_harness.py``, imported unedited from a
checkout of https://github.com/embodiedreasoning/ERQA at commit
5bba488252c5b345a43335bfb9239b6bf12bd91c, with ``--api openai``. Upstream
parses the record, interleaves text and images, sends the request and scores
the response. The endpoint comes from ``OPENAI_BASE_URL``, which the OpenAI
client reads itself.

Upstream is sequential and prints its results. To run in parallel and keep one
result per question, this script writes each TFRecord record to its own file
and calls ``main()`` once per file in a pool of processes. Two functions of the
imported module are wrapped:

* ``query_openai`` is called as is; its response is recorded, and a response
  whose content is None becomes an empty string. Upstream's ``main()`` would
  raise on None and end the run; here the question scores 0.
* ``print_summary`` is called as is, and its totals are recorded.

A question whose request got no response is not counted by upstream. It is
recorded with ``request_error`` and left out of the score. ``--retry-failed``
sends only those questions of an earlier run again and keeps its other rows.

    git clone https://github.com/embodiedreasoning/ERQA && \
        git -C ERQA checkout 5bba488252c5b345a43335bfb9239b6bf12bd91c
    pip install -r requirements-original.txt
    OPENAI_API_KEY=... OPENAI_BASE_URL=https://openrouter.ai/api/v1 \
        python run_original.py --upstream-dir ERQA --output-dir out/run1 \
        --model anthropic/claude-haiku-5.5-20261007 --max-tokens 4096
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing
import os
import struct
import sys
import tempfile
from pathlib import Path

_state: dict = {}


def split_records(path: Path) -> list[bytes]:
    """Raw TFRecord frames (length, checksums and payload) of ``path``."""
    data = path.read_bytes()
    frames, pos = [], 0
    while pos < len(data):
        (size,) = struct.unpack_from("<Q", data, pos)
        end = pos + 12 + size + 4
        frames.append(data[pos:end])
        pos = end
    return frames


def init_worker(upstream_dir: str, model: str, max_tokens: int) -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    sys.path.insert(0, upstream_dir)
    import eval_harness as upstream

    query_openai, print_summary = upstream.query_openai, upstream.print_summary

    def recording_query(*args, **kwargs):
        response, client_index = query_openai(*args, **kwargs)
        if response is not None:
            message = response.choices[0].message
            _state["body"] = response.model_dump()
            if message.content is None:
                message.content = ""
        return response, client_index

    def recording_summary(total, correct, *args):
        _state["total"], _state["correct"] = total, correct
        print_summary(total, correct, *args)

    upstream.query_openai = recording_query
    upstream.print_summary = recording_summary
    _state.update(upstream=upstream, model=model, max_tokens=max_tokens)


def run_one(job: tuple[int, bytes]) -> dict:
    index, frame = job
    for key in ("body", "total", "correct"):
        _state.pop(key, None)
    output = io.StringIO()
    with tempfile.NamedTemporaryFile(suffix=".tfrecord") as handle:
        handle.write(frame)
        handle.flush()
        sys.argv = [
            "eval_harness.py",
            *("--api", "openai", "--model", _state["model"], "--num_examples", "1"),
            *(
                "--max_tokens",
                str(_state["max_tokens"]),
                "--tfrecord_path",
                handle.name,
            ),
        ]
        with contextlib.redirect_stdout(output):
            _state["upstream"].main()
    body = _state.get("body")
    row = {"index": index, "request_error": None, "correct": None, "response": ""}
    if body is None or _state.get("total") != 1:
        row["request_error"] = output.getvalue()[-2000:] or "no response"
        return row
    choice = body["choices"][0]
    row.update(
        correct=_state["correct"] == 1,
        response=choice["message"].get("content") or "",
        served_model=body.get("model"),
        provider=body.get("provider"),
        finish_reason=choice.get("finish_reason"),
        usage=body.get("usage"),
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Rerun only the questions of --output-dir that got no response",
    )
    cli = parser.parse_args()
    upstream_dir = cli.upstream_dir.resolve()
    jobs = list(enumerate(split_records(upstream_dir / "data" / "erqa.tfrecord")))
    jobs = jobs[: cli.limit]
    results, kept = cli.output_dir / "results.jsonl", []
    if cli.retry_failed:
        earlier = [json.loads(line) for line in results.open(encoding="utf-8")]
        kept = [row for row in earlier if row["request_error"] is None]
        done = {row["index"] for row in kept}
        jobs = [job for job in jobs if job[0] not in done]

    context = multiprocessing.get_context("spawn")
    with context.Pool(
        cli.workers, init_worker, (str(upstream_dir), cli.model, cli.max_tokens)
    ) as pool:
        rows = kept + pool.map(run_one, jobs, chunksize=1)
    rows.sort(key=lambda row: row["index"])

    cli.output_dir.mkdir(parents=True, exist_ok=True)
    with results.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    scored = [row for row in rows if row["request_error"] is None]
    correct = sum(row["correct"] for row in scored)
    summary = {
        "model": cli.model,
        "api_base": os.environ.get("OPENAI_BASE_URL"),
        "max_tokens": cli.max_tokens,
        "workers": cli.workers,
        "questions": len(rows),
        "n": len(scored),
        "correct": correct,
        "accuracy": correct / len(scored) if scored else None,
        "request_failed": len(rows) - len(scored),
        "empty_responses": sum(not row["response"].strip() for row in scored),
    }
    (cli.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
