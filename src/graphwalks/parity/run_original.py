"""Original-side parity run for the GraphWalks adapter, without Harbor.

GraphWalks has no published runner. Its dataset card
(https://huggingface.co/datasets/openai/graphwalks) defines the evaluation: the
``prompt`` column is supplied to the model as a user message, and the card's
two code blocks extract and grade the answer. This script does that. It

* reads the prompts and answers straight from the parquet file,
* sends each prompt as the only user message with the OpenAI client,
* takes the two code blocks out of the card itself (the README.md of the pinned
  revision, checked by SHA-256) and executes them unedited on each response.

It shares no code with the adapter. It uses every fifth question (0, 5, 10,
...), as ``graphwalks --split parity`` does.

A question whose request failed after the client's retries is recorded with
``request_error`` and left out of the score; rerun it before reporting a run.

    pip install -r requirements-original.txt
    OPENAI_API_KEY=... OPENAI_BASE_URL=https://openrouter.ai/api/v1 \
        python run_original.py --data-dir data --output-dir out/run1 \
        --model anthropic/claude-haiku-5.5-20261007 --max-tokens 16384
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import textwrap
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from openai import OpenAI

REVISION = "be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7"
BASE_URL = f"https://huggingface.co/datasets/openai/graphwalks/resolve/{REVISION}"
FILES = {
    "README.md": "c217a1631115f8188a804b16e9fc5bb4f8cb4dde92a49bc47ea8de504d3d4ca9",
    "graphwalks_128k_and_shorter.parquet": (
        "54036036c91d8e04bb2a5fcd9e36f8e2a852cacece5dfc2b1ee40e3a6182b516"
    ),
}


def fetch(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = data_dir / name
        if not path.is_file():
            urllib.request.urlretrieve(f"{BASE_URL}/{name}", path)  # noqa: S310
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"{path}: SHA-256 is {digest}, expected {expected}")


def load_grader(card: str):
    """Return ``grade(response, answer_nodes)`` made of the card's code blocks."""
    extraction, grading = re.findall(r"```python\n(.*?)```", card, re.DOTALL)
    namespace: dict = {"re": re}
    exec(textwrap.dedent(extraction), namespace)  # noqa: S102
    method = namespace["get_list"]  # written as a method, so it takes self
    code = compile(grading, "dataset-card", "exec")

    def grade(response: str, answer_nodes: list[str]) -> dict:
        scope = {
            "get_list": lambda text: method(None, text),
            "response": response,
            "answer_nodes": answer_nodes,
        }
        exec(code, scope)  # noqa: S102
        return {key: scope[key] for key in ("f1", "precision", "recall")} | {
            "failed_to_parse": scope["failed_to_parse"]
        }

    return grade


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    fetch(args.data_dir)
    grade = load_grader((args.data_dir / "README.md").read_text(encoding="utf-8"))
    table = pq.read_table(args.data_dir / "graphwalks_128k_and_shorter.parquet")
    questions = [*enumerate(table.to_pylist())][::5][: args.limit]
    client = OpenAI(timeout=900)  # default of 2 retries

    def run_one(question: tuple[int, dict]) -> dict:
        index, row = question
        out = {
            "index": index,
            "problem_type": row["problem_type"],
            "prompt_chars": len(row["prompt"]),
            "prompt_sha256": hashlib.sha256(row["prompt"].encode()).hexdigest(),
            "request_error": None,
        }
        try:
            body = client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": row["prompt"]}],
                max_tokens=args.max_tokens,
            ).model_dump()
            choice = body["choices"][0]
        except Exception as exc:  # noqa: BLE001
            return out | {"request_error": repr(exc)}
        response = choice["message"].get("content") or ""
        return (
            out
            | grade(response, row["answer_nodes"])
            | {
                "response": response,
                "served_model": body.get("model"),
                "provider": body.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "usage": body.get("usage"),
            }
        )

    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_one, questions))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    scored = [row for row in rows if row["request_error"] is None]
    summary = {
        "model": args.model,
        "api_base": os.environ.get("OPENAI_BASE_URL"),
        "max_tokens": args.max_tokens,
        "workers": args.workers,
        "n": len(scored),
        "mean_f1": sum(row["f1"] for row in scored) / len(scored) if scored else None,
        "request_failed": len(rows) - len(scored),
        "failed_to_parse": sum(row["failed_to_parse"] for row in scored),
        "cut_off": sum(row["finish_reason"] == "length" for row in scored),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
