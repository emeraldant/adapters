"""Original-side parity run for the MATH-Vision adapter.

Runs upstream's own request and scoring code from a checkout of
https://github.com/mathllm/MATH-V at commit
96ba562222af7a3206b6c3cdd0cd63df1e963971:

* ``models/GPT4V.py`` ``process_example_mergedimg`` builds the prompt and the
  request for each problem (imported, not edited);
* ``evaluation/evaluate.py`` ``evaluate`` scores the responses (imported, not
  edited), in one call over the whole run.

``GPT4V.py`` does not run as released, so this script supplies what is missing
or fixed in it, from the outside:

* ``id2mergedpath`` and ``api_key`` are used but never defined there;
* the released ``data/*.jsonl`` files have ``image`` (the merged image) but no
  ``images`` list, whose length the function asserts;
* the endpoint, model and token limit are hardcoded
  (``gpt-4-vision-preview``, 4096). ``requests.post`` is replaced by a function
  that sends the payload upstream built to ``--api-base`` with ``--model`` and
  ``--max-tokens``, and retries a failed request twice.

Problems run in a thread pool (upstream is sequential). A request that gets no
response is recorded with ``request_error`` and left out of the score.
``--retry-failed`` sends only those problems of an earlier run again, keeps its
other responses and scores the whole run again. A response with no text (the reasoning
used the whole token limit) is scored as wrong. A reply without a message (no or
empty ``choices``) counts as no response.

``evaluate.py`` runs here as released, in this process: unlike the tasks'
verifier it calls Python's ``eval`` on text from the responses, with no time or
memory limit. Run this script in a container or another disposable environment.

    git clone https://github.com/mathllm/MATH-V && \
        git -C MATH-V checkout 96ba562222af7a3206b6c3cdd0cd63df1e963971
    pip install -r requirements-original.txt
    OPENAI_API_KEY=... python run_original.py --upstream-dir MATH-V \
        --output-dir out/run1 --model anthropic/claude-haiku-5.5-20261007 \
        --api-base https://openrouter.ai/api/v1 --max-tokens 4096
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

MAX_RETRIES = 2


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Transport:
    """Stands in for the ``requests`` module inside upstream's GPT4V.py."""

    def __init__(self, api_base: str, model: str, max_tokens: int):
        self.url = api_base.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens = model, max_tokens

    def post(self, url, headers, json):  # upstream passes json=
        payload = {**json, "model": self.model, "max_tokens": self.max_tokens}
        for attempt in range(MAX_RETRIES + 1):
            last = attempt == MAX_RETRIES
            try:
                response = requests.post(
                    self.url, headers=headers, json=payload, timeout=900
                )
            except requests.RequestException:
                if last:
                    raise
            else:
                code = response.status_code
                if last or not (code in (408, 409, 429) or code >= 500):
                    response.raise_for_status()
                    body = response.json()
                    if not (body.get("choices") or [{}])[0].get("message"):
                        raise RuntimeError(f"no message in response: {str(body)[:500]}")
                    return _Body(body)
            time.sleep(min(0.5 * 2**attempt, 8.0))
        raise RuntimeError("unreachable")


class _Body:
    def __init__(self, body: dict):
        self.body = body

    def json(self) -> dict:
        return self.body


def load_upstream(upstream_dir: Path, transport: Transport, api_key: str):
    """Import upstream's GPT4V.py and fill in the names it leaves undefined."""
    module = load_module("mathv_gpt4v", upstream_dir / "models" / "GPT4V.py")
    images = upstream_dir / "images"
    module.api_key = api_key
    module.requests = transport
    module.id2mergedpath = lambda question_id: str(images / f"{question_id}.jpg")
    return module


def ask(module, example: dict) -> dict:
    n_tags = (example["question"] + "".join(example["options"])).count("<image")
    # Upstream asserts one entry per image tag but only uses the merged image.
    example = {**example, "images": [{"path": example["image"]}] * n_tags}
    # Upstream copies the image to working/gpt4v/input.jpg under img_folder;
    # a separate folder per problem keeps parallel requests apart.
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "working" / "gpt4v").mkdir(parents=True)
        return module.process_example_mergedimg(example, img_folder=folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="testmini", choices=("test", "testmini"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Ask only the problems of --output-dir that got no response",
    )
    cli = parser.parse_args()
    upstream_dir, output_dir = cli.upstream_dir.resolve(), cli.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with (upstream_dir / "data" / f"{cli.split}.jsonl").open(
        encoding="utf-8"
    ) as handle:
        examples = [json.loads(line) for line in handle][: cli.limit]
    transport = Transport(cli.api_base, cli.model, cli.max_tokens)
    # GPT4V.py changes the working directory when imported.
    module = load_upstream(upstream_dir, transport, os.environ[cli.api_key_env])

    def run_one(example: dict) -> dict:
        row = {"id": example["id"], "response": "", "request_error": None}
        try:
            body = ask(module, example)
        except Exception as exc:  # noqa: BLE001
            return {**row, "request_error": repr(exc)}
        choice = body["choices"][0]
        return {
            **row,
            "response": choice["message"].get("content") or "",
            "served_model": body.get("model"),
            "provider": body.get("provider"),
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"),
        }

    results = output_dir / "results.jsonl"
    kept = {}
    if cli.retry_failed:
        lines = results.read_text(encoding="utf-8").split("\n")
        earlier = [json.loads(line) for line in lines if line]
        kept = {row["id"]: row for row in earlier if row["request_error"] is None}
    with ThreadPoolExecutor(max_workers=cli.workers) as pool:
        rows = list(pool.map(lambda e: kept.get(e["id"]) or run_one(e), examples))

    # evaluate.py reads ./data/test.jsonl when imported and adds model_answer
    # and correct to every line of the answer file.
    failed = [row for row in rows if row["request_error"] is not None]
    answered = [row for row in rows if row["request_error"] is None]
    results.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in answered),
        encoding="utf-8",
    )
    os.chdir(upstream_dir)
    sys.path.insert(0, str(upstream_dir / "evaluation"))
    load_module("mathv_evaluate", upstream_dir / "evaluation" / "evaluate.py").evaluate(
        str(results), True
    )
    with results.open("a", encoding="utf-8") as handle:
        for row in failed:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    scored = [
        json.loads(line)
        for line in results.read_text(encoding="utf-8").split("\n")
        if line
    ][: len(answered)]
    correct = sum(bool(row["correct"]) for row in scored)
    summary = {
        "model": cli.model,
        "api_base": cli.api_base,
        "max_tokens": cli.max_tokens,
        "workers": cli.workers,
        "split": cli.split,
        "questions": len(rows),
        "n": len(scored),
        "correct": correct,
        "accuracy": correct / len(scored) if scored else None,
        "request_failed": len(failed),
        "empty_responses": sum(not row["response"].strip() for row in scored),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
