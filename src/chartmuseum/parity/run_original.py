"""Original-side parity run for the ChartMuseum adapter.

Uses a checkout of https://github.com/Liyan06/ChartMuseum at commit
c3feaea144fecae71508add5570222dfc83ede6b:

* ``prompt.py`` ``QA_PROMPT``, "the question answering prompt we used for all
  models" (README), is sent with the chart image as one chat completion per
  question. Upstream does not publish the script that queried the models, so the
  request around the prompt is this script's: one user message with the image and
  then the text, the order in VLMEvalKit's port of the benchmark
  (https://github.com/open-compass/VLMEvalKit, ``vlmeval/dataset/chartmuseum.py``).
  The paper used temperature 0 for models that do not reason and 1 for those that
  do, and defaults for everything else; see ``--temperature``.
* ``evaluate.py`` ``AnswerEvaluator`` scores the responses (imported, not
  edited): it takes the short answer out of each response and asks the judge,
  gpt-4.1-mini-2025-04-14 at temperature 0, whether it matches the reference.

``evaluate.py`` always scores the whole split and loads the latest revision of
the dataset, so its ``load_dataset`` is replaced from the outside by a function
that returns the asked questions of the pinned revision. The judge's endpoint
is ``--api-base``, through the OPENAI_BASE_URL variable that upstream's client
library reads.

A request that gets no response, or that the provider blocks, is recorded with ``request_error`` and left out
of the score. ``--retry-failed`` sends only those questions of an earlier run
again, keeps its other responses and scores the whole run again. A response
with no text (the reasoning used the whole token limit) is scored as wrong.

    git clone https://github.com/Liyan06/ChartMuseum && \
        git -C ChartMuseum checkout c3feaea144fecae71508add5570222dfc83ede6b
    pip install -r requirements-original.txt
    OPENAI_API_KEY=... python run_original.py --upstream-dir ChartMuseum \
        --output-dir out/run1 --model openai/gpt-4.1-mini-2025-04-14 \
        --judge-model openai/gpt-4.1-mini-2025-04-14 \
        --api-base https://openrouter.ai/api/v1 --temperature 0
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET = "lytang/ChartMuseum"
DATASET_REVISION = "462d46deb187d8a40c5a9de4e69e14f1df982e58"
MAX_RETRIES = 2
MEDIA_TYPES = {".png": "image/png", ".jpeg": "image/jpeg"}
IDS_FILE = Path(__file__).resolve().parent / "parity_question_ids.txt"


def post_chat_completion(url: str, api_key: str, payload: dict) -> dict:
    import requests

    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(MAX_RETRIES + 1):
        last = attempt == MAX_RETRIES
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=900)
        except requests.RequestException:
            if last:
                raise
        else:
            code = response.status_code
            if last or not (code in (408, 409, 429) or code >= 500):
                response.raise_for_status()
                body = response.json()
                if "choices" not in body:
                    raise RuntimeError(f"no choices in response: {str(body)[:500]}")
                return body
        time.sleep(min(0.5 * 2**attempt, 8.0))
    raise RuntimeError("unreachable")


def blocked(choice: dict) -> bool:
    """The provider refused or broke off the request; this is no model answer."""
    return bool(choice.get("error")) or choice.get("finish_reason") in (
        "content_filter",
        "error",
    )


def build_payload(
    qa_prompt: str,
    model: str,
    max_tokens: int,
    temperature: float | None,
    question: str,
    image: Path,
) -> dict:
    encoded = base64.b64encode(image.read_bytes()).decode("ascii")
    url = f"data:{MEDIA_TYPES[image.suffix]};base64,{encoded}"
    text = qa_prompt.replace("[QUESTION]", question)
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": text},
    ]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def judge_usage(cache_dir: Path) -> dict:
    """Add up the usage that upstream's client library saved with each verdict."""
    total: collections.Counter = collections.Counter()
    for path in cache_dir.glob("*/responses_*.jsonl"):
        for line in path.read_text(encoding="utf-8").split("\n"):
            usage = (
                (json.loads(line).get("raw_response") or {}).get("usage")
                if line
                else None
            )
            for key in ("prompt_tokens", "completion_tokens", "cost"):
                total[key] += (usage or {}).get(key) or 0
    return dict(total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--judge-model", default="gpt-4.1-mini-2025-04-14")
    parser.add_argument("--api-base", default="https://api.openai.com/v1")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Default: not sent, so the API's default applies",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--ids-file",
        type=Path,
        default=IDS_FILE,
        help="Row numbers of the questions to ask (default: the parity subset)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Ask only the questions of --output-dir that got no response",
    )
    cli = parser.parse_args()
    api_key = os.environ["OPENAI_API_KEY"]
    # Read by upstream's client library (bespokelabs-curator) when imported.
    os.environ["OPENAI_BASE_URL"] = cli.api_base
    os.environ.setdefault("TELEMETRY_ENABLED", "false")

    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    sys.path.insert(0, str(cli.upstream_dir.resolve()))
    import evaluate  # upstream's evaluate.py
    import prompt  # upstream's prompt.py

    ids = [int(line) for line in cli.ids_file.read_text().split()][: cli.limit]
    questions = load_dataset(DATASET, revision=DATASET_REVISION, split="test")
    questions = questions.select(ids)
    root = Path(
        snapshot_download(
            DATASET,
            repo_type="dataset",
            revision=DATASET_REVISION,
            allow_patterns=sorted(set(questions["image"])),
        )
    )

    def ask(job: tuple[int, dict]) -> dict:
        index, example = job
        row = {"index": index, "response": "", "request_error": None}
        payload = build_payload(
            prompt.QA_PROMPT,
            cli.model,
            cli.max_tokens,
            cli.temperature,
            example["question"],
            root / example["image"],
        )
        url = cli.api_base.rstrip("/") + "/chat/completions"
        try:
            body = post_chat_completion(url, api_key, payload)
        except Exception as exc:  # noqa: BLE001
            return {**row, "request_error": repr(exc)}
        choice = body["choices"][0]
        if blocked(choice):
            return {**row, "request_error": f"blocked: {str(choice)[:500]}"}
        return {
            **row,
            "response": choice["message"].get("content") or "",
            "served_model": body.get("model"),
            "provider": body.get("provider"),
            "finish_reason": choice.get("finish_reason"),
            "usage": body.get("usage"),
        }

    cli.output_dir.mkdir(parents=True, exist_ok=True)
    results = cli.output_dir / "results.jsonl"
    kept = {}
    if results.exists() and not cli.retry_failed:
        parser.error(f"{results} exists; use --retry-failed or another --output-dir")
    if cli.retry_failed:
        lines = results.read_text(encoding="utf-8").split("\n")
        earlier = [json.loads(line) for line in lines if line]
        kept = {row["index"]: row for row in earlier if row["request_error"] is None}
    jobs = list(zip(ids, questions, strict=True))
    with ThreadPoolExecutor(max_workers=cli.workers) as pool:
        rows = list(pool.map(lambda job: kept.get(job[0]) or ask(job), jobs))

    def save() -> None:
        text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        results.write_text(text, encoding="utf-8")

    save()  # before scoring, so that a judge failure loses no response
    positions = [i for i, row in enumerate(rows) if row["request_error"] is None]
    if not positions:
        raise SystemExit(f"no request got a response: {rows[0]['request_error']}")
    answered = questions.select(positions)
    evaluate.load_dataset = lambda name: {"test": answered}
    predictions = cli.output_dir / "predictions.json"
    predictions.write_text(json.dumps([rows[i]["response"] for i in positions]))
    # A new folder each time: the library reuses verdicts it finds in its cache.
    cache = cli.output_dir / f"judge_{time.strftime('%Y%m%dT%H%M%S')}"
    evaluator = evaluate.AnswerEvaluator(
        split="test", model_name=cli.judge_model, working_dir=str(cache.resolve())
    )
    scored = evaluator.evaluate(str(predictions))["benchmark"]
    if len(scored) != len(positions) or scored["equal_answer"].isna().any():
        raise RuntimeError("the judge did not give a verdict for every response")
    for position, answer, verdict in zip(
        positions, scored["pred_answer"], scored["equal_answer"], strict=True
    ):
        rows[position]["pred_answer"] = answer
        rows[position]["correct"] = bool(verdict)
    save()

    correct = sum(rows[i]["correct"] for i in positions)
    summary = {
        "model": cli.model,
        "judge_model": cli.judge_model,
        "api_base": cli.api_base,
        "max_tokens": cli.max_tokens,
        "temperature": cli.temperature,
        "workers": cli.workers,
        "questions": len(rows),
        "n": len(positions),
        "correct": correct,
        "accuracy": correct / len(positions) if positions else None,
        "request_failed": len(rows) - len(positions),
        "finish_reason": dict(
            collections.Counter(str(rows[i]["finish_reason"]) for i in positions)
        ),
        "empty_answers": sum(not rows[i]["pred_answer"] for i in positions),
        "judge_usage": judge_usage(cache),
    }
    (cli.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
