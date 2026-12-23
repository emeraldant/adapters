"""Original-side parity run for the MultiChallenge adapter.

Runs upstream's own code from a checkout of
https://github.com/ekwinox117/multi-challenge at commit
5ccefcca6a39020d66c1383c4e6a809cb07afa33, imported and not edited:

* ``src/data_loader.py`` loads the questions and asks the model for replies,
  through the OpenAI provider in ``src/models/openai.py``;
* ``src/evaluator.py`` asks the judge about every reply;
* ``src/result_parser.py`` computes the axis scores and the overall score.

What this script changes, from the outside:

* The questions are those of the pinned Hugging Face dataset, written in
  upstream's file format. The repository has an older version (273 questions,
  other wording in 47 of the 266 criteria that are in both).
* ``Evaluator`` passes ``max_tokens=4096`` to ``OpenAIModel``, which does not
  accept it, so upstream's evaluation stops with a TypeError as released. The
  argument is dropped. ``OpenAIModel`` never sends a token limit.
* ``src/models/huggingface.py`` is replaced by a stub, because it imports torch.
* The judge model's name can be set with ``--judge-model``, for endpoints that
  use another name for it. The endpoint comes from ``OPENAI_BASE_URL``, which the
  OpenAI client reads itself; model and judge share it, as they do upstream.
* Response bodies are recorded (provider, usage). A question whose model or
  judge request failed, or was blocked by the provider, is recorded with ``request_error`` and left out of the
  scores. Upstream would score it as failed.

``--retry-failed`` sends only the failed questions of an earlier run again and
computes the scores over the whole run.

    git clone https://github.com/ekwinox117/multi-challenge && \
        git -C multi-challenge checkout 5ccefcca6a39020d66c1383c4e6a809cb07afa33
    pip install -r requirements-original.txt
    OPENAI_API_KEY=... OPENAI_BASE_URL=https://openrouter.ai/api/v1 \
        python run_original.py --upstream-dir multi-challenge \
        --output-dir out/run1 --model anthropic/claude-haiku-5.5-20261007 \
        --judge-model openai/gpt-4o-2024-08-06
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import types
from pathlib import Path

import httpx
import openai

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from multichallenge.adapter import load_examples, parity_ids  # noqa: E402

UPSTREAM_JUDGE = "gpt-4o-2024-08-06"
local = threading.local()


def import_upstream(upstream_dir: Path) -> types.SimpleNamespace:
    sys.path.insert(0, str(upstream_dir))
    stub = types.ModuleType("src.models.huggingface")
    stub.HuggingFaceModel = type("HuggingFaceModel", (), {})
    sys.modules["src.models.huggingface"] = stub
    from src import data_loader, evaluator, result_parser
    from src.models import factory
    from src.models import openai as openai_provider

    return types.SimpleNamespace(
        data_loader=data_loader,
        evaluator=evaluator,
        result_parser=result_parser,
        factory=factory,
        openai_provider=openai_provider,
    )


def recording_client(api_key: str) -> openai.OpenAI:
    """The client upstream creates, which also keeps each thread's last body."""

    def keep(response: httpx.Response) -> None:
        response.read()
        try:
            local.body = response.json()
        except ValueError:
            local.body = {"error": response.text[:500]}

    timeout = openai.DEFAULT_TIMEOUT
    return openai.OpenAI(
        api_key=api_key,
        http_client=httpx.Client(timeout=timeout, event_hooks={"response": [keep]}),
    )


def call_info(body: dict) -> dict:
    return {
        "served_model": body.get("model"),
        "provider": body.get("provider"),
        "finish_reason": (body.get("choices") or [{}])[0].get("finish_reason"),
        "usage": body.get("usage"),
    }


def blocked(choice: dict) -> bool:
    """The provider refused or broke off the request; this is no model answer."""
    return bool(choice.get("error")) or choice.get("finish_reason") in (
        "content_filter",
        "error",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", default="parity", choices=("test", "parity"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--judge-model", default=UPSTREAM_JUDGE)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--question-ids", nargs="+", help="Ask only these questions of the split"
    )
    parser.add_argument(
        "--data-dir", type=Path, help="Directory with the dataset's parquet file"
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Ask only the questions of --output-dir that have no result",
    )
    cli = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY"):
        parser.error("set OPENAI_API_KEY")
    output_dir = cli.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    up = import_upstream(cli.upstream_dir.resolve())
    up.openai_provider.OpenAI = recording_client

    examples = load_examples(cli.data_dir)
    if cli.split == "parity":
        chosen = parity_ids(examples)
        examples = [e for e in examples if e["question_id"] in chosen]
    if cli.question_ids:
        examples = [e for e in examples if e["question_id"] in cli.question_ids]
        if len(examples) != len(set(cli.question_ids)):
            parser.error("--question-ids has a question that is not in the split")
    examples = examples[: cli.limit]

    results_file = output_dir / "results.jsonl"
    if results_file.exists() and not cli.retry_failed:
        parser.error(
            f"{results_file} exists; use --retry-failed or another --output-dir"
        )
    rows: dict[str, dict] = {}
    if cli.retry_failed:
        lines = results_file.read_text(encoding="utf-8").split("\n")
        earlier = [json.loads(line) for line in lines if line]
        rows = {r["question_id"]: r for r in earlier if r["request_error"] is None}
    todo = [e for e in examples if e["question_id"] not in rows]

    # The questions in the format of upstream's data/benchmark_questions.jsonl.
    questions = output_dir / "questions.jsonl"
    questions.write_text(
        "".join(
            json.dumps(
                {
                    "QUESTION_ID": e["question_id"],
                    "AXIS": e["axis"],
                    "CONVERSATION": e["conversation"],
                    "TARGET_QUESTION": e["target_question"],
                    "PASS_CRITERIA": e["pass_criteria"],
                }
            )
            + "\n"
            for e in todo
        ),
        encoding="utf-8",
    )
    loader = up.data_loader.DataLoader(str(questions))
    loader.load_data()
    conversations = loader.get_conversations()
    ids = {id(c.conversation): c.question_id for c in conversations}
    new = {
        c.question_id: {
            "question_id": c.question_id,
            "axis": c.axis,
            "response": None,
            "request_error": None,
        }
        for c in conversations
    }

    # Replies: upstream's generate_responses() with upstream's OpenAI provider.
    provider = up.factory.ModelFactory.get_provider(
        "openai", model=cli.model, temp=cli.temperature
    )
    generate = provider.generate

    def recorded_generate(prompt):
        row, local.body = new[ids[id(prompt)]], {}
        try:
            text = generate(prompt)
            choice = (local.body.get("choices") or [{}])[0]
            if blocked(choice):
                raise RuntimeError(f"blocked: {str(choice)[:500]}")
        except Exception as exc:
            row["request_error"] = f"model: {exc!r}"
            raise
        row.update(response=text, call=call_info(local.body))
        return text

    provider.generate = recorded_generate
    loader.generate_responses(provider, attempts=1, max_workers=cli.workers)

    # Verdicts: upstream's Evaluator.
    model_class = up.openai_provider.OpenAIModel

    def judge_model(model, temp, max_tokens, response_format):
        assert (model, max_tokens) == (UPSTREAM_JUDGE, 4096)
        return model_class(
            model=cli.judge_model, temp=temp, response_format=response_format
        )

    up.evaluator.OpenAIModel = judge_model
    answered = [c for c in conversations if new[c.question_id]["request_error"] is None]
    evaluator = up.evaluator.Evaluator(answered, loader.get_responses())
    evaluate_helper = evaluator.evaluate_helper

    def recorded_helper(i, conversation, response):
        row, local.body = new[conversation.question_id], {}
        try:
            output = evaluate_helper(i, conversation, response)
        except Exception as exc:
            row["request_error"] = f"judge: {exc!r}"
            raise
        row["judge_call"] = call_info(local.body)
        return output

    evaluator.evaluate_helper = recorded_helper
    for result in evaluator.evaluate(max_workers=cli.workers) if answered else []:
        # Upstream's entry for a failed judge request (axis "NA") can carry the id
        # of another question; the failure is already in request_error.
        if result["axis"] != "NA":
            new[result["question_id"]].update(
                verdict=result["verdict"],
                reasoning=result["reasoning"],
                passed=result["passed"],
            )

    rows.update(new)
    ordered = [rows[e["question_id"]] for e in examples]
    # A new file that then replaces the old one, so that a crash loses nothing.
    partial = output_dir / "results.jsonl.tmp"
    partial.write_text("".join(json.dumps(row) + "\n" for row in ordered))
    partial.replace(results_file)
    scored = [row for row in ordered if row["request_error"] is None]
    scores = up.result_parser.ResultParser(scored).calculate_scores() if scored else {}
    summary = {
        "model": cli.model,
        "judge_model": cli.judge_model,
        "base_url": os.environ.get("OPENAI_BASE_URL"),
        "temperature": cli.temperature,
        "workers": cli.workers,
        "split": cli.split,
        "questions": len(ordered),
        "n": len(scored),
        "overall_score": scores.get("overall_score"),
        "axis_scores": scores.get("axis_scores"),
        "passed": sum(row["passed"] for row in scored),
        "request_failed": len(ordered) - len(scored),
        "empty_responses": sum(not (row["response"] or "").strip() for row in scored),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
