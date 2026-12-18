"""Original-side parity run for the MMLU-Pro adapter.

Scores the parity subset with the upstream evaluation code: the prompt is built
and the answer extracted by ``single_request`` from upstream
``evaluate_from_api.py``, imported unmodified from a checkout of
https://github.com/TIGER-AI-Lab/MMLU-Pro at commit
f418b116db00b065c2aea046518d8fcf74d39872.

Upstream hardcodes a list of model names and endpoints and tells users to
"implement the request method yourself" for anything else. This script supplies
that method for an OpenAI-compatible endpoint, with the same request parameters
as upstream's OpenAI branch (temperature 0, top_p 1, frequency and presence
penalty 0); ``--max-tokens`` defaults to upstream's 4000. Three more things
differ from running upstream's ``evaluate()``:

* the dataset is loaded at the revision the adapter pins, and only the parity
  question ids are evaluated;
* requests run in a thread pool (upstream is sequential);
* a response with no extractable letter counts as wrong (upstream credits a
  random guess), including one whose content is empty because the model's
  reasoning used the whole token limit (upstream's single_request raises on
  that and reports it as a failed request);
* a request that gets no response after the client's retries is recorded with
  ``request_failed: true`` and left out of the score, as upstream drops it;
  rerun those questions before reporting a run.

    pip install openai anthropic google-generativeai ai21 datasets tqdm requests
    git clone https://github.com/TIGER-AI-Lab/MMLU-Pro && \
        git -C MMLU-Pro checkout f418b116db00b065c2aea046518d8fcf74d39872
    OPENAI_API_KEY=... python run_original.py --upstream-dir MMLU-Pro \
        --question-ids parity_question_ids.txt --output-dir out/run1 \
        --model deepseek/deepseek-v4.1-flash-1017 \
        --api-base https://openrouter.ai/api/v1 --max-tokens 32768
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATASET_REPO = "TIGER-Lab/MMLU-Pro"
DATASET_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--upstream-dir", type=Path, required=True)
    parser.add_argument("--question-ids", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory with test.parquet and validation.parquet of the pinned "
        "revision (instead of downloading it)",
    )
    cli = parser.parse_args()

    sys.path.insert(0, str(cli.upstream_dir.resolve()))
    saved_argv, sys.argv = sys.argv, sys.argv[:1]
    import evaluate_from_api as upstream  # noqa: E402

    sys.argv = saved_argv
    from datasets import load_dataset
    from openai import OpenAI

    upstream.args = argparse.Namespace(model_name=cli.model)
    client = OpenAI(
        api_key=os.environ[cli.api_key_env], base_url=cli.api_base, timeout=600
    )
    call_log: dict[str, dict] = {}
    lock = threading.Lock()

    def call_api(client, instruction, inputs):
        # Upstream's OpenAI branch, with the model and token limit from the CLI.
        message_text = [{"role": "user", "content": instruction + inputs}]
        try:
            completion = client.chat.completions.create(
                model=cli.model,
                messages=message_text,
                temperature=0,
                max_tokens=cli.max_tokens,
                top_p=1,
                frequency_penalty=0,
                presence_penalty=0,
            )
        except Exception as exc:
            # No response after the client's retries (HTTP error, timeout,
            # connection failure). single_request catches this and returns no
            # prediction; the error is recorded so the row is not scored.
            with lock:
                call_log[instruction + inputs] = {"request_error": repr(exc)}
            raise
        body = completion.model_dump()
        with lock:
            call_log[instruction + inputs] = {
                "provider": body.get("provider"),
                "finish_reason": body["choices"][0].get("finish_reason"),
                "usage": body.get("usage"),
                "request_error": None,
            }
        # A response whose reasoning used the whole token limit can come back
        # with content None. Upstream's single_request would raise on it and
        # report a failed request; it is a response with no answer, so pass an
        # empty string, which single_request scores as no extracted letter.
        return completion.choices[0].message.content or ""

    upstream.call_api = call_api

    if cli.data_dir:
        dataset = load_dataset(
            "parquet",
            data_files={
                "test": str(cli.data_dir / "test.parquet"),
                "validation": str(cli.data_dir / "validation.parquet"),
            },
        )
    else:
        dataset = load_dataset(DATASET_REPO, revision=DATASET_REVISION)
    test_df = upstream.preprocess(dataset["test"])
    val_df = upstream.preprocess(dataset["validation"])

    wanted = {int(line) for line in cli.question_ids.read_text().split()}
    questions = [
        question
        for category in sorted(test_df)
        for question in test_df[category]
        if question["question_id"] in wanted
    ]
    questions.sort(key=lambda question: question["question_id"])
    if len(questions) != len(wanted):
        raise SystemExit(f"found {len(questions)} of {len(wanted)} question ids")

    def run_one(question: dict) -> dict:
        pred, response, _ = upstream.single_request(client, question, val_df, [])
        prompt = upstream_prompt(upstream, question, val_df)
        logged = call_log.get(prompt, {"request_error": "no call recorded"})
        return {
            "question_id": question["question_id"],
            "category": question["category"],
            "answer": question["answer"],
            "pred": pred,
            "correct": pred is not None and pred == question["answer"],
            # True only when no response came back; such a row is left out of
            # the score (see aggregate.py), not counted as a wrong answer.
            "request_failed": logged.get("request_error") is not None,
            "model_outputs": response,
            **logged,
        }

    with ThreadPoolExecutor(max_workers=cli.workers) as pool:
        results = list(pool.map(run_one, questions))

    cli.output_dir.mkdir(parents=True, exist_ok=True)
    with (cli.output_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    scored = [result for result in results if not result["request_failed"]]
    correct = sum(result["correct"] for result in scored)
    summary = {
        "model": cli.model,
        "api_base": cli.api_base,
        "max_tokens": cli.max_tokens,
        "questions": len(results),
        "n": len(scored),
        "correct": correct,
        "accuracy": correct / len(scored) if scored else None,
        "request_failed": len(results) - len(scored),
        "no_letter_extracted": sum(result["pred"] is None for result in scored),
    }
    (cli.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def upstream_prompt(upstream, question: dict, val_df: dict) -> str:
    """The user message ``single_request`` builds for ``question``."""
    prompt = (
        "The following are multiple choice questions (with answers) about {}. Think step by"
        ' step and then output the answer in the format of "The answer is (X)" at the end.\n\n'
    ).format(question["category"])
    for each in val_df[question["category"]]:
        prompt += upstream.format_example(
            each["question"], each["options"], each["cot_content"]
        )
    return prompt + upstream.format_example(question["question"], question["options"])


if __name__ == "__main__":
    main()
