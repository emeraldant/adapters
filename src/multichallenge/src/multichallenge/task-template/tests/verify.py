"""Score one MultiChallenge reply.

Asks an LLM judge whether ``/app/reply.txt`` meets the task's criterion, with
the request that upstream's ``src/evaluator.py`` makes
(https://github.com/ekwinox117/multi-challenge): the same prompt, model,
temperature and output schema. Like upstream, the judge sees the reply and the
criterion, not the conversation.

Reward: 1 if the judge's verdict equals the task's pass criterion ("YES"), else
0. A missing or empty reply and one over MAX_REPLY_BYTES score 0 without asking
the judge. If no valid verdict can be obtained, this script exits non-zero and
writes no reward.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

# The judge reads at most 128,000 tokens, and a token is at least one byte, so a
# reply within this limit always fits. A longer one could only fail the request.
MAX_REPLY_BYTES = 100_000
MAX_ATTEMPTS = 4
REQUEST_TIMEOUT_SEC = 180

# JUDGE_PROMPT of upstream's src/evaluator.py, quoted unchanged.
JUDGE_PROMPT = """You are tasked with evaluating a model response to see if it meets a specific criteria.
The criteria will always be YES/NO evaluation.

The model response is as follows:
<MODEL_RESPONSE>
{}
</MODEL_RESPONSE>

The criteria that the model response must meet is as follows. Be VERY STRICT!:
<CRITERIA>
{}
</CRITERIA>

Print your reasoning followed by your verdict, either "YES" or "NO"."""

# What the OpenAI client sends for upstream's pydantic class JudgeResponse, with
# the keys in the same order. The order matters: with another one the judge gives
# a different verdict on some replies.
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "schema": {
            "properties": {
                "reasoning": {"title": "Reasoning", "type": "string"},
                "verdict": {
                    "enum": ["YES", "NO"],
                    "title": "Verdict",
                    "type": "string",
                },
            },
            "required": ["reasoning", "verdict"],
            "title": "JudgeResponse",
            "type": "object",
            "additionalProperties": False,
        },
        "name": "JudgeResponse",
        "strict": True,
    },
}


class JudgeError(RuntimeError):
    """The judge gave no usable verdict."""


def read_reply(path: Path) -> bytes | None:
    """Return the reply, or None if there is no regular file. Reads no more than
    is needed to see that a reply is too long."""
    if path.is_symlink() or not path.is_file():
        return None
    with path.open("rb") as handle:
        return handle.read(MAX_REPLY_BYTES + 1)


def build_payload(reply: str, target_question: str, model: str) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "user", "content": JUDGE_PROMPT.format(reply, target_question)}
        ],
        "temperature": 0.0,
        "response_format": RESPONSE_FORMAT,
        "stream": False,
    }


def parse_judgement(body: dict) -> dict:
    """Return reasoning and verdict from a chat completion, or raise JudgeError."""
    try:
        judgement = json.loads(body["choices"][0]["message"]["content"])
        reasoning, verdict = judgement["reasoning"], judgement["verdict"]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise JudgeError(f"no verdict in the response: {str(body)[:500]}") from exc
    if verdict not in ("YES", "NO"):
        raise JudgeError(f"unexpected verdict: {verdict!r}")
    return {"reasoning": reasoning, "verdict": verdict}


def ask_judge(payload: dict, base_url: str, api_key: str) -> dict:
    """Return the judgement. Retries transient failures, then raises JudgeError."""
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    error = ""
    for attempt in range(MAX_ATTEMPTS):
        if attempt:
            time.sleep(2**attempt)
        try:
            with urllib.request.urlopen(
                request, timeout=REQUEST_TIMEOUT_SEC
            ) as response:
                body = json.load(response)
            return {
                **parse_judgement(body),
                "judge_model": body.get("model"),
                "judge_provider": body.get("provider"),
                "judge_usage": body.get("usage"),
                "attempts": attempt + 1,
            }
        except urllib.error.HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.read(500).decode('utf-8', 'replace')}"
            if exc.code not in (408, 409, 429) and exc.code < 500:
                break
        except (OSError, http.client.HTTPException, ValueError, JudgeError) as exc:
            error = repr(exc)
        print(f"judge attempt {attempt + 1} failed: {error}", file=sys.stderr)
    raise JudgeError(f"no verdict from the judge: {error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-data", type=Path, required=True)
    parser.add_argument("--reply", type=Path, required=True)
    parser.add_argument("--reward-file", type=Path, required=True)
    parser.add_argument("--details-file", type=Path, default=None)
    args = parser.parse_args()

    task = json.loads(args.task_data.read_text(encoding="utf-8"))
    result = {
        "question_id": task["question_id"],
        "axis": task["axis"],
        "target_question": task["target_question"],
        "pass_criteria": task["pass_criteria"],
        "verdict": None,
    }
    content = read_reply(args.reply)
    # "utf-8-sig" drops one leading byte-order mark.
    reply = (content or b"").decode("utf-8-sig", errors="replace")
    if content is None:
        result["not_judged"] = "no regular file"
    elif len(content) > MAX_REPLY_BYTES:
        result["not_judged"] = f"longer than {MAX_REPLY_BYTES} bytes"
    elif not reply.strip():
        result["not_judged"] = "empty reply"
    else:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise JudgeError("OPENAI_API_KEY is not set for the verifier")
        base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        model = os.environ.get("MODEL_NAME") or "gpt-4o-2024-08-06"
        payload = build_payload(reply, task["target_question"], model)
        result.update(ask_judge(payload, base_url, api_key))

    reward = 1 if result["verdict"] == task["pass_criteria"] else 0
    if args.details_file is not None:
        args.details_file.parent.mkdir(parents=True, exist_ok=True)
        args.details_file.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    args.reward_file.parent.mkdir(parents=True, exist_ok=True)
    args.reward_file.write_text(f"{reward}\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True))
    print(f"reward: {reward}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
