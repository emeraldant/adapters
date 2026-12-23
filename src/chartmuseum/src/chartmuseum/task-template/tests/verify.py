"""Score one ChartMuseum answer.

Asks upstream's LLM judge whether ``/app/answer.txt`` is equivalent to the
reference answer, as ``evaluate.py`` in https://github.com/Liyan06/ChartMuseum
does: the same prompt (``upstream/prompt.py``, an unmodified copy), the same
model by default (gpt-4.1-mini-2025-04-14), one user message and temperature 0.

The file normally holds the bare answer. If it contains an ``<answer>`` tag, it is
read as a response in the format of upstream's question prompt, and the answer is
taken from it with upstream's ``extract_answer``.

Reward: 1 if the judge's verdict is yes, else 0. Upstream looks for "yes" anywhere
in the reply. That is the same for the usual one-word reply, but when the judge
writes more, it can quote a "yes" from the answer and still conclude "No". So the
verdict is read from the lines that state one, such as "Yes" or "Answer: Yes",
and all of them have to say yes. A reply without such a line is read as upstream
reads it. The result file also has upstream's reading.

One addition to upstream: an answer that is the reference answer character for
character also counts if the judge says no, which happens for a few of the
references (see the README).

Limits that keep an answer from stalling the verifier: a missing file, an empty
answer, a file over MAX_FILE_BYTES and an answer over MAX_ANSWER_CHARS score 0
without asking the judge, and the judge's reply, normally one word, is limited to
MAX_JUDGE_TOKENS. An answer that makes the judge write more than that scores 0.

If the judge cannot be reached or gives no reply, this script exits non-zero and
writes no reward.
"""

from __future__ import annotations

import argparse
import http.client
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MAX_FILE_BYTES = 256 * 1024
MAX_ANSWER_CHARS = 10_000
MAX_JUDGE_TOKENS = 1024
ATTEMPTS = 5
REQUEST_TIMEOUT_SEC = 60
# A line that states a verdict: "Yes", "**No**", "Answer: Yes", "Yes, they match."
VERDICT_LINE = re.compile(
    r"^\W*(?:[\w ]{1,40}:\W*)?(yes|no)(?:\W*$|[.,:;!])", re.IGNORECASE | re.MULTILINE
)
PROMPT_FILE = Path(__file__).resolve().parent / "upstream" / "prompt.py"


def extract_answer(text: str) -> str:
    """``AnswerEvaluator.extract_answer`` of upstream's evaluate.py (copied)."""
    answer_pattern = r"<answer>(.*?)</answer>"
    answer_match = re.search(answer_pattern, text + "</answer>", re.DOTALL)
    return answer_match.group(1).strip() if answer_match else ""


def read_answer(content: str) -> str:
    return extract_answer(content) if "<answer>" in content else content.strip()


def judge_prompt(question: str, reference: str, answer: str) -> str:
    """``AnswerCompareGenerator.prompt`` of upstream's evaluate.py."""
    spec = importlib.util.spec_from_file_location("upstream_prompt", PROMPT_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (
        module.COMPARE_ANSWER_PROMPT.replace("[QUESTION]", question)
        .replace("[ANSWER1]", reference)
        .replace("[ANSWER2]", answer)
    )


def says_yes(reply: str) -> bool:
    verdicts = {verdict.lower() for verdict in VERDICT_LINE.findall(reply)}
    if not verdicts:  # no line states a verdict: upstream's reading
        return "yes" in reply.lower()
    return verdicts == {"yes"}


def ask_judge(prompt: str) -> dict:
    """Return the judge's reply, or raise ``RuntimeError`` after ATTEMPTS tries."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; the judge needs it")
    # "or": a variable that is exported but empty also means the default.
    model = os.environ.get("MODEL_NAME") or "gpt-4.1-mini-2025-04-14"
    base_url = os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": MAX_JUDGE_TOKENS,
            }
        ).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    problem = ""
    for attempt in range(ATTEMPTS):
        if attempt:
            time.sleep(2**attempt)
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SEC) as reply:
                body = json.load(reply)
            choice = body["choices"][0]
            text = choice["message"]["content"]
            if (
                isinstance(text, str)
                and text.strip()
                and choice.get("finish_reason") not in ("content_filter", "error")
            ):
                return {
                    "judge_finish_reason": choice.get("finish_reason"),
                    "judge_reply": text,
                    "judge_model": model,
                    "judge_served_model": body.get("model"),
                    "judge_usage": body.get("usage"),
                }
            problem = f"no usable reply: {str(choice)[:300]}"
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code}: {error.read()[:300]!r}"
            if error.code not in (408, 409, 429) and error.code < 500:
                break
        except (
            *(OSError, http.client.HTTPException),
            *(ValueError, LookupError, TypeError, AttributeError),
        ) as error:
            # Connection problems and replies that are not a chat completion.
            problem = repr(error)
        print(f"judge attempt {attempt + 1} failed: {problem}", file=sys.stderr)
    raise RuntimeError(f"the judge gave no verdict: {problem}")


def grade(task: dict, answer_file: Path) -> dict:
    if not answer_file.is_file():
        return {"answer": None, "correct": False, "method": "missing-file"}
    if answer_file.stat().st_size > MAX_FILE_BYTES:
        return {"answer": None, "correct": False, "method": "too-large"}
    # "utf-8-sig" drops one leading byte-order mark.
    content = answer_file.read_bytes().decode("utf-8-sig", errors="replace")
    answer = read_answer(content)
    if not answer:
        return {"answer": "", "correct": False, "method": "empty"}
    if len(answer) > MAX_ANSWER_CHARS:
        return {"answer": None, "correct": False, "method": "too-large"}
    verdict = ask_judge(judge_prompt(task["question"], task["answer"], answer))
    if verdict["judge_finish_reason"] == "length":
        return {
            "answer": answer,
            "correct": False,
            "method": "judge-cut-off",
            **verdict,
        }
    verdict["upstream_reading"] = "yes" in verdict["judge_reply"].lower()
    if says_yes(verdict["judge_reply"]):
        return {"answer": answer, "correct": True, "method": "judge", **verdict}
    identical = answer == task["answer"].strip()
    method = "identical-to-reference" if identical else "judge"
    return {"answer": answer, "correct": identical, "method": method, **verdict}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-data", type=Path, required=True)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--reward-file", type=Path, required=True)
    parser.add_argument("--details-file", type=Path, default=None)
    args = parser.parse_args()

    task = json.loads(args.task_data.read_text(encoding="utf-8"))
    result = {
        "index": task["index"],
        "expected": task["answer"],
        **grade(task, args.answer),
    }
    reward = 1 if result["correct"] else 0
    if args.details_file is not None:
        args.details_file.parent.mkdir(parents=True, exist_ok=True)
        args.details_file.write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    args.reward_file.parent.mkdir(parents=True, exist_ok=True)
    args.reward_file.write_text(f"{reward}\n", encoding="utf-8")
    print(json.dumps(result))
    print(f"reward: {reward}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
