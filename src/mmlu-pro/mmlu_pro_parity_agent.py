"""Harbor-side reimplementation of the MMLU-Pro API evaluation, for parity.

Upstream MMLU-Pro (``evaluate_from_api.py``) scores one chat completion per
question: a 5-shot chain-of-thought prompt built from the validation split of
the question's category, sent as a single user message; the answer letter is
then extracted from the response with regular expressions.

This agent does the same for a Harbor task. It recovers the question from
``instruction.md``, builds the upstream prompt, makes the same request, runs
the upstream extraction, and writes the extracted letter to
``/app/answer.txt`` (an empty file when no letter can be extracted).
``format_example``, the prompt header and the ``extract_*`` functions below
are copied from upstream (https://github.com/TIGER-AI-Lab/MMLU-Pro, Apache-2.0).

Run with (from the adapters repository root):

    PYTHONPATH="$PWD/src/mmlu-pro:$PWD/src/mmlu-pro/src" harbor run \
        -p datasets/mmlu-pro-parity \
        --agent-import-path mmlu_pro_parity_agent:MMLUProLLMAgent \
        -m <model-id> --ak api_base=<openai-compatible-base-url>

The API key is read from the environment variable named by ``api_key_env``
(default ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path

import httpx

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from mmlu_pro.adapter import parse_instruction

ANSWER_PATH = "/app/answer.txt"
MAX_RETRIES = 2  # default of the OpenAI Python client used on the original side
COT_EXAMPLES_PATH = Path(__file__).resolve().parent / "parity" / "cot_examples.json"


# --- copied from upstream evaluate_from_api.py -------------------------------


def format_example(question, options, cot_content=""):
    if cot_content == "":
        cot_content = "Let's think step by step."
    if cot_content.startswith("A: "):
        cot_content = cot_content[3:]
    example = "Question: {}\nOptions: ".format(question)
    choice_map = "ABCDEFGHIJ"
    for i, opt in enumerate(options):
        example += "{}. {}\n".format(choice_map[i], opt)
    if cot_content == "":
        example += "Answer: "
    else:
        example += "Answer: " + cot_content + "\n\n"
    return example


def extract_answer(text):
    pattern = r"answer is \(?([A-J])\)?"
    match = re.search(pattern, text)
    if match:
        return match.group(1)
    else:
        return extract_again(text)


def extract_again(text):
    match = re.search(r".*[aA]nswer:\s*([A-J])", text)
    if match:
        return match.group(1)
    else:
        return extract_final(text)


def extract_final(text):
    pattern = r"\b[A-J]\b(?!.*\b[A-J]\b)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(0)
    else:
        return None


def build_prompt(category, question, options, cot_examples):
    """The user message upstream ``single_request`` sends (instruction + input)."""
    prompt = (
        "The following are multiple choice questions (with answers) about {}. Think step by"
        ' step and then output the answer in the format of "The answer is (X)" at the end.\n\n'
    ).format(category)
    for each in cot_examples:
        prompt += format_example(each["question"], each["options"], each["cot_content"])
    return prompt + format_example(question, options)


# -----------------------------------------------------------------------------


def load_cot_examples(path: Path = COT_EXAMPLES_PATH) -> dict[str, list[dict]]:
    return json.loads(path.read_text(encoding="utf-8"))["examples"]


class MMLUProLLMAgent(BaseAgent):
    """Single chat-completion call, mirroring upstream ``evaluate_from_api.py``."""

    @staticmethod
    def name() -> str:
        return "mmlu-pro-llm"

    def version(self) -> str:
        return "1.0.0"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        api_base: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 4000,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        if not model_name:
            raise ValueError("model_name is required for MMLUProLLMAgent")
        api_base = api_base or os.environ.get("OPENAI_BASE_URL")
        if not api_base:
            raise ValueError("api_base is required (or set OPENAI_BASE_URL)")
        self._api_base = api_base.rstrip("/")
        self._api_key_env = api_key_env
        self._max_tokens = int(max_tokens)
        self._cot_examples = load_cot_examples()

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    def _generate(self, prompt: str) -> dict:
        # Same request as the OpenAI-compatible branch of upstream call_api().
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self._api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": self._max_tokens,
            "top_p": 1,
            "frequency_penalty": 0,
            "presence_penalty": 0,
        }
        # The original side goes through the OpenAI Python client, which by
        # default retries a failed request twice (connection errors, timeouts,
        # 408, 409, 429 and 5xx) with a short backoff. Do the same here.
        with httpx.Client() as client:
            for attempt in range(MAX_RETRIES + 1):
                last = attempt == MAX_RETRIES
                try:
                    response = client.post(
                        f"{self._api_base}/chat/completions",
                        headers=headers,
                        json=payload,
                        timeout=600,
                    )
                except httpx.TransportError:
                    if last:
                        raise
                else:
                    retryable = response.status_code in (408, 409, 429) or (
                        response.status_code >= 500
                    )
                    if last or not retryable:
                        response.raise_for_status()
                        body = response.json()
                        body["_attempts"] = attempt + 1
                        return body
                time.sleep(min(0.5 * 2**attempt, 8.0))
        raise RuntimeError("unreachable")

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        task = parse_instruction(instruction)
        prompt = build_prompt(
            task["category"],
            task["question"],
            task["options"],
            self._cot_examples[task["category"]],
        )
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        error: str | None = None
        body: dict = {}
        raw = ""
        letter: str | None = None
        try:
            body = await asyncio.to_thread(self._generate, prompt)
        except Exception as exc:
            # No response after the retries (HTTP error, timeout, connection
            # failure). Log it and re-raise, so Harbor records a trial
            # exception instead of a wrong answer.
            error = repr(exc)
        else:
            # A response whose reasoning used the whole token limit can have
            # content None (finish_reason "length"): no answer, scored 0.
            raw = body["choices"][0]["message"].get("content") or ""
            # Upstream strips bold markers before extracting the letter.
            letter = extract_answer(raw.replace("**", ""))

        (self.logs_dir / "response.txt").write_text(raw, encoding="utf-8")
        local_answer = self.logs_dir / "answer.txt"
        local_answer.write_bytes((letter or "").encode("utf-8"))
        usage = body.get("usage") or {}
        (self.logs_dir / "mmlu_pro_llm_call.json").write_text(
            json.dumps(
                {
                    "model": self.model_name,
                    "served_model": body.get("model"),
                    "provider": body.get("provider"),
                    "finish_reason": (body.get("choices") or [{}])[0].get(
                        "finish_reason"
                    ),
                    "api_base": self._api_base,
                    "max_tokens": self._max_tokens,
                    "extracted": letter,
                    "usage": usage,
                    "attempts": body.get("_attempts"),
                    "error": error,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        if error is not None:
            raise RuntimeError(f"model request failed: {error}")

        await environment.exec("mkdir -p /app")
        await environment.upload_file(local_answer, ANSWER_PATH)

        context.n_input_tokens = usage.get("prompt_tokens")
        context.n_output_tokens = usage.get("completion_tokens")
        if isinstance(usage.get("cost"), (int, float)):
            context.cost_usd = float(usage["cost"])
