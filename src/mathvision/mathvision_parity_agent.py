"""Harbor-side reimplementation of the MATH-Vision API evaluation, for parity.

Upstream (``models/GPT4V.py`` in https://github.com/mathllm/MATH-V, MIT) sends
one chat completion per problem: a user message with the prompt text followed
by the merged image as a base64 data URL. The response text is then scored by
``evaluation/evaluate.py``.

This agent does the same for a Harbor task. It recovers the problem from
``instruction.md``, builds the upstream prompt, reads ``/app/image.jpg`` from
the task container, makes the same request and writes the whole response text
to ``/app/answer.txt``, which the verifier scores with the upstream code.

Run with (from the adapters repository root):

    PYTHONPATH="$PWD/src/mathvision:$PWD/src/mathvision/src" harbor run \
        -c src/mathvision/run_mathvision_parity.yaml

The API key is read from the environment variable named by ``api_key_env``
(default ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from pathlib import Path

import httpx
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from mathvision.adapter import parse_instruction

ANSWER_PATH = "/app/answer.txt"
IMAGE_PATH = "/app/image.jpg"
MAX_RETRIES = 2  # same as parity/run_original.py


def build_prompt(question: str, options: list[str]) -> str:
    """Prompt of upstream ``process_example_mergedimg`` (copied)."""
    options_text = ""
    if len(options) > 0:
        assert len(options) == 5
        if "".join(options) != "ABCDE":
            options_text = f"(A) {options[0]}\n(B) {options[1]}\n(C) {options[2]}\n(D) {options[3]}\n(E) {options[4]}\n"
    return (
        'Please solve the problem and put your answer in one "\\boxed{}". If it is a multiple choice question, only one letter is allowed in the "\\boxed{}".\n'
        + f"{question}\n{options_text}"
    )


def post_chat_completion(url: str, headers: dict, payload: dict) -> dict:
    """POST with up to MAX_RETRIES retries on transport errors, 408/409/429, 5xx."""
    for attempt in range(MAX_RETRIES + 1):
        last = attempt == MAX_RETRIES
        try:
            response = httpx.post(url, headers=headers, json=payload, timeout=900)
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
                if not (body.get("choices") or [{}])[0].get("message"):
                    raise RuntimeError(f"no message in response: {str(body)[:500]}")
                return body
        time.sleep(min(0.5 * 2**attempt, 8.0))
    raise RuntimeError("unreachable")


class MathVisionLLMAgent(BaseAgent):
    """Single chat-completion call, mirroring upstream ``models/GPT4V.py``."""

    @staticmethod
    def name() -> str:
        return "mathvision-llm"

    def version(self) -> str:
        return "1.0.0"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        api_base: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 4096,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        if not model_name:
            raise ValueError("model_name is required for MathVisionLLMAgent")
        api_base = api_base or os.environ.get("OPENAI_BASE_URL")
        if not api_base:
            raise ValueError("api_base is required (or set OPENAI_BASE_URL)")
        self._api_base = api_base.rstrip("/")
        self._api_key_env = api_key_env
        self._max_tokens = int(max_tokens)

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    def build_payload(self, instruction: str, image: bytes) -> dict:
        task = parse_instruction(instruction)
        encoded = base64.b64encode(image).decode("utf-8")
        # Same payload as upstream ask_gpt4v: no temperature is set.
        return {
            "model": self.model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": build_prompt(task["question"], task["options"]),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded}"},
                        },
                    ],
                }
            ],
            "max_tokens": self._max_tokens,
        }

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        local_image = self.logs_dir / "image.jpg"
        await environment.download_file(IMAGE_PATH, local_image)
        payload = self.build_payload(instruction, local_image.read_bytes())
        local_image.unlink()

        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self._api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        error: str | None = None
        body: dict = {}
        text = ""
        try:
            body = await asyncio.to_thread(
                post_chat_completion,
                f"{self._api_base}/chat/completions",
                headers,
                payload,
            )
        except Exception as exc:  # noqa: BLE001
            # No response after the retries. Log it and re-raise below, so
            # Harbor records a trial exception instead of a wrong answer.
            error = repr(exc)
        else:
            # A response whose reasoning used the whole token limit can have
            # content None (finish_reason "length"): no answer, scored 0.
            text = body["choices"][0]["message"].get("content") or ""

        local_answer = self.logs_dir / "answer.txt"
        local_answer.write_bytes(text.encode("utf-8"))
        usage = body.get("usage") or {}
        (self.logs_dir / "llm_call.json").write_text(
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
                    "usage": usage,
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
