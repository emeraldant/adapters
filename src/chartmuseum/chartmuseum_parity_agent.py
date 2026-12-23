"""Harbor-side single-request agent for ChartMuseum, for parity.

Upstream (https://github.com/Liyan06/ChartMuseum, Apache-2.0) publishes the
prompt "used for all models" (``QA_PROMPT`` in ``prompt.py``) and the scorer
(``evaluate.py``), but not the script that queried the models.
``parity/run_original.py`` sends that prompt with the chart image as one chat
completion outside Harbor. This agent makes the same request for a Harbor task:
it reads the question from ``instruction.md`` and the image from the task
container.

The response goes to ``/app/answer.txt`` as it is, and the task's verifier takes
the short answer out of the ``<answer>`` tag with upstream's ``extract_answer``.
For a response without that tag upstream's function gives an empty string, so
the file is left empty then; the verifier would otherwise read the whole
response as a bare answer. The response is also kept in the trial's agent logs
(``response.txt``).

Run with (from the adapters repository root):

    PYTHONPATH="$PWD/src/chartmuseum" harbor run \
        -c src/chartmuseum/run_chartmuseum_parity.yaml

The API key is read from the environment variable named by ``api_key_env``
(default ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from pathlib import Path

import httpx
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

ANSWER_PATH = "/app/answer.txt"
ANSWER_TAG = "<answer>"
MAX_RETRIES = 2  # same as parity/run_original.py
MEDIA_TYPES = {".png": "image/png", ".jpeg": "image/jpeg"}

# Copied from upstream prompt.py.
QA_PROMPT = """Please answer the question using the chart image.

Question: [QUESTION]

Please first generate your reasoning process and then provide the user with the answer. Use the following format:

<think> 
... your thinking process here ... 
</think> 
<answer> 
... your final answer (entity(s) or number) ...
</answer>"""


def parse_instruction(instruction: str) -> tuple[str, str]:
    """Return the question and the image path of a generated instruction."""
    question = re.search(r"<question>\n(.*)\n</question>\s*\Z", instruction, re.DOTALL)
    image = re.search(r"`(/app/image\.\w+)`", instruction)
    if question is None or image is None:
        raise ValueError("not a ChartMuseum task instruction")
    return question.group(1), image.group(1)


def build_payload(
    model: str,
    max_tokens: int,
    temperature: float | None,
    question: str,
    image: bytes,
    suffix: str,
) -> dict:
    """The request of ``parity/run_original.py``."""
    encoded = base64.b64encode(image).decode("ascii")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{MEDIA_TYPES[suffix]};base64,{encoded}"
                        },
                    },
                    {
                        "type": "text",
                        "text": QA_PROMPT.replace("[QUESTION]", question),
                    },
                ],
            }
        ],
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    return payload


def blocked(choice: dict) -> bool:
    """The provider refused or broke off the request; this is no model answer."""
    return bool(choice.get("error")) or choice.get("finish_reason") in (
        "content_filter",
        "error",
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
                if "choices" not in body:
                    raise RuntimeError(f"no choices in response: {str(body)[:500]}")
                return body
        time.sleep(min(0.5 * 2**attempt, 8.0))
    raise RuntimeError("unreachable")


class ChartMuseumLLMAgent(BaseAgent):
    """Single chat-completion call with upstream's prompt and the chart image."""

    @staticmethod
    def name() -> str:
        return "chartmuseum-llm"

    def version(self) -> str:
        return "1.0.0"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        api_base: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 16384,
        temperature: float | None = None,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        if not model_name:
            raise ValueError("model_name is required for ChartMuseumLLMAgent")
        api_base = api_base or os.environ.get("OPENAI_BASE_URL")
        if not api_base:
            raise ValueError("api_base is required (or set OPENAI_BASE_URL)")
        self._api_base = api_base.rstrip("/")
        self._api_key_env = api_key_env
        self._max_tokens = int(max_tokens)
        self._temperature = temperature

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        question, image_path = parse_instruction(instruction)
        local_image = self.logs_dir / Path(image_path).name
        await environment.download_file(image_path, local_image)
        payload = build_payload(
            self.model_name,
            self._max_tokens,
            self._temperature,
            question,
            local_image.read_bytes(),
            local_image.suffix,
        )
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
            choice = body["choices"][0]
            text = choice["message"].get("content") or ""
            if blocked(choice):
                error = f"blocked: {str(choice)[:500]}"

        (self.logs_dir / "response.txt").write_bytes(text.encode("utf-8"))
        local_answer = self.logs_dir / "answer.txt"
        local_answer.write_bytes(text.encode("utf-8") if ANSWER_TAG in text else b"")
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
                    "temperature": self._temperature,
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
