"""Harbor-side reimplementation of the ERQA evaluation harness, for parity.

Upstream (``eval_harness.py`` in https://github.com/embodiedreasoning/ERQA)
sends one chat completion per question with ``--api openai``: a user message
in which the text segments and the images, re-encoded as PNG, are interleaved
at the positions given in the data. The response is compared with the answer.

This agent does the same for a Harbor task. It recovers the interleaved
question from ``instruction.md``, reads the images from the task container,
makes the same request and writes the whole response text to
``/app/answer.txt``.

Upstream decodes the JPEG images with TensorFlow, this agent with Pillow. The
two decoders round differently, so pixel values differ slightly (see README).

Needs Pillow in Harbor's environment (``uv tool install harbor --with pillow``).
Run with (from the adapters repository root):

    PYTHONPATH="$PWD/src/erqa:$PWD/src/erqa/src" harbor run \
        -c src/erqa/run_erqa_parity.yaml

The API key is read from the environment variable named by ``api_key_env``
(default ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path

import httpx
from PIL import Image

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from erqa.adapter import parse_instruction

ANSWER_PATH = "/app/answer.txt"
IMAGE_DIR = "/app/images"
MAX_RETRIES = 2  # default of the OpenAI Python client used on the original side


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


class ERQALLMAgent(BaseAgent):
    """Single chat-completion call, mirroring upstream ``eval_harness.py``."""

    @staticmethod
    def name() -> str:
        return "erqa-llm"

    def version(self) -> str:
        return "1.0.0"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        api_base: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 300,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        if not model_name:
            raise ValueError("model_name is required for ERQALLMAgent")
        api_base = api_base or os.environ.get("OPENAI_BASE_URL")
        if not api_base:
            raise ValueError("api_base is required (or set OPENAI_BASE_URL)")
        self._api_base = api_base.rstrip("/")
        self._api_key_env = api_key_env
        self._max_tokens = int(max_tokens)

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    def build_payload(self, contents: list, images: dict[int, bytes]) -> dict:
        """The request upstream ``query_openai`` makes for ``contents``."""
        content = []
        for item in contents:
            if isinstance(item, str):
                content.append({"type": "text", "text": item})
                continue
            buffered = io.BytesIO()
            Image.open(io.BytesIO(images[item])).save(buffered, format="PNG")
            encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }
            )
        return {
            "model": self.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.0,
            "max_tokens": self._max_tokens,
        }

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        contents = parse_instruction(instruction)
        images: dict[int, bytes] = {}
        for item in contents:
            if isinstance(item, int):
                name = f"image_{item + 1}.jpg"
                local_image = self.logs_dir / name
                await environment.download_file(f"{IMAGE_DIR}/{name}", local_image)
                images[item] = local_image.read_bytes()
                local_image.unlink()
        payload = self.build_payload(contents, images)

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
        except Exception as exc:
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
