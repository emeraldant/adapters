"""Harbor-side single-request agent for GraphWalks, for parity.

GraphWalks has no published runner. The dataset card says that ``prompt`` is
"meant to be supplied to the model as a user message" and gives the grading
code. ``parity/run_original.py`` does exactly that outside Harbor. This agent
makes the same request for a Harbor task: it reads ``/app/prompt.txt`` from the
task container, sends it unchanged as the only user message, and writes the
whole response text to ``/app/answer.txt``.

Run with (from the adapters repository root):

    PYTHONPATH="$PWD/src/graphwalks" harbor run \
        -c src/graphwalks/run_graphwalks_parity.yaml

The API key is read from the environment variable named by ``api_key_env``
(default ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path

import httpx

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

ANSWER_PATH = "/app/answer.txt"
PROMPT_PATH = "/app/prompt.txt"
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


class GraphWalksLLMAgent(BaseAgent):
    """Single chat-completion call with the prompt as the user message."""

    @staticmethod
    def name() -> str:
        return "graphwalks-llm"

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
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        if not model_name:
            raise ValueError("model_name is required for GraphWalksLLMAgent")
        api_base = api_base or os.environ.get("OPENAI_BASE_URL")
        if not api_base:
            raise ValueError("api_base is required (or set OPENAI_BASE_URL)")
        self._api_base = api_base.rstrip("/")
        self._api_key_env = api_key_env
        self._max_tokens = int(max_tokens)

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    def build_payload(self, prompt: str) -> dict:
        return {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self._max_tokens,
        }

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        local_prompt = self.logs_dir / "prompt.txt"
        await environment.download_file(PROMPT_PATH, local_prompt)
        payload = self.build_payload(local_prompt.read_bytes().decode("utf-8"))
        local_prompt.unlink()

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
                    "prompt_sha256": hashlib.sha256(
                        payload["messages"][0]["content"].encode("utf-8")
                    ).hexdigest(),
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
