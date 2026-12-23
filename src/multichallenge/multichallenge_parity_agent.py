"""Harbor-side counterpart of upstream's response generation, for parity.

Upstream (``src/models/openai.py`` in
https://github.com/ekwinox117/multi-challenge) sends the conversation as the
messages of one chat completion, with a temperature and nothing else, and hands
the response text to the judge.

This agent makes the same request for a Harbor task: it reads
``/app/conversation.json`` from the task container, sends it unchanged and
writes the response text to ``/app/reply.txt``.

Run with (from the adapters repository root):

    PYTHONPATH="$PWD/src/multichallenge" harbor run \
        -c src/multichallenge/run_multichallenge_parity.yaml

The API key is read from the environment variable named by ``api_key_env``
(default ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import httpx
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

CONVERSATION_PATH = "/app/conversation.json"
REPLY_PATH = "/app/reply.txt"
MAX_RETRIES = 2  # default of the OpenAI client, which upstream uses
TIMEOUT_SEC = 600  # likewise


def post_chat_completion(url: str, headers: dict, payload: dict) -> dict:
    """POST with up to MAX_RETRIES retries on transport errors, 408/409/429, 5xx."""
    for attempt in range(MAX_RETRIES + 1):
        last = attempt == MAX_RETRIES
        try:
            response = httpx.post(
                url, headers=headers, json=payload, timeout=TIMEOUT_SEC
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
                if not body.get("choices"):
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


class MultichallengeLLMAgent(BaseAgent):
    """Single chat-completion call with the conversation as its messages."""

    @staticmethod
    def name() -> str:
        return "multichallenge-llm"

    def version(self) -> str:
        return "1.0.0"

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *,
        api_base: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        if not model_name:
            raise ValueError("model_name is required for MultichallengeLLMAgent")
        api_base = api_base or os.environ.get("OPENAI_BASE_URL")
        if not api_base:
            raise ValueError("api_base is required (or set OPENAI_BASE_URL)")
        self._api_base = api_base.rstrip("/")
        self._api_key_env = api_key_env
        self._temperature = float(temperature)

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    def build_payload(self, conversation: list[dict]) -> dict:
        # Same payload as upstream OpenAIModel.generate: no token limit is set.
        return {
            "model": self.model_name,
            "messages": conversation,
            "temperature": self._temperature,
        }

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        local_conversation = self.logs_dir / "conversation.json"
        await environment.download_file(CONVERSATION_PATH, local_conversation)
        payload = self.build_payload(
            json.loads(local_conversation.read_text(encoding="utf-8"))
        )
        local_conversation.unlink()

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
            # Harbor records a trial exception instead of a failed criterion.
            error = repr(exc)
        else:
            choice = body["choices"][0]
            text = choice["message"].get("content") or ""
            if blocked(choice):
                error = f"blocked: {str(choice)[:500]}"

        local_reply = self.logs_dir / "reply.txt"
        local_reply.write_bytes(text.encode("utf-8", errors="replace"))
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
        await environment.upload_file(local_reply, REPLY_PATH)
        context.n_input_tokens = usage.get("prompt_tokens")
        context.n_output_tokens = usage.get("completion_tokens")
        if isinstance(usage.get("cost"), (int, float)):
            context.cost_usd = float(usage["cost"])
