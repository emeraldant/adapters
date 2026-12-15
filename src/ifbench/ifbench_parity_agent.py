"""Harbor-side reimplementation of the IFBench response generator, for parity.

Upstream IFBench is evaluated with one chat-completion call per prompt
(``generate_responses.py`` at the pinned upstream commit): the prompt is sent as
a single user message and the returned text is scored. This agent makes that
same call for a Harbor task and writes the returned text, unmodified, to
``/app/response.txt``.

Run with (from the adapters repository root):

    PYTHONPATH="$PWD/src/ifbench" harbor run -p datasets/ifbench \
        --agent-import-path ifbench_parity_agent:IFBenchLLMAgent \
        -m <model-id> --ak api_base=<openai-compatible-base-url>

The API key is read from the environment variable named by ``api_key_env``
(default ``OPENAI_API_KEY``).
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

REQUEST_OPEN = "<request>\n"
REQUEST_CLOSE = "\n</request>"
RESPONSE_PATH = "/app/response.txt"


def extract_prompt(instruction: str) -> str:
    """Return the upstream prompt embedded in a generated ``instruction.md``."""
    start = instruction.index(REQUEST_OPEN) + len(REQUEST_OPEN)
    end = instruction.rindex(REQUEST_CLOSE)
    return instruction[start:end]


class IFBenchLLMAgent(BaseAgent):
    """Single chat-completion call, mirroring upstream ``generate_responses.py``."""

    @staticmethod
    def name() -> str:
        return "ifbench-llm"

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
        max_tokens: int = 4096,
        seed: int | None = 42,
        **kwargs,
    ):
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        if not model_name:
            raise ValueError("model_name is required for IFBenchLLMAgent")
        api_base = api_base or os.environ.get("OPENAI_BASE_URL")
        if not api_base:
            raise ValueError("api_base is required (or set OPENAI_BASE_URL)")
        self._api_base = api_base.rstrip("/")
        self._api_key_env = api_key_env
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._seed = None if seed in (None, "", "none", "None") else int(seed)

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    def _generate(self, prompt: str) -> dict:
        # Same request as upstream generate_responses.generate_response().
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self._api_key_env)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._seed is not None:
            payload["seed"] = self._seed
        with httpx.Client() as client:
            response = client.post(
                f"{self._api_base}/chat/completions",
                headers=headers,
                json=payload,
                timeout=300,
            )
        response.raise_for_status()
        return response.json()

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        prompt = extract_prompt(instruction)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        error: str | None = None
        body: dict = {}
        try:
            body = await asyncio.to_thread(self._generate, prompt)
            text = body["choices"][0]["message"]["content"] or ""
        except Exception as exc:
            # Upstream records an empty response when a request fails, so the
            # prompt is scored as not followed.
            error = repr(exc)
            text = ""

        local_response = self.logs_dir / "response.txt"
        local_response.write_bytes(text.encode("utf-8"))
        (self.logs_dir / "ifbench_llm_call.json").write_text(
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
                    "max_tokens": self._max_tokens,
                    "seed": self._seed,
                    "usage": body.get("usage"),
                    "error": error,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        await environment.exec("mkdir -p /app")
        await environment.upload_file(local_response, RESPONSE_PATH)

        usage = body.get("usage") or {}
        context.n_input_tokens = usage.get("prompt_tokens")
        context.n_output_tokens = usage.get("completion_tokens")
        if isinstance(usage.get("cost"), (int, float)):
            context.cost_usd = float(usage["cost"])
