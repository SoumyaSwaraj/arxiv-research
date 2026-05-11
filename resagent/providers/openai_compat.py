"""OpenAI-compatible provider (works with OpenAI, Together, Groq, etc.)."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator, Optional

import httpx

from resagent.providers.base import Completion, Delta, Message, Source, WebGroundedResult


class OpenAICompatProvider:
    name = "openai_compat"

    def __init__(
        self,
        model: str = "gpt-4.1-mini",
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
    ):
        self.model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def _headers(self) -> dict:
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY not set.")
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def complete(
        self,
        messages: list[Message],
        *,
        tools: Optional[list[dict]] = None,
        response_format: Optional[dict] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Completion:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
        if response_format:
            payload["response_format"] = response_format

        with httpx.Client(timeout=self._timeout) as client:
            r = client.post(
                f"{self._base}/chat/completions", json=payload, headers=self._headers()
            )
            r.raise_for_status()
            data = r.json()
        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        return Completion(text=text, model=self.model, raw=data)

    def stream(
        self,
        messages: list[Message],
        *,
        tools: Optional[list[dict]] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[Delta]:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        with httpx.Client(timeout=self._timeout) as client:
            with client.stream(
                "POST",
                f"{self._base}/chat/completions",
                json=payload,
                headers=self._headers(),
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    body = line[len("data: "):]
                    if body.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                    if delta.get("content"):
                        yield Delta(text=delta["content"])
        yield Delta(finish_reason="stop")

    def supports_web_search(self) -> bool:
        return False

    def web_search(self, query: str, **kwargs: Any) -> WebGroundedResult:
        raise NotImplementedError(
            "OpenAI-compat provider has no native web search. "
            "Use Gemini or Grok for grounded queries, or plug Tavily/SerpAPI in actions/web_search.py."
        )
