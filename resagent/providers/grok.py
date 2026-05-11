"""Grok provider via xAI REST API (no SDK dependency required)."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator, Optional

import httpx

from resagent.providers.base import (
    Completion,
    Delta,
    Message,
    Source,
    WebGroundedResult,
)

_GROK_BASE = "https://api.x.ai/v1"


class GrokProvider:
    name = "grok"

    def __init__(
        self,
        model: str = "grok-4",
        api_key: Optional[str] = None,
        base_url: str = _GROK_BASE,
        timeout: float = 60.0,
    ):
        self.model = model
        self._api_key = api_key or os.environ.get("GROK_API_KEY") or os.environ.get("XAI_API_KEY")
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def _headers(self) -> dict:
        if not self._api_key:
            raise RuntimeError("GROK_API_KEY (or XAI_API_KEY) not set.")
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _to_oai_messages(messages: list[Message]) -> list[dict]:
        return [{"role": m.role, "content": m.content} for m in messages]

    def complete(
        self,
        messages: list[Message],
        *,
        tools: Optional[list[dict]] = None,
        response_format: Optional[dict] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        web_search: bool = False,
        live_search_mode: str = "auto",
        **kwargs: Any,
    ) -> Completion:
        payload: dict = {
            "model": self.model,
            "messages": self._to_oai_messages(messages),
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
        if response_format:
            payload["response_format"] = response_format
        if web_search:
            payload["search_parameters"] = {"mode": live_search_mode}

        with httpx.Client(timeout=self._timeout) as client:
            r = client.post(
                f"{self._base}/chat/completions", json=payload, headers=self._headers()
            )
            r.raise_for_status()
            data = r.json()

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        text = msg.get("content") or ""
        sources = _extract_grok_sources(data)
        return Completion(text=text, model=self.model, sources=sources, raw=data)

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
            "messages": self._to_oai_messages(messages),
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
                    body = line[len("data: ") :]
                    if body.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                    if "content" in delta and delta["content"]:
                        yield Delta(text=delta["content"])
        yield Delta(finish_reason="stop")

    def supports_web_search(self) -> bool:
        return True

    def web_search(self, query: str, **kwargs: Any) -> WebGroundedResult:
        msgs = [Message(role="user", content=query)]
        c = self.complete(msgs, web_search=True, temperature=0.0, **kwargs)
        return WebGroundedResult(answer=c.text, sources=c.sources, model=self.model, raw=c.raw)


def _extract_grok_sources(data: dict) -> list[Source]:
    """Grok returns citations in choices[].message or top-level depending on mode."""
    out: list[Source] = []
    for choice in data.get("choices", []):
        msg = choice.get("message", {}) or {}
        for c in msg.get("citations", []) or []:
            if isinstance(c, str):
                out.append(Source(url=c))
            elif isinstance(c, dict):
                out.append(Source(url=c.get("url", ""), title=c.get("title"), snippet=c.get("snippet")))
    for c in data.get("citations", []) or []:
        if isinstance(c, str):
            out.append(Source(url=c))
        elif isinstance(c, dict):
            out.append(Source(url=c.get("url", ""), title=c.get("title"), snippet=c.get("snippet")))
    # dedup by url
    seen: set[str] = set()
    dedup: list[Source] = []
    for s in out:
        if s.url and s.url not in seen:
            seen.add(s.url)
            dedup.append(s)
    return dedup
