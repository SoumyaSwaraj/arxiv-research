"""Gemini provider via google-genai. Lazy-imports the SDK."""

from __future__ import annotations

import os
from typing import Any, Iterator, Optional

from resagent.providers.base import (
    Completion,
    Delta,
    Message,
    Source,
    WebGroundedResult,
)


class GeminiProvider:
    name = "gemini"

    def __init__(self, model: str = "gemini-2.5-flash", api_key: Optional[str] = None):
        self.model = model
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from google import genai  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "google-genai not installed. `pip install resagent[gemini]`"
            ) from e
        self._client = genai.Client(api_key=self._api_key)
        return self._client

    @staticmethod
    def _to_contents(messages: list[Message]) -> tuple[Optional[str], list[dict]]:
        system = None
        contents: list[dict] = []
        for m in messages:
            if m.role == "system":
                system = (system + "\n\n" + m.content) if system else m.content
            else:
                role = "user" if m.role == "user" else "model"
                contents.append({"role": role, "parts": [{"text": m.content}]})
        return system, contents

    def complete(
        self,
        messages: list[Message],
        *,
        tools: Optional[list[dict]] = None,
        response_format: Optional[dict] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        web_search: bool = False,
        **kwargs: Any,
    ) -> Completion:
        client = self._get_client()
        system, contents = self._to_contents(messages)

        config: dict = {"temperature": temperature}
        if max_tokens:
            config["max_output_tokens"] = max_tokens
        if system:
            config["system_instruction"] = system
        if response_format:
            config["response_mime_type"] = response_format.get("type", "application/json")
        gem_tools: list[dict] = []
        if web_search:
            gem_tools.append({"google_search": {}})
        if tools:
            gem_tools.extend(tools)
        if gem_tools:
            config["tools"] = gem_tools

        resp = client.models.generate_content(
            model=self.model, contents=contents, config=config
        )
        text = getattr(resp, "text", "") or ""
        sources = _extract_gemini_sources(resp)
        return Completion(text=text, model=self.model, sources=sources, raw=resp)

    def stream(
        self,
        messages: list[Message],
        *,
        tools: Optional[list[dict]] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[Delta]:
        client = self._get_client()
        system, contents = self._to_contents(messages)
        config: dict = {"temperature": temperature}
        if max_tokens:
            config["max_output_tokens"] = max_tokens
        if system:
            config["system_instruction"] = system

        for chunk in client.models.generate_content_stream(
            model=self.model, contents=contents, config=config
        ):
            piece = getattr(chunk, "text", "") or ""
            if piece:
                yield Delta(text=piece)
        yield Delta(finish_reason="stop")

    def supports_web_search(self) -> bool:
        return True

    def web_search(self, query: str, **kwargs: Any) -> WebGroundedResult:
        msgs = [Message(role="user", content=query)]
        c = self.complete(msgs, web_search=True, temperature=0.0, **kwargs)
        return WebGroundedResult(answer=c.text, sources=c.sources, model=self.model, raw=c.raw)


def _extract_gemini_sources(resp: Any) -> list[Source]:
    """Pull URIs + titles from grounding metadata when present."""
    sources: list[Source] = []
    try:
        for cand in getattr(resp, "candidates", None) or []:
            gm = getattr(cand, "grounding_metadata", None) or getattr(
                cand, "groundingMetadata", None
            )
            if not gm:
                continue
            chunks = getattr(gm, "grounding_chunks", None) or getattr(gm, "groundingChunks", None) or []
            for ch in chunks:
                web = getattr(ch, "web", None) or {}
                uri = getattr(web, "uri", None) or (web.get("uri") if isinstance(web, dict) else None)
                title = getattr(web, "title", None) or (web.get("title") if isinstance(web, dict) else None)
                if uri:
                    sources.append(Source(url=uri, title=title))
    except Exception:
        pass
    return sources
