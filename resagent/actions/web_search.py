"""Grounded web search via Gemini Google Search and Grok Live Search."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from resagent.config import AppConfig, get_config
from resagent.providers.base import Source, WebGroundedResult
from resagent.providers.factory import get_provider


@dataclass
class WebResult:
    answer: str
    sources: list[Source] = field(default_factory=list)
    provider: str = ""
    model: str = ""


def gemini_grounded(
    query: str,
    *,
    model: str = "gemini-2.5-pro",
    config: Optional[AppConfig] = None,
) -> WebResult:
    cfg = config or get_config()
    provider = get_provider(model, api_key=cfg.gemini_api_key)
    res: WebGroundedResult = provider.web_search(query)
    return WebResult(answer=res.answer, sources=res.sources, provider="gemini", model=model)


def grok_live(
    query: str,
    *,
    model: str = "grok-4",
    config: Optional[AppConfig] = None,
) -> WebResult:
    cfg = config or get_config()
    provider = get_provider(model, api_key=cfg.grok_api_key)
    res: WebGroundedResult = provider.web_search(query)
    return WebResult(answer=res.answer, sources=res.sources, provider="grok", model=model)


def deep_search(
    query: str,
    *,
    providers: list[str] = ("gemini", "grok"),
    config: Optional[AppConfig] = None,
) -> WebResult:
    """Run multiple grounded providers and merge their source lists by URL."""
    cfg = config or get_config()
    parts: list[WebResult] = []
    if "gemini" in providers:
        try:
            parts.append(gemini_grounded(query, config=cfg))
        except Exception:
            pass
    if "grok" in providers:
        try:
            parts.append(grok_live(query, config=cfg))
        except Exception:
            pass
    if not parts:
        return WebResult(answer="", sources=[])

    seen: set[str] = set()
    merged: list[Source] = []
    for p in parts:
        for s in p.sources:
            if s.url and s.url not in seen:
                seen.add(s.url)
                merged.append(s)
    answer = "\n\n---\n\n".join(f"[{p.provider}] {p.answer}" for p in parts if p.answer)
    return WebResult(
        answer=answer,
        sources=merged,
        provider=",".join(p.provider for p in parts),
        model=",".join(p.model for p in parts),
    )
