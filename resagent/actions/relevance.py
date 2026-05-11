"""LLM-as-judge relevance scoring of papers against a user context."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from resagent.actions.arxiv import ArxivPaper
from resagent.actions.summarize import _safe_json
from resagent.config import AppConfig, get_config
from resagent.providers.base import Message
from resagent.providers.factory import get_provider


@dataclass
class RelevanceScore:
    score: float
    reasons: str = ""
    key_quotes: list[str] = field(default_factory=list)


RUBRIC = """Rate the paper's relevance to the user's research context on a 0-10 scale.
Consider:
- Direct topical fit (does it address the same problem/setting?)
- Methodological overlap (does it use or improve methods the user cares about?)
- Recency and novelty
- Likely citation utility for the user's work
Return JSON: {"score": <0-10 float>, "reasons": "...", "key_quotes": ["...", ...]}.
"""


def score(
    paper: ArxivPaper,
    context: str,
    *,
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> RelevanceScore:
    cfg = config or get_config()
    provider = get_provider(
        model or cfg.default_summary_model,
        api_key=cfg.gemini_api_key or cfg.grok_api_key or cfg.openai_api_key,
    )
    prompt = (
        f"{RUBRIC}\n\nUser context:\n{context}\n\n"
        f"Paper:\nTitle: {paper.title}\n"
        f"Authors: {', '.join(paper.authors)}\n"
        f"Categories: {', '.join(paper.categories)}\n"
        f"Abstract: {paper.abstract}\n"
    )
    c = provider.complete(
        [Message(role="user", content=prompt)],
        temperature=0.0,
        response_format={"type": "application/json"},
        max_tokens=400,
    )
    data = _safe_json(c.text)
    try:
        s = float(data.get("score", 0.0))
    except Exception:
        s = 0.0
    return RelevanceScore(
        score=max(0.0, min(10.0, s)),
        reasons=str(data.get("reasons", "")),
        key_quotes=list(data.get("key_quotes") or []),
    )


def rank(
    papers: list[ArxivPaper],
    context: str,
    *,
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> list[tuple[ArxivPaper, RelevanceScore]]:
    scored = [(p, score(p, context, model=model, config=config)) for p in papers]
    scored.sort(key=lambda x: x[1].score, reverse=True)
    return scored
