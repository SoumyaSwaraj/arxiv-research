"""Summarization actions over an ArxivPaper / Section / PaperText."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from resagent.actions.arxiv import ArxivPaper
from resagent.actions.reader import PaperText, Section
from resagent.config import AppConfig, get_config
from resagent.providers.base import Message
from resagent.providers.factory import get_provider


Style = Literal["brief", "executive", "technical"]


@dataclass
class PaperSummary:
    arxiv_id: str
    title: str
    style: Style
    summary: str
    key_findings: list[str] = field(default_factory=list)
    methods: Optional[str] = None
    limitations: Optional[str] = None


def _provider(model: Optional[str], cfg: AppConfig):
    return get_provider(
        model or cfg.default_summary_model,
        api_key=cfg.gemini_api_key or cfg.grok_api_key or cfg.openai_api_key,
    )


def summarize_abstract(
    paper: ArxivPaper,
    *,
    audience: str = "researcher",
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> str:
    cfg = config or get_config()
    p = _provider(model, cfg)
    prompt = (
        f"Summarize the following arXiv abstract for a {audience} audience. "
        "Two crisp sentences, no hedging.\n\n"
        f"Title: {paper.title}\nAbstract: {paper.abstract}"
    )
    return p.complete([Message(role="user", content=prompt)], temperature=0.2, max_tokens=200).text.strip()


def tldr(
    paper: ArxivPaper,
    *,
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> str:
    cfg = config or get_config()
    p = _provider(model, cfg)
    prompt = (
        "Three short sentences: (1) the problem, (2) the approach, (3) the result. "
        "No marketing language.\n\n"
        f"Title: {paper.title}\nAbstract: {paper.abstract}"
    )
    return p.complete([Message(role="user", content=prompt)], temperature=0.0, max_tokens=180).text.strip()


def summarize_paper(
    paper: ArxivPaper,
    *,
    text: Optional[PaperText] = None,
    style: Style = "brief",
    length: str = "medium",
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> PaperSummary:
    cfg = config or get_config()
    p = _provider(model, cfg)

    body = ""
    if text is not None:
        body = "\n\n".join(f"## {s.title}\n{s.text[:3000]}" for s in text.sections[:8])
    body = body or paper.abstract

    style_hints = {
        "brief": "Brief and direct. Plain prose.",
        "executive": "Executive style: lead with impact and implications.",
        "technical": "Technical style: precise about methods and evaluation.",
    }
    length_hints = {
        "short": "Aim for ~120 words.",
        "medium": "Aim for ~300 words.",
        "long": "Aim for ~600 words.",
    }

    prompt = (
        f"Write a {style} summary of this paper. {style_hints[style]} "
        f"{length_hints.get(length, length_hints['medium'])}\n\n"
        "Then list 3-5 key findings as bullets, methods used (one line), and any limitations.\n\n"
        "Output JSON with keys: summary, key_findings (list), methods, limitations.\n\n"
        f"Title: {paper.title}\nAuthors: {', '.join(paper.authors)}\n\n{body}"
    )

    c = p.complete(
        [Message(role="user", content=prompt)],
        temperature=0.2,
        response_format={"type": "application/json"},
        max_tokens=900,
    )
    data = _safe_json(c.text)
    return PaperSummary(
        arxiv_id=paper.arxiv_id,
        title=paper.title,
        style=style,
        summary=data.get("summary", c.text.strip()),
        key_findings=list(data.get("key_findings") or []),
        methods=data.get("methods"),
        limitations=data.get("limitations"),
    )


def summarize_section(
    section: Section,
    *,
    focus: Optional[str] = None,
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> str:
    cfg = config or get_config()
    p = _provider(model, cfg)
    focus_clause = f" Focus on: {focus}." if focus else ""
    prompt = (
        f"Summarize this section in 3-4 sentences.{focus_clause}\n\n"
        f"## {section.title}\n{section.text[:6000]}"
    )
    return p.complete([Message(role="user", content=prompt)], temperature=0.0, max_tokens=240).text.strip()


def _safe_json(text: str) -> dict:
    import json

    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.startswith("json"):
            s = s[4:]
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(s[start : end + 1])
        except Exception:
            return {}
    return {}
