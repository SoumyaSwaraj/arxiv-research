"""deep_research: topic → web (Gemini + Grok) + arXiv → structured branded report."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal, Optional

from resagent.actions import arxiv as arxiv_action
from resagent.actions import summarize as summarize_action
from resagent.actions import web_search
from resagent.actions.arxiv import ArxivPaper
from resagent.actions.chart import ChartSpec
from resagent.config import AppConfig, get_config
from resagent.providers.base import Message, Source
from resagent.providers.factory import get_provider
from resagent.utils.logging import get_logger
from resagent.workflows._common import Renderable, RunTrace

logger = get_logger(__name__)


@dataclass
class ReportSection:
    title: str
    body_md: str
    citations: list[Source] = field(default_factory=list)


@dataclass
class ResearchReport(Renderable):
    topic: str
    outline: list[str] = field(default_factory=list)
    sections: list[ReportSection] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    papers: list[ArxivPaper] = field(default_factory=list)
    chart_specs: list[ChartSpec] = field(default_factory=list)
    trace: RunTrace = field(default_factory=lambda: RunTrace(kind="deep_research"))

    def _payload(self) -> dict:
        return {
            "kind": "deep_research",
            "topic": self.topic,
            "outline": self.outline,
            "run_id": self.trace.run_id,
            "sections": [
                {
                    "title": s.title,
                    "body_md": s.body_md,
                    "citations": [c.__dict__ for c in s.citations],
                }
                for s in self.sections
            ],
            "sources": [s.__dict__ for s in self.sources],
            "papers": [p.to_dict() for p in self.papers],
            "chart_specs": [c.__dict__ for c in self.chart_specs],
        }

    def _template(self) -> str:
        return "report.html.j2"


def _plan_outline(topic: str, *, depth: str, provider) -> list[str]:
    n = 8 if depth == "deep" else 5
    prompt = (
        f"Produce a research outline of {n} concrete sub-questions for the topic below. "
        "Each item is one short sentence. Output JSON array of strings only.\n\n"
        f"Topic: {topic}"
    )
    c = provider.complete(
        [Message(role="user", content=prompt)],
        temperature=0.3,
        response_format={"type": "application/json"},
        max_tokens=400,
    )
    s = c.text.strip()
    a, b = s.find("["), s.rfind("]")
    if a >= 0 and b > a:
        try:
            arr = json.loads(s[a : b + 1])
            return [x for x in arr if isinstance(x, str)][:n]
        except Exception:
            pass
    return [topic]


def _synthesize_section(
    question: str,
    web_text: str,
    web_sources: list[Source],
    paper_blurbs: list[str],
    *,
    provider,
) -> ReportSection:
    paper_text = "\n\n".join(f"- {b}" for b in paper_blurbs) if paper_blurbs else "(none)"
    source_list = "\n".join(f"- {s.title or s.url} ({s.url})" for s in web_sources[:12])
    prompt = (
        f"Write a focused, factual section answering: '{question}'.\n"
        "Synthesize the web findings and paper summaries below. Use Markdown. "
        "Cite web sources as [n] using the numbering order they appear in the source list, "
        "and refer to papers by their first author and year when relevant. Avoid speculation.\n\n"
        f"Web findings:\n{web_text}\n\n"
        f"Web sources:\n{source_list}\n\n"
        f"Paper summaries:\n{paper_text}\n"
    )
    c = provider.complete(
        [Message(role="user", content=prompt)],
        temperature=0.3,
        max_tokens=1200,
    )
    return ReportSection(title=question, body_md=c.text.strip(), citations=web_sources)


def deep_research(
    topic: str,
    *,
    depth: Literal["standard", "deep"] = "standard",
    model_web: Optional[str] = None,
    model_synth: Optional[str] = None,
    n_papers_per_q: int = 3,
    config: Optional[AppConfig] = None,
) -> ResearchReport:
    cfg = config or get_config()
    synth_model = model_synth or cfg.default_research_model
    synth = get_provider(
        synth_model,
        api_key=cfg.grok_api_key or cfg.gemini_api_key or cfg.openai_api_key,
    )

    report = ResearchReport(topic=topic)
    report.outline = _plan_outline(topic, depth=depth, provider=synth)
    report.trace.record("outline", outline=report.outline)

    all_sources: dict[str, Source] = {}
    seen_papers: dict[str, ArxivPaper] = {}

    for q in report.outline:
        try:
            web = web_search.deep_search(q, config=cfg)
        except Exception as e:
            logger.warning("web search failed for %r: %s", q, e)
            web = web_search.WebResult(answer="", sources=[])
        for s in web.sources:
            if s.url and s.url not in all_sources:
                all_sources[s.url] = s

        # Pair the web pass with a focused arXiv search.
        paper_blurbs: list[str] = []
        try:
            arx = arxiv_action.search(q, max_results=n_papers_per_q, config=cfg)
        except Exception as e:
            logger.warning("arxiv search failed for %r: %s", q, e)
            arx = []
        for p in arx:
            if p.arxiv_id not in seen_papers:
                seen_papers[p.arxiv_id] = p
            try:
                blurb = summarize_action.tldr(p, model=synth_model, config=cfg)
            except Exception:
                blurb = p.abstract[:300]
            paper_blurbs.append(f"{p.title} ({p.authors[0] if p.authors else 'anon'}): {blurb}")

        section = _synthesize_section(q, web.answer, web.sources, paper_blurbs, provider=synth)
        report.sections.append(section)
        report.trace.record(
            "section",
            question=q,
            web_sources=len(web.sources),
            papers=len(paper_blurbs),
        )

    report.sources = list(all_sources.values())
    report.papers = list(seen_papers.values())
    return report
