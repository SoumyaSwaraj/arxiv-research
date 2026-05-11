"""literature_review: context → ranked papers → themed sections + summary charts."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from resagent.actions.chart import ChartSpec
from resagent.config import AppConfig, get_config
from resagent.providers.base import Message
from resagent.providers.factory import get_provider
from resagent.utils.logging import get_logger
from resagent.workflows._common import Renderable, RunTrace
from resagent.workflows.deep_research import ReportSection
from resagent.workflows.find_relevant import RankedPaper, find_relevant

logger = get_logger(__name__)


@dataclass
class LiteratureReview(Renderable):
    context: str
    papers: list[RankedPaper] = field(default_factory=list)
    sections: list[ReportSection] = field(default_factory=list)
    chart_specs: list[ChartSpec] = field(default_factory=list)
    trace: RunTrace = field(default_factory=lambda: RunTrace(kind="literature_review"))

    def _payload(self) -> dict:
        return {
            "kind": "literature_review",
            "context": self.context,
            "papers": [
                {"paper": rp.paper.to_dict(), "score": rp.score.score} for rp in self.papers
            ],
            "sections": [
                {"title": s.title, "body_md": s.body_md} for s in self.sections
            ],
            "chart_specs": [c.__dict__ for c in self.chart_specs],
            "run_id": self.trace.run_id,
        }

    def _template(self) -> str:
        return "literature_review.html.j2"


def _cluster_papers(papers: list[RankedPaper], *, provider) -> dict[str, list[str]]:
    """Ask the LLM to bucket arxiv_ids by theme. Returns {theme: [arxiv_id]}."""
    if not papers:
        return {}
    catalog = "\n".join(
        f"- {rp.paper.arxiv_id}: {rp.paper.title} — {rp.paper.abstract[:200]}"
        for rp in papers
    )
    prompt = (
        "Group these papers into 3-6 thematic clusters. Output JSON: "
        '{"<theme>": ["<arxiv_id>", ...]}. Each arxiv_id appears once.\n\n'
        f"{catalog}"
    )
    try:
        c = provider.complete(
            [Message(role="user", content=prompt)],
            temperature=0.2,
            response_format={"type": "application/json"},
            max_tokens=600,
        )
        s = c.text.strip()
        a, b = s.find("{"), s.rfind("}")
        if a >= 0 and b > a:
            data = json.loads(s[a : b + 1])
            if isinstance(data, dict):
                return {k: list(v) for k, v in data.items() if isinstance(v, list)}
    except Exception as e:
        logger.warning("clustering failed (%s); using single cluster", e)
    return {"All papers": [rp.paper.arxiv_id for rp in papers]}


def _write_section(theme: str, papers: list[RankedPaper], *, provider) -> ReportSection:
    blurbs = "\n".join(
        f"- {rp.paper.title} ({rp.paper.authors[0] if rp.paper.authors else 'anon'}): "
        f"{(rp.summary.summary if rp.summary else rp.paper.abstract)[:400]}"
        for rp in papers
    )
    prompt = (
        f"Write a Markdown subsection titled '{theme}'. "
        "Synthesize across the papers below: shared methods, disagreements, gaps. "
        "Refer to papers by first author + year. Avoid bullet-point spam; aim for prose.\n\n"
        f"{blurbs}"
    )
    c = provider.complete(
        [Message(role="user", content=prompt)], temperature=0.2, max_tokens=900
    )
    return ReportSection(title=theme, body_md=c.text.strip())


def _year_histogram(papers: list[RankedPaper]) -> Optional[ChartSpec]:
    years = [p.paper.published[:4] for p in papers if p.paper.published]
    if not years:
        return None
    counts = Counter(years)
    labels = sorted(counts)
    return ChartSpec(
        type="bar",
        title="Publications by year",
        labels=labels,
        datasets=[{"label": "Papers", "data": [counts[y] for y in labels]}],
        x_label="Year",
        y_label="Count",
    )


def _category_chart(papers: list[RankedPaper]) -> Optional[ChartSpec]:
    cats = Counter(p.paper.primary_category for p in papers if p.paper.primary_category)
    if not cats:
        return None
    items = cats.most_common(8)
    return ChartSpec(
        type="doughnut",
        title="Primary categories",
        labels=[c for c, _ in items],
        datasets=[{"label": "Papers", "data": [n for _, n in items]}],
    )


def literature_review(
    context: str,
    *,
    n_papers: int = 30,
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> LiteratureReview:
    cfg = config or get_config()
    ranked = find_relevant(context, n=n_papers, model=model, config=cfg)

    provider = get_provider(
        model or cfg.default_research_model,
        api_key=cfg.grok_api_key or cfg.gemini_api_key or cfg.openai_api_key,
    )

    review = LiteratureReview(context=context, papers=ranked.papers)

    clusters = _cluster_papers(ranked.papers, provider=provider)
    review.trace.record("clusters", themes=list(clusters))

    by_id = {rp.paper.arxiv_id: rp for rp in ranked.papers}
    for theme, ids in clusters.items():
        group = [by_id[i] for i in ids if i in by_id]
        if not group:
            continue
        review.sections.append(_write_section(theme, group, provider=provider))

    for chart in (_year_histogram(ranked.papers), _category_chart(ranked.papers)):
        if chart is not None:
            review.chart_specs.append(chart)

    return review
