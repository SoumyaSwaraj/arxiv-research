"""compare_papers: N papers × M dimensions → comparison matrix."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from resagent.actions import arxiv as arxiv_action
from resagent.actions import pageindex_action, reader
from resagent.actions.arxiv import ArxivPaper
from resagent.actions.pageindex_action import PageTree
from resagent.config import AppConfig, get_config
from resagent.providers.base import Message
from resagent.providers.factory import get_provider
from resagent.utils.logging import get_logger
from resagent.workflows._common import Renderable, RunTrace

logger = get_logger(__name__)


@dataclass
class ComparisonTable(Renderable):
    arxiv_ids: list[str]
    dimensions: list[str]
    papers: list[ArxivPaper] = field(default_factory=list)
    rows: dict[str, dict[str, str]] = field(default_factory=dict)  # dimension → {arxiv_id → cell}
    trace: RunTrace = field(default_factory=lambda: RunTrace(kind="compare_papers"))

    def _payload(self) -> dict:
        return {
            "kind": "compare_papers",
            "arxiv_ids": self.arxiv_ids,
            "dimensions": self.dimensions,
            "papers": [p.to_dict() for p in self.papers],
            "rows": self.rows,
            "run_id": self.trace.run_id,
        }

    def _template(self) -> str:
        return "report.html.j2"


def _load_or_build_tree(paper: ArxivPaper, cfg: AppConfig, model: Optional[str]) -> PageTree:
    cached = pageindex_action.load_tree(paper.arxiv_id, model=model, config=cfg)
    if cached:
        return cached
    pdf = arxiv_action.download_pdf(paper.arxiv_id, config=cfg)
    text = reader.extract_text(pdf)
    tree = pageindex_action.build_tree(paper, text, model=model, config=cfg)
    pageindex_action.save_tree(tree, config=cfg)
    return tree


def compare_papers(
    arxiv_ids: list[str],
    dimensions: list[str],
    *,
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> ComparisonTable:
    cfg = config or get_config()
    table = ComparisonTable(arxiv_ids=list(arxiv_ids), dimensions=list(dimensions))

    provider = get_provider(
        model or cfg.default_summary_model,
        api_key=cfg.gemini_api_key or cfg.grok_api_key or cfg.openai_api_key,
    )

    for aid in arxiv_ids:
        paper = arxiv_action.fetch_metadata(aid, config=cfg)
        table.papers.append(paper)
        tree = _load_or_build_tree(paper, cfg, model)
        for dim in dimensions:
            relevant = pageindex_action.retrieve(tree, dim, model=model, top_k=3, config=cfg)
            context = "\n\n".join(f"## {n.title}\n{n.summary}\n{n.text[:1500]}" for n in relevant)
            prompt = (
                f"Extract the paper's stance on '{dim}' in 1-3 sentences. Be factual.\n\n"
                f"Paper: {paper.title}\n\n{context}"
            )
            try:
                ans = provider.complete(
                    [Message(role="user", content=prompt)], temperature=0.0, max_tokens=240
                ).text.strip()
            except Exception as e:
                logger.warning("cell synthesis failed for %s/%s: %s", paper.arxiv_id, dim, e)
                ans = "(unavailable)"
            table.rows.setdefault(dim, {})[paper.arxiv_id] = ans

    return table
