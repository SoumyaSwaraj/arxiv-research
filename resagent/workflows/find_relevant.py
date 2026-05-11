"""find_relevant: context → ranked, summarized, tree-indexed arXiv papers."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from resagent.actions import arxiv as arxiv_action
from resagent.actions import pageindex_action, reader, relevance, summarize
from resagent.actions.arxiv import ArxivPaper
from resagent.actions.relevance import RelevanceScore
from resagent.actions.summarize import PaperSummary
from resagent.config import AppConfig, get_config
from resagent.providers.base import Message
from resagent.providers.factory import get_provider
from resagent.utils.logging import get_logger
from resagent.workflows._common import Renderable, RunTrace

logger = get_logger(__name__)


@dataclass
class RankedPaper:
    paper: ArxivPaper
    score: RelevanceScore
    summary: Optional[PaperSummary] = None
    tree_uri: Optional[str] = None


@dataclass
class RankedPapers(Renderable):
    context: str
    papers: list[RankedPaper] = field(default_factory=list)
    trace: RunTrace = field(default_factory=lambda: RunTrace(kind="find_relevant"))

    def _payload(self) -> dict:
        return {
            "kind": "find_relevant",
            "context": self.context,
            "run_id": self.trace.run_id,
            "papers": [
                {
                    "paper": rp.paper.to_dict(),
                    "score": rp.score.score,
                    "reasons": rp.score.reasons,
                    "key_quotes": rp.score.key_quotes,
                    "summary": rp.summary.summary if rp.summary else None,
                    "key_findings": rp.summary.key_findings if rp.summary else [],
                    "methods": rp.summary.methods if rp.summary else None,
                    "limitations": rp.summary.limitations if rp.summary else None,
                    "tree_uri": rp.tree_uri,
                }
                for rp in self.papers
            ],
        }

    def _template(self) -> str:
        return "report.html.j2"


def _expand_queries(
    context: str, *, model: str, n: int, config: AppConfig
) -> list[str]:
    provider = get_provider(
        model, api_key=config.gemini_api_key or config.grok_api_key or config.openai_api_key
    )
    prompt = (
        f"Generate {n} short, diverse arXiv search queries (3-8 words each) that cover "
        "different facets of the user's research context. Output a JSON array of strings, no prose.\n\n"
        f"Context:\n{context}"
    )
    try:
        c = provider.complete(
            [Message(role="user", content=prompt)],
            temperature=0.4,
            response_format={"type": "application/json"},
            max_tokens=300,
        )
        text = c.text.strip()
        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            arr = json.loads(text[start : end + 1])
            return [q for q in arr if isinstance(q, str)][:n]
    except Exception as e:
        logger.warning("query expansion failed (%s); falling back to raw context", e)
    return [context[:120]]


def find_relevant(
    context: str,
    *,
    n: int = 20,
    n_queries: int = 4,
    model: Optional[str] = None,
    build_trees: bool = True,
    config: Optional[AppConfig] = None,
) -> RankedPapers:
    cfg = config or get_config()
    out = RankedPapers(context=context)

    queries = _expand_queries(
        context, model=model or cfg.default_summary_model, n=n_queries, config=cfg
    )
    out.trace.record("expand_queries", queries=queries)

    seen: set[str] = set()
    candidates: list[ArxivPaper] = []
    for q in queries:
        try:
            results = arxiv_action.search(q, max_results=max(n // len(queries) + 5, 10), config=cfg)
        except Exception as e:
            logger.warning("arxiv search failed for %r: %s", q, e)
            continue
        for p in results:
            if p.arxiv_id and p.arxiv_id not in seen:
                seen.add(p.arxiv_id)
                candidates.append(p)
    out.trace.record("arxiv_search", n_candidates=len(candidates))

    ranked = relevance.rank(candidates, context, model=model, config=cfg)
    top = ranked[:n]
    out.trace.record("rank", n_top=len(top))

    for paper, sc in top:
        summary = None
        tree_uri = None
        try:
            pdf_path = arxiv_action.download_pdf(paper.arxiv_id, config=cfg)
            text = reader.extract_text(pdf_path)
            summary = summarize.summarize_paper(paper, text=text, style="brief", model=model, config=cfg)
            if build_trees:
                tree = pageindex_action.build_tree(paper, text, model=model, config=cfg)
                tree_uri = pageindex_action.save_tree(tree, config=cfg)
        except Exception as e:
            logger.warning("post-rank enrichment failed for %s: %s", paper.arxiv_id, e)
        out.papers.append(RankedPaper(paper=paper, score=sc, summary=summary, tree_uri=tree_uri))

    return out
