"""Retriever that asks PageIndex trees for relevant nodes across many papers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from resagent.actions import arxiv as arxiv_action
from resagent.actions import pageindex_action, reader
from resagent.actions.pageindex_action import PageNode, PageTree
from resagent.config import AppConfig, get_config
from resagent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedSnippet:
    arxiv_id: str
    paper_title: str
    section_title: str
    text: str


class PageIndexRetriever:
    def __init__(self, arxiv_ids: list[str], *, model: Optional[str] = None, config: Optional[AppConfig] = None):
        self.cfg = config or get_config()
        self.model = model or self.cfg.default_pageindex_model
        self.trees: dict[str, PageTree] = {}
        self.titles: dict[str, str] = {}
        for aid in arxiv_ids:
            tree = self._ensure_tree(aid)
            self.trees[aid] = tree
            self.titles[aid] = tree.root.title

    def _ensure_tree(self, arxiv_id: str) -> PageTree:
        cached = pageindex_action.load_tree(arxiv_id, model=self.model, config=self.cfg)
        if cached:
            return cached
        paper = arxiv_action.fetch_metadata(arxiv_id, config=self.cfg)
        pdf = arxiv_action.download_pdf(arxiv_id, config=self.cfg)
        text = reader.extract_text(pdf)
        tree = pageindex_action.build_tree(paper, text, model=self.model, config=self.cfg)
        pageindex_action.save_tree(tree, config=self.cfg)
        return tree

    def add_paper(self, arxiv_id: str) -> None:
        if arxiv_id not in self.trees:
            tree = self._ensure_tree(arxiv_id)
            self.trees[arxiv_id] = tree
            self.titles[arxiv_id] = tree.root.title

    def retrieve(self, query: str, *, per_paper: int = 2, max_total: int = 8) -> list[RetrievedSnippet]:
        out: list[RetrievedSnippet] = []
        for aid, tree in self.trees.items():
            try:
                nodes = pageindex_action.retrieve(tree, query, model=self.model, top_k=per_paper, config=self.cfg)
            except Exception as e:
                logger.warning("retrieve failed for %s: %s", aid, e)
                continue
            for n in nodes:
                out.append(
                    RetrievedSnippet(
                        arxiv_id=aid,
                        paper_title=self.titles.get(aid, aid),
                        section_title=n.title,
                        text=(n.summary + "\n\n" + n.text[:1500]).strip(),
                    )
                )
        return out[:max_total]
