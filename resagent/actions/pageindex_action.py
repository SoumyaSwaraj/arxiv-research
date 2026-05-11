"""PageIndex wrapper: build a TOC-style tree from a paper, persist it, and retrieve.

The real PageIndex framework is optional. When it is not installed we fall back to
a built-in implementation that:
  - takes detected sections as nodes,
  - asks the configured LLM to summarize each one, and
  - performs reasoning-based retrieval by asking the LLM to pick relevant nodes.
This keeps the action working in any environment while preserving the public API.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from resagent.actions.arxiv import ArxivPaper
from resagent.actions.reader import PaperText, Section
from resagent.config import AppConfig, get_config
from resagent.providers.base import Message
from resagent.providers.factory import get_provider
from resagent.storage.base import Storage
from resagent.storage.schema import make_storage
from resagent.utils.hashing import stable_key
from resagent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PageNode:
    title: str
    summary: str = ""
    text: str = ""
    page_range: tuple[Optional[int], Optional[int]] = (None, None)
    children: list["PageNode"] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "summary": self.summary,
            "text": self.text,
            "page_range": list(self.page_range),
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PageNode":
        node = cls(
            title=d.get("title", ""),
            summary=d.get("summary", ""),
            text=d.get("text", ""),
            page_range=tuple(d.get("page_range") or (None, None)),
        )
        node.children = [cls.from_dict(c) for c in d.get("children", [])]
        return node


@dataclass
class PageTree:
    arxiv_id: str
    model_used: str
    built_at: str
    root: PageNode
    content_hash: str = ""

    def to_dict(self) -> dict:
        return {
            "arxiv_id": self.arxiv_id,
            "model_used": self.model_used,
            "built_at": self.built_at,
            "content_hash": self.content_hash,
            "root": self.root.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PageTree":
        return cls(
            arxiv_id=d["arxiv_id"],
            model_used=d["model_used"],
            built_at=d["built_at"],
            content_hash=d.get("content_hash", ""),
            root=PageNode.from_dict(d["root"]),
        )


def _have_pageindex() -> bool:
    try:
        import pageindex  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def build_tree(
    paper: ArxivPaper,
    text: PaperText,
    *,
    model: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> PageTree:
    cfg = config or get_config()
    model = model or cfg.default_pageindex_model

    if _have_pageindex():
        try:
            return _build_with_pageindex(paper, text, model=model, config=cfg)
        except Exception as e:
            logger.warning("pageindex framework failed (%s); using built-in builder", e)

    return _build_builtin(paper, text, model=model, config=cfg)


def _build_with_pageindex(
    paper: ArxivPaper, text: PaperText, *, model: str, config: AppConfig
) -> PageTree:
    import pageindex  # type: ignore
    from datetime import datetime

    # Defer to the framework's high-level API; signature here is illustrative
    # so swapping for the official PageIndex package is one edit.
    raw_tree = pageindex.build_tree_from_text(text.full_text, model=model)  # type: ignore[attr-defined]
    root = _convert_pageindex_node(raw_tree)
    return PageTree(
        arxiv_id=paper.arxiv_id,
        model_used=model,
        built_at=datetime.utcnow().isoformat(),
        root=root,
        content_hash=stable_key(paper.arxiv_id, text.full_text[:1024], len(text.full_text)),
    )


def _convert_pageindex_node(raw: Any) -> PageNode:
    return PageNode(
        title=getattr(raw, "title", "") or raw.get("title", "") if isinstance(raw, dict) else getattr(raw, "title", ""),
        summary=getattr(raw, "summary", "") if not isinstance(raw, dict) else raw.get("summary", ""),
        text=getattr(raw, "text", "") if not isinstance(raw, dict) else raw.get("text", ""),
        children=[
            _convert_pageindex_node(c)
            for c in (raw.get("children", []) if isinstance(raw, dict) else getattr(raw, "children", []))
        ],
    )


def _build_builtin(
    paper: ArxivPaper, text: PaperText, *, model: str, config: AppConfig
) -> PageTree:
    """Fallback: build a one-level tree from detected sections, with LLM summaries."""
    from datetime import datetime

    sections = text.sections or [Section(title="Body", text=text.full_text)]
    provider = get_provider(model, api_key=config.gemini_api_key or config.grok_api_key)

    children: list[PageNode] = []
    for s in sections:
        excerpt = s.text[:8000]
        prompt = (
            "Summarize this section of a research paper in 3 concise sentences "
            "covering the main claim, method, and evidence. Avoid filler.\n\n"
            f"### {s.title}\n{excerpt}"
        )
        summary = ""
        try:
            c = provider.complete(
                [Message(role="user", content=prompt)], temperature=0.0, max_tokens=300
            )
            summary = c.text.strip()
        except Exception as e:
            logger.warning("Section summary failed for %s: %s", s.title, e)
            summary = excerpt[:400]
        children.append(
            PageNode(
                title=s.title,
                summary=summary,
                text=excerpt,
                page_range=(s.page_start, s.page_end),
            )
        )

    root = PageNode(
        title=paper.title or "Paper",
        summary=(paper.abstract or "")[:1200],
        children=children,
    )
    return PageTree(
        arxiv_id=paper.arxiv_id,
        model_used=model,
        built_at=datetime.utcnow().isoformat(),
        root=root,
        content_hash=stable_key(paper.arxiv_id, text.full_text[:1024], len(text.full_text)),
    )


def save_tree(tree: PageTree, *, storage: Optional[Storage] = None, config: Optional[AppConfig] = None) -> str:
    cfg = config or get_config()
    storage = storage or make_storage(cfg)
    key = f"trees/{tree.arxiv_id}/{tree.model_used}-{tree.content_hash}.json"
    return storage.put_json(key, tree.to_dict())


def load_tree(
    arxiv_id: str,
    *,
    model: Optional[str] = None,
    storage: Optional[Storage] = None,
    config: Optional[AppConfig] = None,
) -> Optional[PageTree]:
    cfg = config or get_config()
    storage = storage or make_storage(cfg)
    model = model or cfg.default_pageindex_model
    matches = sorted(storage.list_prefix(f"trees/{arxiv_id}/"))
    if not matches:
        return None
    for key in matches:
        if model in key:
            return PageTree.from_dict(storage.get_json(key))
    return PageTree.from_dict(storage.get_json(matches[-1]))


def retrieve(
    tree: PageTree,
    query: str,
    *,
    model: Optional[str] = None,
    top_k: int = 4,
    config: Optional[AppConfig] = None,
) -> list[PageNode]:
    """Reasoning-based traversal: ask the LLM which nodes are most relevant."""
    cfg = config or get_config()
    model = model or cfg.default_pageindex_model

    # Collect leaves with stable index.
    leaves: list[PageNode] = []

    def walk(n: PageNode):
        if not n.children:
            leaves.append(n)
        else:
            for c in n.children:
                walk(c)

    walk(tree.root)
    if not leaves:
        return []

    catalog = "\n".join(
        f"[{i}] {n.title}: {n.summary[:240]}" for i, n in enumerate(leaves)
    )
    prompt = (
        "You are routing a question to relevant sections of a research paper.\n"
        f"Question: {query}\n\n"
        "Sections:\n"
        f"{catalog}\n\n"
        f"Return a JSON array of the {top_k} most relevant section indices, "
        "most-relevant first. Output JSON only, no prose."
    )

    provider = get_provider(model, api_key=cfg.gemini_api_key or cfg.grok_api_key)
    try:
        c = provider.complete(
            [Message(role="user", content=prompt)],
            temperature=0.0,
            response_format={"type": "application/json"},
            max_tokens=200,
        )
        idxs = json.loads(_extract_json(c.text))
        if not isinstance(idxs, list):
            raise ValueError("not a list")
        picked = [leaves[i] for i in idxs if isinstance(i, int) and 0 <= i < len(leaves)]
        if picked:
            return picked[:top_k]
    except Exception as e:
        logger.warning("LLM routing failed (%s); falling back to keyword match", e)

    # Keyword fallback.
    q_words = {w.lower() for w in query.split() if len(w) > 3}

    def score(n: PageNode) -> int:
        blob = (n.title + " " + n.summary + " " + n.text).lower()
        return sum(1 for w in q_words if w in blob)

    leaves.sort(key=score, reverse=True)
    return leaves[:top_k]


def _extract_json(s: str) -> str:
    """Pull the first JSON array or object from a (possibly fenced) response."""
    s = s.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.startswith("json"):
            s = s[4:]
    start = min((i for i in (s.find("["), s.find("{")) if i >= 0), default=0)
    return s[start:]


# Helpers for callers that store/load using a Storage instance.
def tree_to_json(tree: PageTree) -> str:
    return json.dumps(tree.to_dict(), ensure_ascii=False)


def tree_from_json(s: str) -> PageTree:
    return PageTree.from_dict(json.loads(s))


# Compatibility alias matching the spec text.
__all__ = [
    "PageNode",
    "PageTree",
    "build_tree",
    "save_tree",
    "load_tree",
    "retrieve",
    "tree_to_json",
    "tree_from_json",
]
