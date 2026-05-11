"""Tools the chat agent can invoke. Implemented in Python; called by the model loop."""

from __future__ import annotations

from typing import Any, Callable

from resagent.actions import arxiv as arxiv_action
from resagent.actions import summarize as summarize_action
from resagent.actions import web_search


def arxiv_search(query: str, max_results: int = 10) -> list[dict]:
    return [p.to_dict() for p in arxiv_action.search(query, max_results=max_results)]


def fetch_paper(arxiv_id: str) -> dict:
    return arxiv_action.fetch_metadata(arxiv_id).to_dict()


def summarize_paper(arxiv_id: str, style: str = "brief") -> dict:
    p = arxiv_action.fetch_metadata(arxiv_id)
    s = summarize_action.summarize_paper(p, style=style)
    return {
        "summary": s.summary,
        "key_findings": s.key_findings,
        "methods": s.methods,
        "limitations": s.limitations,
    }


def web(query: str) -> dict:
    r = web_search.deep_search(query)
    return {"answer": r.answer, "sources": [s.__dict__ for s in r.sources]}


TOOLS: dict[str, Callable[..., Any]] = {
    "arxiv_search": arxiv_search,
    "fetch_paper": fetch_paper,
    "summarize_paper": summarize_paper,
    "web": web,
}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "arxiv_search",
            "description": "Search arXiv. Returns a list of paper metadata dicts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_paper",
            "description": "Fetch full metadata for a single arXiv id.",
            "parameters": {
                "type": "object",
                "properties": {"arxiv_id": {"type": "string"}},
                "required": ["arxiv_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_paper",
            "description": "Summarize an arXiv paper.",
            "parameters": {
                "type": "object",
                "properties": {
                    "arxiv_id": {"type": "string"},
                    "style": {"type": "string", "enum": ["brief", "executive", "technical"]},
                },
                "required": ["arxiv_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web",
            "description": "Web search via grounded providers (Gemini + Grok).",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]
