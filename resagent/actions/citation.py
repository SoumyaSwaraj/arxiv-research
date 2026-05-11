"""BibTeX / CSL-JSON / inline citation formatting for ArxivPaper."""

from __future__ import annotations

import re
from typing import Literal

from resagent.actions.arxiv import ArxivPaper


def _cite_key(paper: ArxivPaper) -> str:
    first = (paper.authors[0].split()[-1] if paper.authors else "anon").lower()
    first = re.sub(r"[^a-z]", "", first) or "anon"
    year = (paper.published or "")[:4] or "n.d."
    short = re.sub(r"[^a-z0-9]", "", (paper.title or "")[:20].lower())[:8] or "paper"
    return f"{first}{year}{short}"


def to_bibtex(paper: ArxivPaper) -> str:
    year = (paper.published or "")[:4]
    authors = " and ".join(paper.authors) if paper.authors else "Anonymous"
    fields = [
        ("title", paper.title or ""),
        ("author", authors),
        ("year", year),
        ("eprint", paper.arxiv_id or ""),
        ("archivePrefix", "arXiv"),
        ("primaryClass", paper.primary_category or ""),
    ]
    if paper.doi:
        fields.append(("doi", paper.doi))
    if paper.journal_ref:
        fields.append(("journal", paper.journal_ref))
    body = ",\n  ".join(f"{k} = {{{v}}}" for k, v in fields if v)
    return f"@article{{{_cite_key(paper)},\n  {body}\n}}"


def to_csl_json(paper: ArxivPaper) -> dict:
    year = (paper.published or "")[:4]
    return {
        "id": _cite_key(paper),
        "type": "article-journal",
        "title": paper.title,
        "author": [{"literal": a} for a in paper.authors],
        "issued": {"date-parts": [[int(year)]] if year.isdigit() else []},
        "URL": paper.pdf_url,
        "DOI": paper.doi,
        "container-title": paper.journal_ref or "arXiv",
        "note": f"arXiv:{paper.arxiv_id}",
    }


def format_inline(paper: ArxivPaper, *, style: Literal["numeric", "author-year"] = "author-year", index: int = 1) -> str:
    if style == "numeric":
        return f"[{index}]"
    year = (paper.published or "")[:4] or "n.d."
    if not paper.authors:
        return f"(Anonymous, {year})"
    first = paper.authors[0].split()[-1]
    if len(paper.authors) == 1:
        return f"({first}, {year})"
    if len(paper.authors) == 2:
        second = paper.authors[1].split()[-1]
        return f"({first} & {second}, {year})"
    return f"({first} et al., {year})"
