"""arXiv search and fetch. Hits the official Atom API and respects rate limits."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional
from urllib.parse import quote_plus, urlparse

import httpx

from resagent.config import AppConfig, get_config
from resagent.storage.schema import make_storage
from resagent.utils.logging import get_logger

logger = get_logger(__name__)

ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{id}.pdf"
ARXIV_SOURCE = "https://arxiv.org/e-print/{id}"

# arXiv asks clients to leave 3s between API calls.
_MIN_INTERVAL = 3.0
_last_call_ts: float = 0.0


@dataclass
class ArxivPaper:
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str] = field(default_factory=list)
    primary_category: Optional[str] = None
    published: Optional[str] = None
    updated: Optional[str] = None
    pdf_url: Optional[str] = None
    source_url: Optional[str] = None
    doi: Optional[str] = None
    journal_ref: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


_ID_PATTERNS = [
    re.compile(r"^(\d{4}\.\d{4,5})(v\d+)?$"),
    re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", re.IGNORECASE),
    re.compile(r"^([a-z\-]+/\d{7})(v\d+)?$", re.IGNORECASE),
]


def resolve(query_or_id_or_url: str) -> str:
    """Normalize an arXiv ID, URL, or DOI-ish reference to a bare ID."""
    s = query_or_id_or_url.strip()
    for pat in _ID_PATTERNS:
        m = pat.search(s)
        if m:
            return m.group(1)
    if urlparse(s).scheme in ("http", "https"):
        raise ValueError(f"Could not extract arXiv id from URL: {s}")
    return s  # assume caller meant a query string


def _rate_limit() -> None:
    global _last_call_ts
    elapsed = time.time() - _last_call_ts
    if elapsed < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - elapsed)
    _last_call_ts = time.time()


def search(
    query: str,
    *,
    max_results: int = 20,
    categories: Optional[list[str]] = None,
    sort_by: str = "relevance",
    date_from: Optional[str] = None,
    config: Optional[AppConfig] = None,
) -> list[ArxivPaper]:
    """Run an arXiv API search and return parsed papers."""
    cfg = config or get_config()
    parts = [f"all:{query}"]
    if categories:
        parts.append("(" + " OR ".join(f"cat:{c}" for c in categories) + ")")
    if date_from:
        parts.append(f"submittedDate:[{date_from} TO 999999999999]")
    search_query = " AND ".join(parts)

    sort_map = {
        "relevance": ("relevance", "descending"),
        "date": ("submittedDate", "descending"),
        "lastUpdated": ("lastUpdatedDate", "descending"),
    }
    sort_by_p, order = sort_map.get(sort_by, ("relevance", "descending"))

    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": min(max_results, cfg.arxiv_max_results),
        "sortBy": sort_by_p,
        "sortOrder": order,
    }
    qstr = "&".join(f"{k}={quote_plus(str(v))}" for k, v in params.items())

    _rate_limit()
    with httpx.Client(timeout=cfg.request_timeout_s) as client:
        r = client.get(f"{ARXIV_API}?{qstr}")
        r.raise_for_status()
        feed = r.text
    return _parse_atom(feed)


def fetch_metadata(arxiv_id: str, *, config: Optional[AppConfig] = None) -> ArxivPaper:
    cfg = config or get_config()
    arxiv_id = resolve(arxiv_id)
    _rate_limit()
    with httpx.Client(timeout=cfg.request_timeout_s) as client:
        r = client.get(f"{ARXIV_API}?id_list={arxiv_id}")
        r.raise_for_status()
    papers = _parse_atom(r.text)
    if not papers:
        raise LookupError(f"arXiv returned no entries for {arxiv_id}")
    return papers[0]


def download_pdf(
    arxiv_id: str,
    *,
    dest: Optional[Path] = None,
    config: Optional[AppConfig] = None,
) -> Path:
    cfg = config or get_config()
    arxiv_id = resolve(arxiv_id)
    storage = make_storage(cfg)
    key = f"papers/{arxiv_id}.pdf"
    if storage.exists(key) and dest is None:
        return Path(storage.uri(key))

    url = ARXIV_PDF.format(id=arxiv_id)
    with httpx.Client(timeout=cfg.request_timeout_s, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
        data = r.content
    storage.put_bytes(key, data)
    out = Path(dest) if dest else Path(storage.uri(key))
    if dest:
        Path(dest).write_bytes(data)
    return out


def download_source(
    arxiv_id: str,
    *,
    dest: Optional[Path] = None,
    config: Optional[AppConfig] = None,
) -> Path:
    """Download the LaTeX source tarball when available."""
    cfg = config or get_config()
    arxiv_id = resolve(arxiv_id)
    storage = make_storage(cfg)
    key = f"papers/{arxiv_id}.src"
    url = ARXIV_SOURCE.format(id=arxiv_id)
    with httpx.Client(timeout=cfg.request_timeout_s, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
        data = r.content
    storage.put_bytes(key, data)
    out = Path(dest) if dest else Path(storage.uri(key))
    if dest:
        Path(dest).write_bytes(data)
    return out


def _parse_atom(text: str) -> list[ArxivPaper]:
    """Parse an arXiv Atom feed via feedparser (with a stdlib fallback)."""
    try:
        import feedparser  # type: ignore

        feed = feedparser.parse(text)
        out: list[ArxivPaper] = []
        for entry in feed.entries:
            arxiv_id = _strip_id(entry.get("id", ""))
            authors = [a.get("name", "") for a in entry.get("authors", [])]
            tags = [t.get("term") for t in entry.get("tags", []) if t.get("term")]
            primary = (entry.get("arxiv_primary_category") or {}).get("term") or (
                tags[0] if tags else None
            )
            pdf_url, abs_url = None, None
            for link in entry.get("links", []) or []:
                if link.get("type") == "application/pdf":
                    pdf_url = link.get("href")
                if link.get("rel") == "alternate":
                    abs_url = link.get("href")
            out.append(
                ArxivPaper(
                    arxiv_id=arxiv_id,
                    title=(entry.get("title") or "").strip().replace("\n", " "),
                    authors=authors,
                    abstract=(entry.get("summary") or "").strip(),
                    categories=tags,
                    primary_category=primary,
                    published=entry.get("published"),
                    updated=entry.get("updated"),
                    pdf_url=pdf_url or (abs_url.replace("/abs/", "/pdf/") if abs_url else None),
                    source_url=ARXIV_SOURCE.format(id=arxiv_id) if arxiv_id else None,
                    doi=entry.get("arxiv_doi"),
                    journal_ref=entry.get("arxiv_journal_ref"),
                )
            )
        return out
    except Exception as e:
        logger.warning("feedparser failed (%s); falling back to regex parser", e)
        return _parse_atom_fallback(text)


def _parse_atom_fallback(text: str) -> list[ArxivPaper]:
    """Tolerant regex parser for environments without feedparser."""
    entries = re.findall(r"<entry>(.*?)</entry>", text, flags=re.DOTALL)
    out: list[ArxivPaper] = []
    for body in entries:
        def grab(tag: str) -> Optional[str]:
            m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", body, flags=re.DOTALL)
            return m.group(1).strip() if m else None

        raw_id = grab("id") or ""
        arxiv_id = _strip_id(raw_id)
        authors = re.findall(r"<author>\s*<name>(.*?)</name>", body, flags=re.DOTALL)
        cats = re.findall(r'<category term="([^"]+)"', body)
        out.append(
            ArxivPaper(
                arxiv_id=arxiv_id,
                title=(grab("title") or "").replace("\n", " ").strip(),
                authors=authors,
                abstract=(grab("summary") or "").strip(),
                categories=cats,
                primary_category=cats[0] if cats else None,
                published=grab("published"),
                updated=grab("updated"),
                pdf_url=ARXIV_PDF.format(id=arxiv_id) if arxiv_id else None,
                source_url=ARXIV_SOURCE.format(id=arxiv_id) if arxiv_id else None,
            )
        )
    return out


def _strip_id(raw: str) -> str:
    m = re.search(r"arxiv\.org/abs/([^v\s]+)(v\d+)?", raw)
    if m:
        return m.group(1)
    return raw.rsplit("/", 1)[-1].split("v")[0]
