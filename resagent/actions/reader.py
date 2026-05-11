"""PDF and LaTeX-source extraction with section detection and reference parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from resagent.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Section:
    title: str
    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    level: int = 1


@dataclass
class Reference:
    raw: str
    authors: Optional[str] = None
    title: Optional[str] = None
    year: Optional[str] = None
    venue: Optional[str] = None


@dataclass
class PaperText:
    arxiv_id: Optional[str]
    full_text: str
    sections: list[Section] = field(default_factory=list)
    page_map: list[tuple[int, int]] = field(default_factory=list)
    references: list[Reference] = field(default_factory=list)


_SECTION_HEAD = re.compile(
    r"^\s*(?:(\d+(?:\.\d+){0,2})\s+)?"
    r"(Abstract|Introduction|Background|Related Work|Method(?:ology|s)?|"
    r"Approach|Experiments?|Setup|Results?|Evaluation|Discussion|"
    r"Limitations?|Conclusions?|Future Work|References|Bibliography|"
    r"Acknowledg(?:e?ments|ments))\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_text(pdf_path: Path) -> PaperText:
    """Extract plain text + per-page offsets from a PDF using pymupdf."""
    pdf_path = Path(pdf_path)
    try:
        import pymupdf  # type: ignore
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "pymupdf not installed. `pip install pymupdf`"
            ) from e

    doc = pymupdf.open(str(pdf_path))
    parts: list[str] = []
    page_map: list[tuple[int, int]] = []
    offset = 0
    for page_num, page in enumerate(doc, start=1):
        t = page.get_text("text") or ""
        page_map.append((offset, offset + len(t)))
        offset += len(t)
        parts.append(t)
    full = "".join(parts)
    arxiv_id = _guess_id_from_path(pdf_path)
    sections = detect_sections(full, page_map=page_map)
    refs = parse_references_from_text(full)
    return PaperText(
        arxiv_id=arxiv_id,
        full_text=full,
        sections=sections,
        page_map=page_map,
        references=refs,
    )


def detect_sections(
    text: str, *, page_map: Optional[list[tuple[int, int]]] = None
) -> list[Section]:
    """Heuristic section split using common research-paper section names."""
    headings: list[tuple[int, str]] = []
    for m in _SECTION_HEAD.finditer(text):
        headings.append((m.start(), m.group(2).strip()))
    if not headings:
        return [Section(title="Body", text=text)]

    sections: list[Section] = []
    for i, (pos, title) in enumerate(headings):
        end = headings[i + 1][0] if i + 1 < len(headings) else len(text)
        body = text[pos:end].strip()
        page_start = page_end = None
        if page_map:
            page_start = _offset_to_page(pos, page_map)
            page_end = _offset_to_page(max(end - 1, pos), page_map)
        sections.append(
            Section(title=title, text=body, page_start=page_start, page_end=page_end)
        )
    return sections


def parse_references_from_text(text: str) -> list[Reference]:
    """Crude reference parser. LLM cleanup pass can refine later."""
    m = re.search(r"\n\s*(References|Bibliography)\s*\n", text, re.IGNORECASE)
    if not m:
        return []
    refs_blob = text[m.end():]
    # Split on bracketed indices like "[1]" or numbered "1." starts of lines.
    items = re.split(r"\n\s*(?:\[\d+\]|\d+\.)\s+", "\n" + refs_blob)
    items = [it.strip() for it in items if it.strip()]
    out: list[Reference] = []
    for raw in items[:200]:
        year = None
        ymatch = re.search(r"(19|20)\d{2}", raw)
        if ymatch:
            year = ymatch.group(0)
        out.append(Reference(raw=raw[:500], year=year))
    return out


def extract_from_source(tar_path: Path) -> PaperText:
    """Best-effort .tex extraction from an arXiv source tarball."""
    import tarfile

    tar_path = Path(tar_path)
    parts: list[str] = []
    try:
        with tarfile.open(tar_path, "r:*") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".tex"):
                    continue
                f = tf.extractfile(m)
                if not f:
                    continue
                try:
                    parts.append(f.read().decode("utf-8", errors="ignore"))
                except Exception:
                    continue
    except tarfile.ReadError as e:
        raise RuntimeError(f"Could not read tar source at {tar_path}: {e}") from e
    full = "\n".join(parts)
    # Strip LaTeX comments and commands for a rough text approximation.
    full = re.sub(r"(?<!\\)%.*", "", full)
    return PaperText(
        arxiv_id=_guess_id_from_path(tar_path),
        full_text=full,
        sections=detect_sections(full),
    )


def _offset_to_page(off: int, page_map: list[tuple[int, int]]) -> int:
    for i, (start, end) in enumerate(page_map, start=1):
        if start <= off < end:
            return i
    return len(page_map)


def _guess_id_from_path(p: Path) -> Optional[str]:
    m = re.search(r"(\d{4}\.\d{4,5})", p.name)
    return m.group(1) if m else None
