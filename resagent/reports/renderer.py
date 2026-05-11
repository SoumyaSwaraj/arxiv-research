"""Jinja2 → HTML rendering with the brand pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from jinja2 import Environment, FileSystemLoader, select_autoescape

from resagent.config import AppConfig, BrandConfig, get_config

_TEMPLATES = Path(__file__).parent / "templates"
_ASSETS = Path(__file__).parent / "assets"


def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader([str(_TEMPLATES), str(_TEMPLATES / "components")]),
        autoescape=select_autoescape(["html", "xml", "j2"]),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["md"] = _markdown
    env.filters["tojson_pretty"] = lambda v: json.dumps(v, indent=2)
    return env


def _markdown(text: Optional[str]) -> str:
    if not text:
        return ""
    try:
        from markdown_it import MarkdownIt  # type: ignore

        return MarkdownIt("commonmark", {"html": False, "linkify": True}).render(text)
    except Exception:
        # Minimal fallback: escape and convert blank lines to <p>.
        import html

        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        return "\n".join(f"<p>{html.escape(p)}</p>" for p in paras)


def _brand_css(brand: BrandConfig) -> str:
    src = (_ASSETS / "brand.css.j2").read_text(encoding="utf-8")
    return _env().from_string(src).render(brand=brand, palette=brand.palette())


def _read_asset(name: str) -> str:
    return (_ASSETS / name).read_text(encoding="utf-8")


def render_report(
    *,
    template: str,
    payload: dict[str, Any],
    out_path: Path,
    config: Optional[AppConfig] = None,
) -> Path:
    cfg = config or get_config()
    env = _env()
    tpl = env.get_template(template)
    html = tpl.render(
        payload=payload,
        brand=cfg.brand,
        palette_json=json.dumps(cfg.brand.palette()),
        brand_css=_brand_css(cfg.brand),
        responsive_css=_read_asset("responsive.css"),
        charts_js=_read_asset("charts.js"),
    )
    out_path.write_text(html, encoding="utf-8")
    return out_path
