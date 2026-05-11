"""HTML → PDF export. Playwright preferred; WeasyPrint as a no-browser fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Literal


def export_pdf(
    html_path: Path,
    pdf_path: Path,
    *,
    engine: Literal["playwright", "weasyprint"] = "playwright",
) -> Path:
    html_path = Path(html_path)
    pdf_path = Path(pdf_path)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    if engine == "playwright":
        try:
            return _export_playwright(html_path, pdf_path)
        except Exception as e:
            # Fall through to WeasyPrint if Playwright is not usable.
            try:
                return _export_weasyprint(html_path, pdf_path)
            except Exception:
                raise RuntimeError(
                    f"Playwright PDF export failed ({e}); install with "
                    "`pip install resagent[pdf]` and run `playwright install chromium`. "
                    "Or use engine='weasyprint' (`pip install resagent[weasy]`)."
                ) from e
    return _export_weasyprint(html_path, pdf_path)


def _export_playwright(html_path: Path, pdf_path: Path) -> Path:
    from playwright.sync_api import sync_playwright  # type: ignore

    with sync_playwright() as p:
        browser = p.chromium.launch()
        ctx = browser.new_context()
        page = ctx.new_page()
        page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
        page.pdf(
            path=str(pdf_path),
            format="A4",
            print_background=True,
            margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"},
        )
        browser.close()
    return pdf_path


def _export_weasyprint(html_path: Path, pdf_path: Path) -> Path:
    try:
        from weasyprint import HTML  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "weasyprint not installed. `pip install resagent[weasy]`"
        ) from e
    HTML(filename=str(html_path)).write_pdf(str(pdf_path))
    return pdf_path
