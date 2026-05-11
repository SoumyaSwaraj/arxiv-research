"""Smoke tests: imports, basic data flow that does not hit the network or LLMs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from resagent import AppConfig, BrandConfig
from resagent.actions.arxiv import ArxivPaper, _parse_atom_fallback, resolve
from resagent.actions.chart import ChartSpec, make_chart
from resagent.actions.citation import format_inline, to_bibtex, to_csl_json
from resagent.actions.pageindex_action import PageNode, PageTree
from resagent.actions.reader import detect_sections, parse_references_from_text
from resagent.brand import default_palette
from resagent.providers.factory import resolve_model
from resagent.storage.cache import Cache
from resagent.storage.local import LocalStorage
from resagent.storage.schema import MetadataDB


def test_brand_palette_is_eight_colors():
    pal = default_palette("#0B5FFF", "#22C55E", "#111827")
    assert len(pal) == 8
    assert all(c.startswith("#") and len(c) == 7 for c in pal)


def test_app_config_defaults():
    cfg = AppConfig(brand=BrandConfig(name="Test"))
    assert cfg.brand.name == "Test"
    assert cfg.default_summary_model.startswith("gemini-")
    assert cfg.brand.palette()


def test_resolve_model_aliases():
    assert resolve_model("flash") == ("gemini", "gemini-2.5-flash")
    assert resolve_model("grok") == ("grok", "grok-4")
    assert resolve_model("gpt-4.1-mini")[0] == "openai"


def test_arxiv_resolve_extracts_id_from_url_and_bare():
    assert resolve("https://arxiv.org/abs/2401.12345") == "2401.12345"
    assert resolve("https://arxiv.org/pdf/2401.12345v2") == "2401.12345"
    assert resolve("2401.12345") == "2401.12345"


def test_parse_atom_fallback_handles_minimal_entry():
    feed = """
    <feed>
      <entry>
        <id>http://arxiv.org/abs/2401.00001v1</id>
        <title>Test Paper</title>
        <summary>An abstract.</summary>
        <author><name>Ada Lovelace</name></author>
        <category term="cs.AI" />
        <published>2024-01-15T00:00:00Z</published>
      </entry>
    </feed>
    """
    papers = _parse_atom_fallback(feed)
    assert len(papers) == 1
    assert papers[0].arxiv_id == "2401.00001"
    assert papers[0].authors == ["Ada Lovelace"]


def test_detect_sections_finds_known_headings():
    text = "Introduction\nIntro body.\n\nMethod\nMethod body.\n\nConclusion\nDone."
    sections = detect_sections(text)
    titles = [s.title for s in sections]
    assert "Introduction" in titles
    assert "Method" in titles
    assert "Conclusion" in titles


def test_parse_references_collects_items():
    text = "Body...\n\nReferences\n[1] First ref 2020.\n[2] Second ref 2021.\n"
    refs = parse_references_from_text(text)
    assert len(refs) >= 2
    assert any(r.year == "2020" for r in refs)


def test_chart_make_applies_palette():
    spec = ChartSpec(
        type="bar",
        title="Demo",
        labels=["a", "b"],
        datasets=[{"label": "x", "data": [1, 2]}],
    )
    block = make_chart(spec, BrandConfig())
    assert block.chartjs_config["type"] == "bar"
    assert block.chartjs_config["data"]["datasets"][0]["backgroundColor"]


def test_citation_outputs_consistent_key():
    p = ArxivPaper(
        arxiv_id="2401.00001",
        title="A Useful Paper",
        authors=["Ada Lovelace", "Alan Turing"],
        abstract="x",
        published="2024-01-15",
    )
    bib = to_bibtex(p)
    assert bib.startswith("@article{lovelace2024")
    assert "Ada Lovelace and Alan Turing" in bib

    csl = to_csl_json(p)
    assert csl["title"] == "A Useful Paper"

    assert format_inline(p) == "(Lovelace & Turing, 2024)"


def test_pagetree_roundtrip():
    tree = PageTree(
        arxiv_id="2401.00001",
        model_used="test",
        built_at="now",
        root=PageNode(title="root", children=[PageNode(title="intro", summary="x")]),
        content_hash="h",
    )
    data = json.loads(json.dumps(tree.to_dict()))
    again = PageTree.from_dict(data)
    assert again.root.children[0].title == "intro"


def test_local_storage_put_get(tmp_path: Path):
    s = LocalStorage(tmp_path)
    s.put_json("trees/2401/x.json", {"k": 1})
    assert s.exists("trees/2401/x.json")
    assert s.get_json("trees/2401/x.json") == {"k": 1}
    keys = list(s.list_prefix("trees/"))
    assert "trees/2401/x.json" in keys


def test_cache_get_or_compute(tmp_path: Path):
    s = LocalStorage(tmp_path)
    c = Cache(s, namespace="t")
    calls = {"n": 0}

    def make():
        calls["n"] += 1
        return {"v": 42}

    assert c.get_or_compute(make, "a", "b") == {"v": 42}
    assert c.get_or_compute(make, "a", "b") == {"v": 42}
    assert calls["n"] == 1


def test_metadata_db_upsert_and_get(tmp_path: Path):
    db = MetadataDB(tmp_path / "m.db")
    db.upsert_paper({"arxiv_id": "2401.00001", "title": "T", "authors": ["A"]})
    got = db.get_paper("2401.00001")
    assert got and got["title"] == "T"
    db.record_tree("2401.00001", "flash", "h", "trees/2401.00001/flash-h.json")
    assert db.latest_tree("2401.00001", "flash") == "trees/2401.00001/flash-h.json"
    db.close()


def test_render_report_produces_html(tmp_path: Path):
    from resagent.config import set_config
    from resagent.reports.renderer import render_report

    set_config(AppConfig(brand=BrandConfig(name="Lab"), local_root=tmp_path))
    out = tmp_path / "r.html"
    payload = {
        "kind": "find_relevant",
        "context": "demo",
        "papers": [
            {
                "paper": {
                    "arxiv_id": "2401.00001",
                    "title": "T",
                    "authors": ["A"],
                    "abstract": "x",
                    "categories": ["cs.AI"],
                    "primary_category": "cs.AI",
                    "published": "2024-01-01",
                    "pdf_url": "https://arxiv.org/pdf/2401.00001",
                },
                "score": 9.0,
                "summary": "ok",
                "key_findings": ["A", "B"],
            }
        ],
    }
    render_report(template="report.html.j2", payload=payload, out_path=out)
    html = out.read_text()
    assert "<html" in html.lower()
    assert "T" in html
    assert "--color-primary" in html  # brand pipeline injected vars
