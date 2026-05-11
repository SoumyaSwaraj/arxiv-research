"""Typer-based CLI surface."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from resagent.actions import arxiv as arxiv_action
from resagent.actions import pageindex_action, reader, summarize
from resagent.config import AppConfig, get_config, set_config
from resagent.workflows.deep_research import deep_research
from resagent.workflows.find_relevant import find_relevant

app = typer.Typer(no_args_is_help=True, help="resagent — arXiv research & reports")
console = Console()


@app.command()
def search(query: str = typer.Argument(...), max: int = typer.Option(20, "--max")):
    """Search arXiv and print a results table."""
    papers = arxiv_action.search(query, max_results=max)
    table = Table(title=f"arXiv: {query}")
    table.add_column("arXiv ID"); table.add_column("Title"); table.add_column("Year"); table.add_column("Authors")
    for p in papers:
        table.add_row(
            p.arxiv_id,
            (p.title or "")[:80],
            (p.published or "")[:4],
            ", ".join(p.authors[:2]) + (" et al." if len(p.authors) > 2 else ""),
        )
    console.print(table)


@app.command()
def fetch(arxiv_id: str):
    """Download a paper's PDF and print its metadata."""
    p = arxiv_action.fetch_metadata(arxiv_id)
    path = arxiv_action.download_pdf(arxiv_id)
    console.print(f"[green]Saved[/] {p.arxiv_id}: {p.title} → {path}")


@app.command()
def tree(
    arxiv_id: str,
    model: str = typer.Option(None, "--model"),
):
    """Build (or load) a PageIndex tree for a paper."""
    cfg = get_config()
    paper = arxiv_action.fetch_metadata(arxiv_id)
    existing = pageindex_action.load_tree(arxiv_id, model=model, config=cfg)
    if existing:
        console.print(f"[yellow]Loaded existing tree[/] for {arxiv_id} (model={existing.model_used})")
        tree_obj = existing
    else:
        pdf = arxiv_action.download_pdf(arxiv_id)
        text = reader.extract_text(pdf)
        tree_obj = pageindex_action.build_tree(paper, text, model=model)
        pageindex_action.save_tree(tree_obj, config=cfg)
        console.print(f"[green]Built tree[/] ({len(tree_obj.root.children)} nodes)")
    for c in tree_obj.root.children:
        console.print(f"  • {c.title}")


@app.command("summarize")
def summarize_cmd(arxiv_id: str, style: str = typer.Option("brief", "--style")):
    """Summarize a paper."""
    p = arxiv_action.fetch_metadata(arxiv_id)
    pdf = arxiv_action.download_pdf(arxiv_id)
    text = reader.extract_text(pdf)
    s = summarize.summarize_paper(p, text=text, style=style)  # type: ignore[arg-type]
    console.print(f"[bold]{p.title}[/]\n")
    console.print(s.summary)
    if s.key_findings:
        console.print("\n[bold]Key findings[/]")
        for k in s.key_findings:
            console.print(f"  • {k}")


@app.command("find-relevant")
def find_relevant_cmd(
    context_file: Path = typer.Option(..., "--context-file", exists=True),
    n: int = typer.Option(20, "--n"),
    out: Path = typer.Option(Path("report.html"), "--out"),
    pdf: Optional[Path] = typer.Option(None, "--pdf"),
):
    """Find papers relevant to a context and write a branded report."""
    ctx = context_file.read_text()
    result = find_relevant(ctx, n=n)
    result.render_html(out)
    console.print(f"[green]Wrote[/] {out}")
    if pdf:
        result.export_pdf(pdf)
        console.print(f"[green]Wrote[/] {pdf}")


@app.command("deep-research")
def deep_research_cmd(
    topic: str,
    depth: str = typer.Option("standard", "--depth"),
    out: Path = typer.Option(Path("research.html"), "--out"),
    pdf: Optional[Path] = typer.Option(None, "--pdf"),
):
    """Run deep web + arXiv research on a topic and write a report."""
    report = deep_research(topic, depth=depth)  # type: ignore[arg-type]
    report.render_html(out)
    console.print(f"[green]Wrote[/] {out}")
    if pdf:
        report.export_pdf(pdf)
        console.print(f"[green]Wrote[/] {pdf}")


@app.command()
def chat(
    papers: str = typer.Option(..., "--papers", help="Comma-separated arXiv IDs"),
    model: Optional[str] = typer.Option(None, "--model"),
):
    """Interactive chat over the given papers."""
    from resagent.chat.session import ChatSession

    ids = [x.strip() for x in papers.split(",") if x.strip()]
    session = ChatSession(papers=ids, model=model)
    console.print(f"[dim]Loaded {len(ids)} paper(s). Type /quit to exit, /add <id> to add, /save <path> to dump.[/]")
    while True:
        try:
            q = typer.prompt("you")
        except (EOFError, KeyboardInterrupt):
            break
        if q.strip() in ("/quit", "/exit"):
            break
        if q.startswith("/add "):
            session.add_paper(q.split(maxsplit=1)[1].strip())
            console.print("[dim]added[/]")
            continue
        if q.startswith("/save "):
            session.save(q.split(maxsplit=1)[1].strip())
            console.print("[dim]saved[/]")
            continue
        console.print("[bold]assistant[/]")
        for delta in session.stream(q):
            console.print(delta, end="")
        console.print()


config_app = typer.Typer(help="Manage resagent config")
app.add_typer(config_app, name="config")


@config_app.command("init")
def config_init():
    """Write a starter config to ~/.resagent/config.toml."""
    path = Path.home() / ".resagent" / "config.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        console.print(f"[yellow]Exists:[/] {path}")
        return
    path.write_text(
        '# resagent config\n'
        '# default_summary_model = "gemini-2.5-flash"\n'
        '# default_research_model = "grok-4"\n'
        '# [brand]\n'
        '# name = "Your Lab"\n'
        '# primary = "#0B5FFF"\n'
    )
    console.print(f"[green]Wrote[/] {path}")


brand_app = typer.Typer(help="Brand utilities")
app.add_typer(brand_app, name="brand")


@brand_app.command("preview")
def brand_preview(out: Path = typer.Option(Path("brand_preview.html"), "--out")):
    """Render a sample report so you can preview the current brand."""
    from resagent.reports.renderer import render_report

    payload = {
        "kind": "find_relevant",
        "context": "Brand preview sample.",
        "papers": [
            {
                "paper": {
                    "arxiv_id": "2401.00000",
                    "title": "Sample Paper Title",
                    "authors": ["Ada Lovelace", "Alan Turing"],
                    "abstract": "This is a sample abstract used purely for brand preview.",
                    "categories": ["cs.AI"],
                    "primary_category": "cs.AI",
                    "published": "2024-01-01",
                    "pdf_url": "https://arxiv.org/pdf/2401.00000",
                },
                "score": 8.5,
                "reasons": "High topical fit.",
                "summary": "A representative summary spans two short sentences.",
                "key_findings": ["Finding A", "Finding B"],
            }
        ],
        "chart_specs": [
            {
                "type": "bar",
                "title": "Sample chart",
                "labels": ["A", "B", "C"],
                "datasets": [{"label": "Counts", "data": [3, 7, 5]}],
                "x_label": "",
                "y_label": "",
            }
        ],
    }
    render_report(template="report.html.j2", payload=payload, out_path=out)
    console.print(f"[green]Wrote[/] {out}")


if __name__ == "__main__":
    app()
