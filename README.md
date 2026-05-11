# resagent

A Python library for arXiv-driven literature discovery, deep web research, branded HTML/PDF report generation, and conversational Q&A over papers, with PageIndex-based reasoning retrieval and pluggable LLM backends (Gemini, Grok, OpenAI/Anthropic).

## Install

```bash
pip install -e ".[all]"
```

Optional groups: `gemini`, `grok`, `openai`, `pdf`, `s3`, `plot`.

## Quick start

```python
from resagent import AppConfig, BrandConfig, find_relevant, deep_research, ChatSession

cfg = AppConfig(
    brand=BrandConfig(name="Acme Labs", primary="#0B5FFF"),
    default_summary_model="gemini-2.5-flash",
    default_research_model="grok-4",
)

# Relevance-driven literature scan
report = find_relevant(context=open("brief.md").read(), n=25, config=cfg)
report.render_html("out/scan.html").export_pdf("out/scan.pdf")

# Deep research with web + arXiv
research = deep_research(topic="MoE routing, 2025", depth="deep", config=cfg)
research.render_html("out/moe.html").export_pdf("out/moe.pdf")

# Chat across the papers we just found
session = ChatSession(papers=[p.arxiv_id for p in report.papers[:5]], config=cfg)
print(session.ask("Which methods report results on the LongBench suite?"))
```

## CLI

```
resagent search "diffusion language models" --max 20
resagent fetch 2401.12345
resagent tree 2401.12345 --model gemini-2.5-flash
resagent summarize 2401.12345 --style executive
resagent find-relevant --context-file ./context.md --n 20 --out report.html
resagent deep-research "state-space models 2025" --depth deep --out research.pdf
resagent chat --papers 2401.12345,2402.67890
resagent config init
resagent brand preview
```

## Layout

```
resagent/
├── config.py, brand.py, cli.py
├── providers/    # LLMProvider ABC + Gemini, Grok, OpenAI-compat
├── actions/      # arxiv, reader, pageindex_action, web_search,
│                 # summarize, relevance, chart, citation
├── workflows/    # find_relevant, deep_research, compare, literature_review
├── storage/      # local, s3, cache, schema (SQLite metadata)
├── reports/      # Jinja2 templates, brand CSS pipeline, PDF export
├── chat/         # ChatSession + PageIndex retriever
└── utils/
```
