"""ChatSession: history-bearing chat over loaded papers with PageIndex retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

from resagent.chat.retriever import PageIndexRetriever, RetrievedSnippet
from resagent.config import AppConfig, get_config
from resagent.providers.base import Delta, Message
from resagent.providers.factory import get_provider


SYSTEM_PROMPT = (
    "You are a research assistant. The user has loaded a corpus of arXiv papers. "
    "When asked a question, ground answers in the provided excerpts. "
    "If you do not have enough information from the excerpts, say so plainly. "
    "Cite papers as (FirstAuthor YEAR, arXiv:ID). Be concise."
)


@dataclass
class ChatSession:
    papers: list[str]
    model: Optional[str] = None
    config: Optional[AppConfig] = None
    history: list[Message] = field(default_factory=list)
    _retriever: Optional[PageIndexRetriever] = None
    _max_history_chars: int = 16000

    def __post_init__(self) -> None:
        self.config = self.config or get_config()
        self.model = self.model or self.config.default_summary_model
        self._retriever = PageIndexRetriever(
            self.papers, model=self.config.default_pageindex_model, config=self.config
        )
        if not self.history:
            self.history.append(Message(role="system", content=SYSTEM_PROMPT))

    def add_paper(self, arxiv_id: str) -> None:
        self.papers.append(arxiv_id)
        if self._retriever:
            self._retriever.add_paper(arxiv_id)

    def _build_context(self, query: str) -> list[Message]:
        snippets: list[RetrievedSnippet] = (
            self._retriever.retrieve(query) if self._retriever else []
        )
        context_blocks = [
            f"### {s.paper_title} (arXiv:{s.arxiv_id}) — {s.section_title}\n{s.text}"
            for s in snippets
        ]
        retrieved = "\n\n".join(context_blocks) or "(no excerpts retrieved)"
        msgs = list(self.history)
        msgs.append(
            Message(
                role="user",
                content=f"Question: {query}\n\nRelevant excerpts:\n{retrieved}",
            )
        )
        return self._compact(msgs)

    def _compact(self, msgs: list[Message]) -> list[Message]:
        total = sum(len(m.content) for m in msgs)
        if total <= self._max_history_chars:
            return msgs
        # Drop oldest non-system messages until under the budget.
        head = [m for m in msgs if m.role == "system"]
        tail = [m for m in msgs if m.role != "system"]
        while tail and sum(len(m.content) for m in head + tail) > self._max_history_chars:
            tail.pop(0)
        return head + tail

    def ask(self, query: str) -> str:
        provider = get_provider(
            self.model,
            api_key=(self.config.gemini_api_key or self.config.grok_api_key or self.config.openai_api_key),
        )
        msgs = self._build_context(query)
        c = provider.complete(msgs, temperature=0.2, max_tokens=900)
        self.history.append(Message(role="user", content=query))
        self.history.append(Message(role="assistant", content=c.text))
        return c.text

    def stream(self, query: str) -> Iterator[str]:
        provider = get_provider(
            self.model,
            api_key=(self.config.gemini_api_key or self.config.grok_api_key or self.config.openai_api_key),
        )
        msgs = self._build_context(query)
        chunks: list[str] = []
        for d in provider.stream(msgs, temperature=0.2):
            if d.text:
                chunks.append(d.text)
                yield d.text
        full = "".join(chunks)
        self.history.append(Message(role="user", content=query))
        self.history.append(Message(role="assistant", content=full))

    def save(self, path: str | Path) -> None:
        import json

        Path(path).write_text(
            json.dumps(
                {
                    "papers": self.papers,
                    "model": self.model,
                    "history": [m.__dict__ for m in self.history],
                },
                indent=2,
            )
        )

    @classmethod
    def load(cls, path: str | Path, *, config: Optional[AppConfig] = None) -> "ChatSession":
        import json

        data = json.loads(Path(path).read_text())
        session = cls(papers=data["papers"], model=data.get("model"), config=config)
        session.history = [Message(**m) for m in data.get("history", [])] or session.history
        return session
