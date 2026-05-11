"""LLM provider abstraction. Concrete providers implement this protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Optional, Protocol, runtime_checkable


Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class Message:
    role: Role
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None


@dataclass
class Source:
    """A grounding source returned by a web-search-capable provider."""

    url: str
    title: Optional[str] = None
    snippet: Optional[str] = None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Completion:
    text: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    raw: Any = None
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class Delta:
    text: str = ""
    tool_call: Optional[ToolCall] = None
    finish_reason: Optional[str] = None


@dataclass
class WebGroundedResult:
    answer: str
    sources: list[Source]
    model: str
    raw: Any = None


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal protocol every provider implementation satisfies."""

    name: str
    model: str

    def complete(
        self,
        messages: list[Message],
        *,
        tools: Optional[list[dict]] = None,
        response_format: Optional[dict] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Completion: ...

    def stream(
        self,
        messages: list[Message],
        *,
        tools: Optional[list[dict]] = None,
        temperature: float = 0.2,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> Iterator[Delta]: ...

    def supports_web_search(self) -> bool: ...

    def web_search(self, query: str, **kwargs: Any) -> WebGroundedResult:
        """Issue a grounded web query when supported; otherwise raise."""
        ...
