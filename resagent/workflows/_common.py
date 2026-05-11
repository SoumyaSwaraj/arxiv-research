"""Shared helpers for workflow outputs: rendering, exporting, run tracing."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class RunTrace:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    kind: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)

    def record(self, name: str, **info: Any) -> None:
        self.steps.append({"step": name, **info})


class Renderable:
    """Mixin giving workflow outputs the chainable render_html / export_pdf API."""

    _html_path: Optional[Path] = None

    def _payload(self) -> dict:  # subclasses override
        raise NotImplementedError

    def _template(self) -> str:  # subclasses override
        raise NotImplementedError

    def render_html(self, out: str | Path, *, config=None) -> "Renderable":
        from resagent.reports.renderer import render_report

        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        render_report(
            template=self._template(),
            payload=self._payload(),
            out_path=out_path,
            config=config,
        )
        self._html_path = out_path
        return self

    def export_pdf(self, out: str | Path, *, engine: str = "playwright") -> "Renderable":
        from resagent.reports.pdf import export_pdf

        if self._html_path is None:
            raise RuntimeError("Call render_html(...) before export_pdf(...).")
        export_pdf(self._html_path, Path(out), engine=engine)
        return self

    def save_payload(self, path: str | Path) -> "Renderable":
        Path(path).write_text(json.dumps(self._payload(), indent=2, default=str))
        return self
