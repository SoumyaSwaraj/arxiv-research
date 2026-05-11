"""Application and brand configuration."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from resagent.brand import default_palette


class BrandConfig(BaseModel):
    name: str = "resagent"
    logo_path: Optional[str] = None
    primary: str = "#0B5FFF"
    secondary: str = "#111827"
    accent: str = "#22C55E"
    background: str = "#FFFFFF"
    text: str = "#0F172A"
    muted: str = "#64748B"
    font_heading: str = "Inter, system-ui, sans-serif"
    font_body: str = "Inter, system-ui, sans-serif"
    font_mono: str = "JetBrains Mono, ui-monospace, monospace"
    chart_palette: list[str] = Field(default_factory=list)
    footer_html: Optional[str] = None

    @field_validator("chart_palette")
    @classmethod
    def _fill_palette(cls, v: list[str]) -> list[str]:
        return v or []

    def palette(self) -> list[str]:
        return self.chart_palette or default_palette(self.primary, self.accent, self.secondary)


class AppConfig(BaseModel):
    brand: BrandConfig = Field(default_factory=BrandConfig)
    storage: Literal["local", "s3"] = "local"
    local_root: Path = Field(default_factory=lambda: Path.home() / ".resagent")
    s3_bucket: Optional[str] = None
    s3_prefix: str = "resagent/"
    default_summary_model: str = "gemini-2.5-flash"
    default_research_model: str = "grok-4"
    default_pageindex_model: str = "gemini-2.5-flash"
    arxiv_max_results: int = 50
    concurrency: int = 6
    request_timeout_s: int = 60

    # Provider API keys (loaded from env by default)
    gemini_api_key: Optional[str] = None
    grok_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None

    model_config = {"arbitrary_types_allowed": True}

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            gemini_api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"),
            grok_api_key=os.environ.get("GROK_API_KEY") or os.environ.get("XAI_API_KEY"),
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
        )

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AppConfig":
        """Load from ~/.resagent/config.toml (or given path) layered over env."""
        path = path or (Path.home() / ".resagent" / "config.toml")
        cfg = cls.from_env()
        if path.exists():
            try:
                import tomllib  # type: ignore[attr-defined]
            except ImportError:  # py<3.11
                import tomli as tomllib  # type: ignore[no-redef]
            data = tomllib.loads(path.read_text())
            cfg = cfg.model_copy(update=data)
        return cfg


# Process-level singleton (overridable per call).
_CONFIG: Optional[AppConfig] = None


def get_config() -> AppConfig:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = AppConfig.load()
    return _CONFIG


def set_config(cfg: AppConfig) -> None:
    global _CONFIG
    _CONFIG = cfg
