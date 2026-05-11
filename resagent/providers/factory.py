"""Provider factory: model-string → concrete LLMProvider instance."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from resagent.providers.base import LLMProvider

_MODELS_TOML = Path(__file__).parent / "models.toml"


@lru_cache(maxsize=1)
def _load_models_toml() -> dict:
    try:
        import tomllib  # type: ignore[attr-defined]
    except ImportError:
        import tomli as tomllib  # type: ignore[no-redef]
    return tomllib.loads(_MODELS_TOML.read_text())


def resolve_model(name: str) -> tuple[str, str]:
    """Return (provider_name, canonical_model). Accepts aliases ("flash", "grok")."""
    data = _load_models_toml()
    aliases = data.get("aliases", {})
    providers = data.get("providers", {})
    if name in aliases:
        name = aliases[name]
    for prefix, provider in providers.items():
        if name.startswith(prefix):
            return provider, name
    # Fall through: assume user passed "<provider>:<model>" form.
    if ":" in name:
        provider, model = name.split(":", 1)
        return provider, model
    raise ValueError(f"Could not resolve provider for model {name!r}")


def get_provider(model: str, *, api_key: Optional[str] = None, **kwargs) -> LLMProvider:
    """Construct a provider for the requested model string."""
    provider_name, canonical = resolve_model(model)

    if provider_name == "gemini":
        from resagent.providers.gemini import GeminiProvider

        return GeminiProvider(model=canonical, api_key=api_key, **kwargs)
    if provider_name == "grok":
        from resagent.providers.grok import GrokProvider

        return GrokProvider(model=canonical, api_key=api_key, **kwargs)
    if provider_name in ("openai", "openai_compat"):
        from resagent.providers.openai_compat import OpenAICompatProvider

        return OpenAICompatProvider(model=canonical, api_key=api_key, **kwargs)
    raise ValueError(f"Unknown provider {provider_name!r}")
