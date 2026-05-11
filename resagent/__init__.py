"""resagent — arXiv-driven literature discovery, deep research, and chat over papers."""

from resagent.config import AppConfig, BrandConfig, get_config, set_config
from resagent.workflows.find_relevant import find_relevant
from resagent.workflows.deep_research import deep_research
from resagent.workflows.compare_papers import compare_papers
from resagent.workflows.literature_review import literature_review
from resagent.chat.session import ChatSession

__all__ = [
    "AppConfig",
    "BrandConfig",
    "get_config",
    "set_config",
    "find_relevant",
    "deep_research",
    "compare_papers",
    "literature_review",
    "ChatSession",
]

__version__ = "0.1.0"
