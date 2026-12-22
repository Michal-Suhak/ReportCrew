"""
Prompt templates stored as Markdown files next to this module.

Each prompt lives in ``<name>.md`` and is loaded with ``load_prompt("<name>")``.
"""

from functools import lru_cache
from pathlib import Path

PROMPTS_DIR = Path(__file__).parent


@lru_cache
def load_prompt(name: str) -> str:
    """Return the text of ``<name>.md``; raise FileNotFoundError if it does not exist."""
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()
