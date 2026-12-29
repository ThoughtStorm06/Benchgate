"""Dynamic loader for modular Markdown prompt templates.

Supports per-repository overrides under `<repo>/.benchgate/prompts/<name>.md`
so users can fine-tune prompts without modifying BenchGate's Python code.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

PROMPTS_DIR = Path(__file__).resolve().parent

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")


def _normalize_filename(name: str) -> str:
    return name if name.endswith(".md") else f"{name}.md"


def get_prompt_path(name: str, repo_path: str | Path | None = None) -> Path:
    """Resolve the active path for a prompt template.

    Precedence:
    1. `<repo_path>/.benchgate/prompts/<name>.md` (per-repo fine-tuning override)
    2. `benchgate/prompts/<name>.md` (built-in default)
    """
    filename = _normalize_filename(name)
    if repo_path is not None:
        override = Path(repo_path) / ".benchgate" / "prompts" / filename
        if override.is_file():
            return override
    builtin = PROMPTS_DIR / filename
    if builtin.is_file():
        return builtin
    raise FileNotFoundError(
        f"Prompt template '{filename}' not found in {PROMPTS_DIR}"
        + (f" or {Path(repo_path) / '.benchgate' / 'prompts'}" if repo_path else "")
    )


def render_prompt_template(template: str, variables: dict[str, Any]) -> str:
    """Safely substitute `{key}` placeholders without breaking literal code braces."""
    if not variables:
        return template

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in variables:
            val = variables[key]
            return "" if val is None else str(val)
        return match.group(0)

    return _PLACEHOLDER_RE.sub(_replace, template)


def load_prompt(
    name: str,
    repo_path: str | Path | None = None,
    **variables: Any,
) -> str:
    """Load a prompt Markdown file and render any `{variable}` placeholders."""
    path = get_prompt_path(name, repo_path=repo_path)
    raw = path.read_text(encoding="utf-8")
    return render_prompt_template(raw, variables)


def list_prompts(repo_path: str | Path | None = None) -> dict[str, Path]:
    """Return mapping of prompt stem -> resolved active Path."""
    found: dict[str, Path] = {}
    for p in sorted(PROMPTS_DIR.glob("*.md")):
        found[p.stem] = p
    if repo_path is not None:
        override_dir = Path(repo_path) / ".benchgate" / "prompts"
        if override_dir.is_dir():
            for p in sorted(override_dir.glob("*.md")):
                found[p.stem] = p
    return found
