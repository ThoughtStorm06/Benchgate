"""Dynamic loader & matcher for modular Markdown performance skills.

Each skill is a standalone `.md` file with YAML frontmatter:
    ---
    name: sql_n_plus_one
    languages: [python]
    triggers: [sqlite3, SELECT, execute, fetchall, cursor, JOIN]
    roles: [analyzer, optimizer]
    description: Eliminating SQL N+1 query loops while preserving outer-join semantics.
    ---

Supports per-repository overrides/additions under `<repo>/.benchgate/skills/*.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent


@dataclass
class SkillDoc:
    name: str
    languages: list[str] = field(default_factory=list)
    triggers: list[str] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    description: str = ""
    body: str = ""
    path: Path = field(default_factory=lambda: SKILLS_DIR)
    source: str = "builtin"


def _parse_list_value(raw: str) -> list[str]:
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [item.strip().strip("'\"") for item in inner.split(",") if item.strip()]
    if text:
        return [text.strip("'\"")]
    return []


def parse_skill_markdown(text: str, path: Path, source: str = "builtin") -> SkillDoc:
    """Parse a Markdown skill file with lightweight YAML frontmatter."""
    meta: dict[str, object] = {}
    body = text

    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            fm_lines = parts[1].splitlines()
            body = parts[2].strip()
            current_list_key: str | None = None
            for line in fm_lines:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if stripped.startswith("- ") and current_list_key:
                    item = stripped[2:].strip().strip("'\"")
                    existing = meta.setdefault(current_list_key, [])
                    if isinstance(existing, list):
                        existing.append(item)
                    continue
                if ":" in stripped:
                    key, val = stripped.split(":", 1)
                    key = key.strip()
                    val = val.strip()
                    if val == "":
                        meta[key] = []
                        current_list_key = key
                    else:
                        current_list_key = None
                        if key in ("languages", "triggers", "roles"):
                            meta[key] = _parse_list_value(val)
                        else:
                            meta[key] = val.strip("'\"")

    name = str(meta.get("name") or path.stem)
    languages = [str(x).lower() for x in (meta.get("languages") or ["all"])]  # type: ignore[union-attr]
    triggers = [str(x) for x in (meta.get("triggers") or [])]  # type: ignore[union-attr]
    roles = [str(x).lower() for x in (meta.get("roles") or ["all"])]  # type: ignore[union-attr]
    description = str(meta.get("description") or "")

    return SkillDoc(
        name=name,
        languages=languages,
        triggers=triggers,
        roles=roles,
        description=description,
        body=body,
        path=path,
        source=source,
    )


def load_all_skills(repo_path: str | Path | None = None) -> list[SkillDoc]:
    """Load built-in skills and overlay any `<repo>/.benchgate/skills/*.md` files."""
    by_name: dict[str, SkillDoc] = {}

    for p in sorted(SKILLS_DIR.glob("*.md")):
        doc = parse_skill_markdown(p.read_text(encoding="utf-8"), p, source="builtin")
        by_name[doc.name] = doc

    if repo_path is not None:
        override_dir = Path(repo_path) / ".benchgate" / "skills"
        if override_dir.is_dir():
            for p in sorted(override_dir.glob("*.md")):
                doc = parse_skill_markdown(
                    p.read_text(encoding="utf-8"), p, source="repo_override"
                )
                by_name[doc.name] = doc

    return list(by_name.values())


def select_skills(
    language: str,
    role: str,
    code_context: str = "",
    skill_tags: list[str] | None = None,
    repo_path: str | Path | None = None,
    max_skills: int = 3,
) -> list[SkillDoc]:
    """Dynamically select matching skills for a role, language, and code snippet."""
    lang_norm = language.lower().strip()
    role_norm = role.lower().strip()
    ctx_lower = code_context.lower()
    requested_tags = {t.lower().strip() for t in (skill_tags or []) if t.strip()}

    scored: list[tuple[int, SkillDoc]] = []
    for skill in load_all_skills(repo_path=repo_path):
        lang_ok = "all" in skill.languages or lang_norm in skill.languages
        role_ok = "all" in skill.roles or role_norm in skill.roles
        if not (lang_ok and role_ok):
            continue

        score = 0
        if skill.name.lower() in requested_tags:
            score += 5
        for trig in skill.triggers:
            if trig.lower() in ctx_lower:
                score += 2
        if skill.source == "repo_override":
            score += 1

        if score > 0 or not code_context:
            scored.append((score, skill))

    scored.sort(key=lambda pair: (-pair[0], pair[1].name))
    return [doc for _, doc in scored[:max_skills]]


def format_skills_for_prompt(skills: list[SkillDoc]) -> str:
    """Render selected skills as compact Markdown sections for prompt injection."""
    if not skills:
        return "(No specialized skills matched.)"
    sections: list[str] = []
    for skill in skills:
        header = f"### Skill: `{skill.name}` ({skill.source})"
        if skill.description:
            header += f"\n*{skill.description}*"
        sections.append(f"{header}\n\n{skill.body.strip()}")
    return "\n\n---\n\n".join(sections)
