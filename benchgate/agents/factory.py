"""Dynamic Google ADK agent factory for BenchGate.

Assembles `LlmAgent` instances at runtime from:
- `benchgate/agents/agents.toml` (role metadata, temperature, tools, skill_tags)
- `benchgate/agents/routing.py` (per-role model resolution + LiteLlm support)
- `benchgate/prompts/loader.py` (external `.md` prompts + per-repo overrides)
- `benchgate/skills/loader.py` (external `.md` skills + per-repo overrides)
- `CodebaseMemory.get_symbol` bound as an ADK function tool for optimizer & verifier.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from benchgate.agents.routing import (
    build_adk_model,
    load_agents_toml,
    resolve_role_model,
)
from benchgate.prompts.loader import get_prompt_path, render_prompt_template
from benchgate.skills.loader import SkillDoc, format_skills_for_prompt, select_skills


_LLM_ACTIVITY_LOCAL = threading.local()


class RunCancelledError(RuntimeError):
    """Raised when a BenchGate run is cancelled by the user."""


def set_llm_activity_callback(cb: Callable[[dict[str, Any]], None] | None) -> None:
    """Register a thread-local callback for live `llm_working` start/heartbeat/done events."""
    _LLM_ACTIVITY_LOCAL.callback = cb


def get_llm_activity_callback() -> Callable[[dict[str, Any]], None] | None:
    return getattr(_LLM_ACTIVITY_LOCAL, "callback", None)


def set_llm_cancel_event(ev: threading.Event | None) -> None:
    """Register a thread-local cancellation event polled during in-flight ADK calls."""
    _LLM_ACTIVITY_LOCAL.cancel_event = ev


def get_llm_cancel_event() -> threading.Event | None:
    return getattr(_LLM_ACTIVITY_LOCAL, "cancel_event", None)


def set_llm_credentials(
    api_keys: dict[str, str] | None = None,
    api_base: str | None = None,
) -> None:
    """Register thread-local per-run vendor API keys & optional base URL (never persisted)."""
    _LLM_ACTIVITY_LOCAL.api_keys = dict(api_keys or {})
    _LLM_ACTIVITY_LOCAL.api_base = str(api_base).strip() if api_base and str(api_base).strip() else None


def get_llm_credentials() -> tuple[dict[str, str], str | None]:
    keys = getattr(_LLM_ACTIVITY_LOCAL, "api_keys", None)
    base = getattr(_LLM_ACTIVITY_LOCAL, "api_base", None)
    return (dict(keys) if keys else {}), base


def _emit_llm_activity(payload: dict[str, Any]) -> None:
    cb = get_llm_activity_callback()
    if cb is not None:
        try:
            cb({"type": "llm_working", **payload})
        except Exception:
            pass


def _default_llm_timeout() -> float:
    raw = os.environ.get("BENCHGATE_LLM_TIMEOUT", "120").strip()
    try:
        return max(5.0, float(raw))
    except ValueError:
        return 120.0


@dataclass
class AgentInvocationResult:
    """Structured result returned by any BenchGate agent wrapper."""

    role: str
    model_used: str
    text: str
    skills_used: list[str] = field(default_factory=list)
    symbols_fetched: list[str] = field(default_factory=list)


def get_role_config(role: str) -> dict[str, Any]:
    """Read a role's section from `agents.toml` dynamically."""
    cfg = load_agents_toml()
    roles = cfg.get("roles", {})
    if role not in roles:
        raise KeyError(f"Role '{role}' is not declared in agents.toml")
    return dict(roles[role])


def resolve_prompt_name(role: str, language: str | None = None) -> str:
    """Pick the prompt filename for a role (with optional per-language dispatch)."""
    role_cfg = get_role_config(role)
    if language:
        by_lang = role_cfg.get("prompt_files_by_language")
        if isinstance(by_lang, dict):
            lang_key = language.lower().strip()
            if lang_key in by_lang:
                return str(by_lang[lang_key])
    return str(role_cfg.get("prompt_file", f"{role}.md"))


def make_get_symbol_tool(
    memory: Any,
    on_lookup: Callable[[str], None] | None = None,
) -> Callable[[str], str]:
    """Create a bounded `get_symbol` ADK function tool backed by `CodebaseMemory`."""

    def get_symbol(name: str) -> str:
        """Fetch the exact source code and signature of a helper symbol from CodebaseMemory.

        Use this before inlining or vectorizing any helper function called by the hotspot
        so you preserve every branch, constant, and edge case.

        Args:
            name: The function, class, or symbol name to look up (e.g. 'apply_vip_discount').

        Returns:
            The sliced symbol source card, or a not-found message.
        """
        if on_lookup is not None:
            on_lookup(name)
        if memory is None:
            return f"Symbol '{name}' unavailable (no CodebaseMemory attached)."
        return str(memory.get_symbol(name))

    return get_symbol


def build_agent_bundle(
    role: str,
    *,
    language: str = "python",
    code_context: str = "",
    prompt_vars: dict[str, Any] | None = None,
    overrides: dict[str, str] | None = None,
    repo_path: str | Path | None = None,
    memory: Any = None,
    on_symbol_lookup: Callable[[str], None] | None = None,
) -> tuple[Any, str, list[SkillDoc], str]:
    """Assemble `(LlmAgent, model_name, matched_skills, rendered_instruction)`.

    All prompt text, skill text, and role metadata are loaded dynamically from
    external `.md` and `.toml` files.
    """
    role_cfg = get_role_config(role)
    model_name, _source = resolve_role_model(
        role, overrides=overrides, repo_path=repo_path
    )
    skill_tags = list(role_cfg.get("skill_tags", []))
    matched_skills = select_skills(
        language=language,
        role=role,
        code_context=code_context,
        skill_tags=skill_tags,
        repo_path=repo_path,
    )
    skills_context = format_skills_for_prompt(matched_skills)

    merged_vars = dict(prompt_vars or {})
    merged_vars.setdefault("skills_context", skills_context)

    prompt_name = resolve_prompt_name(role, language=language)
    prompt_path = get_prompt_path(prompt_name, repo_path=repo_path)
    instruction = render_prompt_template(prompt_path.read_text(encoding="utf-8"), merged_vars)

    tools: list[Any] = []
    declared_tools = list(role_cfg.get("tools", []))
    if "get_symbol" in declared_tools and memory is not None:
        tools.append(make_get_symbol_tool(memory, on_lookup=on_symbol_lookup))

    from google.adk.agents import LlmAgent  # type: ignore[import-not-found]
    from google.genai import types as genai_types  # type: ignore[import-not-found]

    temperature = float(role_cfg.get("temperature", 0.2))
    cred_keys, cred_base = get_llm_credentials()
    adk_model = build_adk_model(model_name, api_keys=cred_keys, api_base=cred_base)

    agent = LlmAgent(
        name=f"benchgate_{role}",
        model=adk_model,
        description=str(role_cfg.get("description", f"BenchGate {role} agent")),
        # Callable bypasses ADK's `{var}` session-state template interpolation,
        # which otherwise crashes on source code containing `{node}` or C++ braces.
        instruction=lambda _ctx, _text=instruction: _text,
        tools=tools,
        generate_content_config=genai_types.GenerateContentConfig(
            temperature=temperature,
        ),
    )
    return agent, model_name, matched_skills, instruction


async def run_adk_agent_async(
    agent: Any,
    user_message: str,
    *,
    app_name: str = "benchgate",
    timeout_s: float | None = None,
) -> str:
    """Execute a Google ADK `LlmAgent` via `InMemoryRunner` with live heartbeat & timeout guard."""
    from google.adk.runners import InMemoryRunner  # type: ignore[import-not-found]
    from google.genai import types as genai_types  # type: ignore[import-not-found]

    effective_timeout = _default_llm_timeout() if timeout_s is None else float(timeout_s)
    role_label = str(getattr(agent, "name", "agent")).removeprefix("benchgate_")
    model_obj = getattr(agent, "model", "")
    model_label = str(getattr(model_obj, "model", model_obj) or "llm")

    t0 = time.monotonic()
    _emit_llm_activity({"role": role_label, "model": model_label, "status": "start", "elapsed_s": 0.0})

    done_flag = asyncio.Event()

    async def _heartbeat_loop() -> None:
        while not done_flag.is_set():
            try:
                await asyncio.wait_for(done_flag.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                _emit_llm_activity(
                    {
                        "role": role_label,
                        "model": model_label,
                        "status": "heartbeat",
                        "elapsed_s": round(time.monotonic() - t0, 1),
                    }
                )

    async def _execute() -> str:
        runner = InMemoryRunner(agent=agent, app_name=app_name)
        user_id = "benchgate_user"
        session_id = f"sess_{uuid.uuid4().hex[:12]}"

        await runner.session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
        )

        content = genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=user_message)],
        )

        chunks: list[str] = []
        final_text = ""
        async for event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=content,
        ):
            ev_content = getattr(event, "content", None)
            if ev_content and getattr(ev_content, "parts", None):
                part_texts = [
                    p.text for p in ev_content.parts if getattr(p, "text", None)
                ]
                if part_texts:
                    joined = "".join(part_texts)
                    if getattr(event, "is_final_response", lambda: False)():
                        final_text = joined
                    else:
                        chunks.append(joined)

        return (final_text or "\n".join(chunks)).strip()

    cancel_ev = get_llm_cancel_event()
    if cancel_ev is not None and cancel_ev.is_set():
        raise RunCancelledError("Run cancelled by user.")

    hb_task = asyncio.create_task(_heartbeat_loop())
    exec_task = asyncio.create_task(_execute())

    async def _cancel_watcher() -> None:
        while not done_flag.is_set():
            if cancel_ev is not None and cancel_ev.is_set():
                exec_task.cancel()
                return
            await asyncio.sleep(0.25)

    cancel_task = asyncio.create_task(_cancel_watcher())
    try:
        result = await asyncio.wait_for(exec_task, timeout=effective_timeout)
        _emit_llm_activity(
            {"role": role_label, "model": model_label, "status": "done", "elapsed_s": round(time.monotonic() - t0, 1)}
        )
        return result
    except asyncio.CancelledError as exc:
        _emit_llm_activity(
            {"role": role_label, "model": model_label, "status": "cancelled", "elapsed_s": round(time.monotonic() - t0, 1)}
        )
        raise RunCancelledError("Run cancelled by user.") from exc
    except asyncio.TimeoutError as exc:
        elapsed = round(time.monotonic() - t0, 1)
        _emit_llm_activity({"role": role_label, "model": model_label, "status": "timeout", "elapsed_s": elapsed})
        raise TimeoutError(
            f"LLM role '{role_label}' ({model_label}) timed out after {effective_timeout:.0f}s."
        ) from exc
    except Exception:
        _emit_llm_activity(
            {"role": role_label, "model": model_label, "status": "error", "elapsed_s": round(time.monotonic() - t0, 1)}
        )
        raise
    finally:
        done_flag.set()
        hb_task.cancel()
        cancel_task.cancel()
        for t in (hb_task, cancel_task):
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass


def run_adk_agent_sync(
    agent: Any,
    user_message: str,
    *,
    app_name: str = "benchgate",
    timeout_s: float | None = None,
) -> str:
    """Synchronous wrapper around `run_adk_agent_async` safe inside or outside an event loop."""
    parent_cb = get_llm_activity_callback()
    parent_cancel = get_llm_cancel_event()
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            run_adk_agent_async(agent, user_message, app_name=app_name, timeout_s=timeout_s)
        )

    def _run_in_thread() -> str:
        set_llm_activity_callback(parent_cb)
        set_llm_cancel_event(parent_cancel)
        try:
            return asyncio.run(
                run_adk_agent_async(agent, user_message, app_name=app_name, timeout_s=timeout_s)
            )
        finally:
            set_llm_activity_callback(None)
            set_llm_cancel_event(None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run_in_thread)
        return future.result()
