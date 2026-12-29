"""Per-role LLM routing and vendor-agnostic multi-provider model resolution for BenchGate.

Default delegation (built-in Gemini 4 family):
- setup, profiler, analyzer, reporter -> gemini-4-neon
- optimizer, verifier                 -> gemini-helium

Custom vendor models (`vendor/model-id`) work out of the box via either:
1. Google ADK `LiteLlm` (when `litellm` is installed), OR
2. Built-in zero-dependency `VendorAgnosticHttpLlm` (powered by `httpx`) supporting
   Anthropic Messages API and OpenAI / OpenAI-compatible Chat Completions APIs.

Precedence per role:
1. Explicit override (`overrides` dict from CLI/Web UI, including `"*"` / `"all"` global override)
2. `BENCHGATE_<ROLE>_MODEL` environment variable
3. `<repo>/benchgate.toml` `[models]` section
4. `benchgate/agents/agents.toml` `[roles.<role>].default_model`
5. Global `BENCHGATE_MODEL` environment variable
6. Hardcoded role default
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any, AsyncGenerator

from benchgate import get_user_config_dir

AGENTS_TOML_PATH = Path(__file__).resolve().parent / "agents.toml"

ROLES: tuple[str, ...] = (
    "setup",
    "profiler",
    "analyzer",
    "optimizer",
    "verifier",
    "reporter",
)

HARDCODED_ROLE_DEFAULTS: dict[str, str] = {
    "setup": "gemini-4-neon",
    "profiler": "gemini-4-neon",
    "analyzer": "gemini-4-neon",
    "optimizer": "gemini-helium",
    "verifier": "gemini-helium",
    "reporter": "gemini-4-neon",
}

BUILTIN_GEMINI_PRESETS: list[str] = [
    "gemini-4-neon",
    "gemini-helium",
    "gemini-4-carbon",
    "gemini-3.5-flash-lite",
]

PROVIDER_SPECS: dict[str, dict[str, Any]] = {
    "gemini": {
        "id": "gemini",
        "label": "Google Gemini",
        "env_vars": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "default_api_base": None,
    },
    "openai": {
        "id": "openai",
        "label": "OpenAI",
        "env_vars": ("OPENAI_API_KEY",),
        "default_api_base": "https://api.openai.com/v1",
    },
    "anthropic": {
        "id": "anthropic",
        "label": "Anthropic",
        "env_vars": ("ANTHROPIC_API_KEY",),
        "default_api_base": "https://api.anthropic.com/v1",
    },
    "openrouter": {
        "id": "openrouter",
        "label": "OpenRouter",
        "env_vars": ("OPENROUTER_API_KEY",),
        "default_api_base": "https://openrouter.ai/api/v1",
    },
    "groq": {
        "id": "groq",
        "label": "Groq",
        "env_vars": ("GROQ_API_KEY",),
        "default_api_base": "https://api.groq.com/openai/v1",
    },
    "mistral": {
        "id": "mistral",
        "label": "Mistral",
        "env_vars": ("MISTRAL_API_KEY",),
        "default_api_base": "https://api.mistral.ai/v1",
    },
    "deepseek": {
        "id": "deepseek",
        "label": "DeepSeek",
        "env_vars": ("DEEPSEEK_API_KEY",),
        "default_api_base": "https://api.deepseek.com/v1",
    },
    "xai": {
        "id": "xai",
        "label": "xAI (Grok)",
        "env_vars": ("XAI_API_KEY",),
        "default_api_base": "https://api.x.ai/v1",
    },
    "together_ai": {
        "id": "together_ai",
        "label": "Together AI",
        "env_vars": ("TOGETHERAI_API_KEY", "TOGETHER_API_KEY"),
        "default_api_base": "https://api.together.xyz/v1",
    },
    "fireworks_ai": {
        "id": "fireworks_ai",
        "label": "Fireworks AI",
        "env_vars": ("FIREWORKS_API_KEY",),
        "default_api_base": "https://api.fireworks.ai/inference/v1",
    },
    "cohere": {
        "id": "cohere",
        "label": "Cohere",
        "env_vars": ("COHERE_API_KEY",),
        "default_api_base": "https://api.cohere.ai/compatibility/v1",
    },
    "ollama": {
        "id": "ollama",
        "label": "Ollama (Local)",
        "env_vars": ("OLLAMA_API_KEY",),
        "default_api_base": "http://localhost:11434/v1",
    },
}

_PROVIDER_ALIASES: dict[str, str] = {
    "google": "gemini",
    "google-adk": "gemini",
    "vertex_ai": "gemini",
    "vertex": "gemini",
    "together": "together_ai",
    "fireworks": "fireworks_ai",
}


def normalize_provider_id(provider: str) -> str:
    raw = str(provider or "").strip().lower()
    if not raw:
        return "gemini"
    raw = _PROVIDER_ALIASES.get(raw, raw)
    if raw in PROVIDER_SPECS:
        return raw
    return re.sub(r"[^a-z0-9_]+", "_", raw).strip("_") or "custom"


def provider_env_var(provider: str) -> str:
    pid = normalize_provider_id(provider)
    spec = PROVIDER_SPECS.get(pid)
    if spec and spec.get("env_vars"):
        return str(spec["env_vars"][0])
    sanitized = re.sub(r"[^A-Z0-9]+", "_", pid.upper()).strip("_") or "CUSTOM"
    return f"{sanitized}_API_KEY"


def extract_vendor(model_name: str) -> str:
    m = model_name.strip()
    if is_gemini_model(m):
        return "gemini"
    prefix = m.split("/", 1)[0]
    return normalize_provider_id(prefix)


def list_configured_env_providers() -> list[str]:
    """Return normalized provider IDs that currently have credentials configured in env."""
    found: list[str] = []
    if os.environ.get("GOOGLE_GENAI_USE_ENTERPRISE", "").strip().lower() == "true":
        found.append("gemini")
    for pid, spec in PROVIDER_SPECS.items():
        if pid in found:
            continue
        if any(os.environ.get(var, "").strip() for var in spec["env_vars"]):
            found.append(pid)
    # Also detect arbitrary `<VENDOR>_API_KEY` env vars added by users
    for env_name, env_val in os.environ.items():
        if not env_name.endswith("_API_KEY") or not str(env_val).strip():
            continue
        if env_name in ("BENCHGATE_API_KEY",):
            continue
        prefix = env_name[: -len("_API_KEY")].lower()
        pid = normalize_provider_id(prefix)
        if pid and pid not in found:
            found.append(pid)
    return found


def get_custom_models_file() -> Path:
    return get_user_config_dir() / "custom_models.json"


def _save_custom_models(items: list[dict[str, Any]]) -> None:
    path = get_custom_models_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=2), encoding="utf-8")


def load_custom_models() -> list[dict[str, Any]]:
    """Load custom vendor models from `custom_models.json` and `BENCHGATE_CUSTOM_MODELS`."""
    entries: dict[str, dict[str, Any]] = {}
    path = get_custom_models_file()
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if isinstance(item, dict) and item.get("model"):
                        m = str(item["model"]).strip()
                        if m:
                            entries[m] = {
                                "model": m,
                                "vendor": extract_vendor(m),
                                "api_base": (str(item["api_base"]).strip() or None)
                                if item.get("api_base")
                                else None,
                            }
        except Exception:
            pass

    env_raw = os.environ.get("BENCHGATE_CUSTOM_MODELS", "").strip()
    if env_raw:
        default_base = os.environ.get("BENCHGATE_API_BASE", "").strip() or None
        for token in env_raw.split(","):
            m = token.strip()
            if m and m not in entries:
                entries[m] = {
                    "model": m,
                    "vendor": extract_vendor(m),
                    "api_base": default_base,
                }
    return list(entries.values())


def add_custom_model(model_name: str, api_base: str | None = None) -> list[dict[str, Any]]:
    """Register a custom model (`vendor/model-id`) in user config."""
    m = str(model_name or "").strip()
    if not m:
        raise ValueError("Model name cannot be empty.")
    base_clean = str(api_base).strip() if api_base and str(api_base).strip() else None

    path = get_custom_models_file()
    existing: list[dict[str, Any]] = []
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                existing = [i for i in raw if isinstance(i, dict) and i.get("model") != m]
        except Exception:
            existing = []
    existing.append({"model": m, "vendor": extract_vendor(m), "api_base": base_clean})
    _save_custom_models(existing)
    return load_custom_models()


def remove_custom_model(model_name: str) -> list[dict[str, Any]]:
    """Remove a custom model from user config."""
    m = str(model_name or "").strip()
    path = get_custom_models_file()
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                kept = [i for i in raw if isinstance(i, dict) and str(i.get("model", "")).strip() != m]
                _save_custom_models(kept)
        except Exception:
            pass
    return load_custom_models()


def list_available_presets() -> list[str]:
    """Return built-in Gemini 4 family presets followed by registered custom models."""
    out: list[str] = list(BUILTIN_GEMINI_PRESETS)
    for item in load_custom_models():
        m = str(item.get("model", "")).strip()
        if m and m not in out:
            out.append(m)
    return out


def load_agents_toml(path: Path | None = None) -> dict[str, Any]:
    """Load `benchgate/agents/agents.toml` dynamically at runtime."""
    target = path or AGENTS_TOML_PATH
    if not target.is_file():
        return {"roles": {}}
    with target.open("rb") as f:
        return tomllib.load(f)


def load_repo_model_overrides(repo_path: str | Path | None) -> dict[str, str]:
    """Read `[models]` section from `<repo>/benchgate.toml` if present."""
    if repo_path is None:
        return {}
    toml_path = Path(repo_path) / "benchgate.toml"
    if not toml_path.is_file():
        return {}
    try:
        with toml_path.open("rb") as f:
            data = tomllib.load(f)
    except Exception:
        return {}
    models_section = data.get("models")
    if not isinstance(models_section, dict):
        return {}
    return {
        str(k).lower().strip(): str(v).strip()
        for k, v in models_section.items()
        if isinstance(v, str) and v.strip()
    }


def detect_provider(model_name: str) -> str:
    """Return provider label ('google-adk' for native Gemini, or 'litellm:<vendor>' / custom)."""
    m = model_name.strip()
    if "/" not in m:
        return "google-adk"
    prefix = m.split("/", 1)[0].lower()
    if prefix in ("google", "gemini", "vertex_ai"):
        return "google-adk"
    return f"litellm:{prefix}"


def is_gemini_model(model_name: str) -> bool:
    """Return True if the model should route natively via Google ADK / google-genai."""
    return detect_provider(model_name) == "google-adk"


def resolve_credentials_for_model(
    model_name: str,
    api_keys: dict[str, str] | None = None,
    api_base: str | None = None,
) -> tuple[str | None, str | None, bool]:
    """Resolve `(api_key, base_url, from_explicit_override)` for any Gemini or custom vendor model."""
    m = model_name.strip()
    vendor = extract_vendor(m)
    raw_prefix = m.split("/", 1)[0].lower() if "/" in m else vendor
    env_var = provider_env_var(vendor)

    norm_keys: dict[str, str] = {}
    if api_keys:
        for k, v in api_keys.items():
            if isinstance(k, str) and isinstance(v, str) and v.strip():
                norm_keys[k.strip().lower()] = v.strip()

    resolved_key: str | None = None
    from_explicit = False
    for cand_key in (vendor, raw_prefix, env_var.lower(), "*", "default"):
        if cand_key in norm_keys:
            resolved_key = norm_keys[cand_key]
            from_explicit = True
            break

    if resolved_key is None:
        spec = PROVIDER_SPECS.get(vendor)
        env_candidates: list[str] = list(spec["env_vars"]) if spec else []
        if env_var not in env_candidates:
            env_candidates.append(env_var)
        env_candidates.append("BENCHGATE_API_KEY")
        for ev in env_candidates:
            val = os.environ.get(ev, "").strip()
            if val:
                resolved_key = val
                break

    # Resolve base URL
    resolved_base: str | None = None
    if api_base and str(api_base).strip():
        resolved_base = str(api_base).strip().rstrip("/")
        from_explicit = True
    elif f"{vendor}_api_base" in norm_keys:
        resolved_base = norm_keys[f"{vendor}_api_base"].rstrip("/")
        from_explicit = True
    else:
        for item in load_custom_models():
            if item.get("model") == m and item.get("api_base"):
                resolved_base = str(item["api_base"]).rstrip("/")
                break
        if resolved_base is None:
            vendor_env_base = os.environ.get(f"{vendor.upper()}_API_BASE", "").strip()
            global_env_base = os.environ.get("BENCHGATE_API_BASE", "").strip()
            if vendor_env_base:
                resolved_base = vendor_env_base.rstrip("/")
            elif global_env_base and vendor != "gemini":
                resolved_base = global_env_base.rstrip("/")
            else:
                spec_base = PROVIDER_SPECS.get(vendor, {}).get("default_api_base")
                resolved_base = str(spec_base).rstrip("/") if spec_base else None

    return resolved_key, resolved_base, from_explicit


def resolve_role_model(
    role: str,
    overrides: dict[str, str] | None = None,
    repo_path: str | Path | None = None,
) -> tuple[str, str]:
    """Resolve `(model_name, source)` for a single role using strict precedence."""
    role_key = role.lower().strip()
    if role_key not in HARDCODED_ROLE_DEFAULTS:
        raise ValueError(f"Unknown BenchGate role '{role}'. Expected one of {ROLES}.")

    # 1. Explicit override (role-specific first, then global "*"/"all" CLI --model)
    if overrides:
        norm_overrides = {
            str(k).lower().strip(): str(v).strip()
            for k, v in overrides.items()
            if isinstance(v, str) and v.strip()
        }
        if role_key in norm_overrides:
            return norm_overrides[role_key], "cli"
        for global_key in ("*", "all", "default"):
            if global_key in norm_overrides:
                return norm_overrides[global_key], "cli"

    # 2. Per-role environment variable: BENCHGATE_<ROLE>_MODEL
    env_var = f"BENCHGATE_{role_key.upper()}_MODEL"
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        return env_val, f"env:{env_var}"

    # 3. <repo>/benchgate.toml [models]
    repo_models = load_repo_model_overrides(repo_path)
    if role_key in repo_models:
        return repo_models[role_key], "toml"
    if "default" in repo_models:
        return repo_models["default"], "toml"

    # 4. agents.toml [roles.<role>].default_model
    agents_cfg = load_agents_toml()
    role_cfg = agents_cfg.get("roles", {}).get(role_key, {})
    toml_default = str(role_cfg.get("default_model", "")).strip()
    if toml_default:
        return toml_default, "default"

    # 5. Global BENCHGATE_MODEL env var
    global_env = os.environ.get("BENCHGATE_MODEL", "").strip()
    if global_env:
        return global_env, "env:BENCHGATE_MODEL"

    # 6. Hardcoded fallback
    return HARDCODED_ROLE_DEFAULTS[role_key], "default"


def resolve_all_models(
    overrides: dict[str, str] | None = None,
    repo_path: str | Path | None = None,
) -> dict[str, str]:
    """Return `{role: active_model}` for every BenchGate role."""
    return {
        role: resolve_role_model(role, overrides=overrides, repo_path=repo_path)[0]
        for role in ROLES
    }


def describe_routing(
    overrides: dict[str, str] | None = None,
    repo_path: str | Path | None = None,
) -> dict[str, dict[str, str]]:
    """Return full routing metadata per role for CLI (`benchgate models`) & Web UI."""
    agents_cfg = load_agents_toml()
    roles_section = agents_cfg.get("roles", {})
    result: dict[str, dict[str, str]] = {}
    for role in ROLES:
        model, source = resolve_role_model(role, overrides=overrides, repo_path=repo_path)
        role_cfg = roles_section.get(role, {})
        result[role] = {
            "model": model,
            "source": source,
            "provider": detect_provider(model),
            "vendor": extract_vendor(model),
            "env_var": f"BENCHGATE_{role.upper()}_MODEL",
            "default": str(role_cfg.get("default_model") or HARDCODED_ROLE_DEFAULTS[role]),
            "description": str(role_cfg.get("description") or ""),
        }
    return result


def _extract_system_instruction(llm_request: Any) -> str:
    cfg = getattr(llm_request, "config", None)
    sys_inst = getattr(cfg, "system_instruction", None)
    if not sys_inst:
        return ""
    if isinstance(sys_inst, str):
        return sys_inst
    if isinstance(sys_inst, list):
        chunks = []
        for item in sys_inst:
            chunks.append(item if isinstance(item, str) else str(getattr(item, "text", item)))
        return "\n".join(c for c in chunks if c)
    parts = getattr(sys_inst, "parts", None)
    if parts:
        return "\n".join(str(p.text) for p in parts if getattr(p, "text", None))
    return str(sys_inst)


def _schema_to_dict(schema: Any) -> dict[str, Any]:
    if schema is None:
        return {"type": "object", "properties": {}}
    if isinstance(schema, dict):
        d = dict(schema)
    elif hasattr(schema, "model_dump"):
        d = schema.model_dump(exclude_none=True)
    else:
        return {"type": "object", "properties": {}}

    def _lower_types(obj: Any) -> Any:
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "type" and isinstance(v, str):
                    out[k] = v.lower()
                else:
                    out[k] = _lower_types(v)
            return out
        if isinstance(obj, list):
            return [_lower_types(x) for x in obj]
        return obj

    return _lower_types(d)


def _extract_tool_declarations(llm_request: Any) -> list[dict[str, Any]]:
    cfg = getattr(llm_request, "config", None)
    tools = getattr(cfg, "tools", None) or []
    decls: list[dict[str, Any]] = []
    for tool in tools:
        fds = getattr(tool, "function_declarations", None) or []
        for fd in fds:
            name = getattr(fd, "name", None)
            if not name:
                continue
            params = getattr(fd, "parameters_json_schema", None) or getattr(fd, "parameters", None)
            decls.append(
                {
                    "name": str(name),
                    "description": str(getattr(fd, "description", "") or ""),
                    "parameters": _schema_to_dict(params),
                }
            )
    return decls


def _build_vendor_http_llm_class():
    from google.adk.models._capabilities import LlmCapabilities  # type: ignore[import-not-found]
    from google.adk.models.base_llm import BaseLlm  # type: ignore[import-not-found]
    from google.adk.models.llm_response import LlmResponse  # type: ignore[import-not-found]
    from google.genai import types  # type: ignore[import-not-found]

    class VendorAgnosticHttpLlm(BaseLlm):
        """Zero-dependency HTTP BaseLlm supporting Anthropic & OpenAI-compatible vendors."""

        vendor: str
        remote_model: str
        api_key: str | None = None
        api_base: str | None = None

        @property
        def capabilities(self) -> LlmCapabilities:
            return LlmCapabilities(output_schema_and_tools=True)

        async def generate_content_async(
            self,
            llm_request: Any,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            import httpx

            base = (self.api_base or "").rstrip("/")
            if not base:
                raise RuntimeError(
                    f"No API base URL configured for custom vendor '{self.vendor}' (model '{self.model}'). "
                    f"Pass --api-base URL or set {self.vendor.upper()}_API_BASE / BENCHGATE_API_BASE."
                )
            if not self.api_key and self.vendor != "ollama":
                env_var = provider_env_var(self.vendor)
                raise RuntimeError(
                    f"Missing API key for vendor '{self.vendor}' (model '{self.model}'). "
                    f"Set {env_var}, pass --api-key / --provider-key {self.vendor}=KEY, "
                    f"or enter it in the Web Workbench 'Keys & Models' modal."
                )

            sys_text = _extract_system_instruction(llm_request)
            decls = _extract_tool_declarations(llm_request)
            cfg = getattr(llm_request, "config", None)
            temperature = getattr(cfg, "temperature", None)

            if self.vendor == "anthropic":
                messages: list[dict[str, Any]] = []
                for content in getattr(llm_request, "contents", None) or []:
                    role = "assistant" if getattr(content, "role", "user") == "model" else "user"
                    blocks: list[dict[str, Any]] = []
                    for part in getattr(content, "parts", None) or []:
                        if getattr(part, "text", None):
                            blocks.append({"type": "text", "text": part.text})
                        elif getattr(part, "function_call", None):
                            fc = part.function_call
                            blocks.append(
                                {
                                    "type": "tool_use",
                                    "id": str(getattr(fc, "id", None) or f"toolu_{fc.name}"),
                                    "name": str(fc.name),
                                    "input": dict(getattr(fc, "args", None) or {}),
                                }
                            )
                        elif getattr(part, "function_response", None):
                            fr = part.function_response
                            role = "user"
                            blocks.append(
                                {
                                    "type": "tool_result",
                                    "tool_use_id": str(getattr(fr, "id", None) or f"toolu_{fr.name}"),
                                    "content": json.dumps(getattr(fr, "response", None), default=str),
                                }
                            )
                    if blocks:
                        messages.append({"role": role, "content": blocks})

                payload: dict[str, Any] = {
                    "model": self.remote_model,
                    "max_tokens": 4096,
                    "messages": messages or [{"role": "user", "content": "Respond."}],
                }
                if sys_text:
                    payload["system"] = sys_text
                if temperature is not None:
                    payload["temperature"] = float(temperature)
                if decls:
                    payload["tools"] = [
                        {
                            "name": d["name"],
                            "description": d["description"],
                            "input_schema": d["parameters"],
                        }
                        for d in decls
                    ]
                headers = {
                    "x-api-key": self.api_key or "",
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                }
                async with httpx.AsyncClient(timeout=120.0) as client:
                    resp = await client.post(f"{base}/messages", headers=headers, json=payload)
                    resp.raise_for_status()
                    data = resp.json()

                out_parts: list[types.Part] = []
                for block in data.get("content", []):
                    if block.get("type") == "text" and block.get("text"):
                        out_parts.append(types.Part.from_text(text=str(block["text"])))
                    elif block.get("type") == "tool_use":
                        fc_part = types.Part.from_function_call(
                            name=str(block.get("name", "")),
                            args=dict(block.get("input") or {}),
                        )
                        if block.get("id") and getattr(fc_part, "function_call", None) is not None:
                            try:
                                fc_part.function_call.id = str(block["id"])
                            except Exception:
                                pass
                        out_parts.append(fc_part)
                yield LlmResponse(
                    content=types.Content(role="model", parts=out_parts),
                    partial=False,
                    turn_complete=True,
                )
                return

            # OpenAI / OpenAI-compatible Chat Completions API
            oai_messages: list[dict[str, Any]] = []
            if sys_text:
                oai_messages.append({"role": "system", "content": sys_text})
            for content in getattr(llm_request, "contents", None) or []:
                raw_role = getattr(content, "role", "user")
                text_buf: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                tool_msgs: list[dict[str, Any]] = []
                for part in getattr(content, "parts", None) or []:
                    if getattr(part, "text", None):
                        text_buf.append(str(part.text))
                    elif getattr(part, "function_call", None):
                        fc = part.function_call
                        tool_calls.append(
                            {
                                "id": str(getattr(fc, "id", None) or f"call_{fc.name}"),
                                "type": "function",
                                "function": {
                                    "name": str(fc.name),
                                    "arguments": json.dumps(dict(getattr(fc, "args", None) or {})),
                                },
                            }
                        )
                    elif getattr(part, "function_response", None):
                        fr = part.function_response
                        tool_msgs.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(getattr(fr, "id", None) or f"call_{fr.name}"),
                                "content": json.dumps(getattr(fr, "response", None), default=str),
                            }
                        )
                if raw_role == "model":
                    msg: dict[str, Any] = {"role": "assistant"}
                    if text_buf:
                        msg["content"] = "\n".join(text_buf)
                    else:
                        msg["content"] = None
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                    oai_messages.append(msg)
                elif tool_msgs:
                    oai_messages.extend(tool_msgs)
                    if text_buf:
                        oai_messages.append({"role": "user", "content": "\n".join(text_buf)})
                elif text_buf:
                    oai_messages.append({"role": "user", "content": "\n".join(text_buf)})

            payload = {
                "model": self.remote_model,
                "messages": oai_messages or [{"role": "user", "content": "Respond."}],
            }
            if temperature is not None:
                payload["temperature"] = float(temperature)
            if decls:
                payload["tools"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": d["name"],
                            "description": d["description"],
                            "parameters": d["parameters"],
                        },
                    }
                    for d in decls
                ]
            headers = {"content-type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            async with httpx.AsyncClient(timeout=120.0) as client:
                resp = await client.post(f"{base}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()

            choices = data.get("choices") or []
            msg_obj = choices[0].get("message", {}) if choices else {}
            out_parts = []
            if msg_obj.get("content"):
                out_parts.append(types.Part.from_text(text=str(msg_obj["content"])))
            for tc in msg_obj.get("tool_calls") or []:
                fn_obj = tc.get("function") or {}
                raw_args = fn_obj.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    parsed_args = {}
                fc_part = types.Part.from_function_call(
                    name=str(fn_obj.get("name", "")),
                    args=parsed_args,
                )
                if tc.get("id") and getattr(fc_part, "function_call", None) is not None:
                    try:
                        fc_part.function_call.id = str(tc["id"])
                    except Exception:
                        pass
                out_parts.append(fc_part)

            yield LlmResponse(
                content=types.Content(role="model", parts=out_parts),
                partial=False,
                turn_complete=True,
            )

    return VendorAgnosticHttpLlm


def build_adk_model(
    model_name: str,
    api_keys: dict[str, str] | None = None,
    api_base: str | None = None,
) -> Any:
    """Build a model object suitable for `google.adk.agents.LlmAgent(model=...)`.

    - Native Gemini 4 models return a model string by default, or a `Gemini` instance
      with scoped `client_kwargs={"api_key": ...}` when a per-run key/base is supplied.
    - Non-Gemini `vendor/model` strings use ADK `LiteLlm` if `litellm` is installed,
      otherwise fall back automatically to the built-in zero-dependency `VendorAgnosticHttpLlm`.
    """
    m = model_name.strip()
    key, base, is_explicit = resolve_credentials_for_model(
        m, api_keys=api_keys, api_base=api_base
    )

    if is_gemini_model(m):
        clean_m = m.split("/", 1)[1] if m.lower().startswith(("google/", "gemini/")) else m
        if is_explicit and (key or base):
            from google.adk.models.google_llm import Gemini  # type: ignore[import-not-found]

            kwargs: dict[str, Any] = {"model": clean_m}
            if key:
                kwargs["client_kwargs"] = {"api_key": key}
            if base:
                kwargs["base_url"] = base
            return Gemini(**kwargs)
        return clean_m

    vendor = extract_vendor(m)
    remote_model = m.split("/", 1)[1] if "/" in m else m

    if importlib.util.find_spec("litellm") is not None:
        from google.adk.models.lite_llm import LiteLlm  # type: ignore[import-not-found]

        ll_kwargs: dict[str, Any] = {"model": m}
        if key:
            ll_kwargs["api_key"] = key
        if base:
            ll_kwargs["api_base"] = base
        return LiteLlm(**ll_kwargs)

    http_llm_cls = _build_vendor_http_llm_class()
    return http_llm_cls(
        model=m,
        vendor=vendor,
        remote_model=remote_model,
        api_key=key,
        api_base=base,
    )
