"""FastAPI live demo dashboard and SSE backend for BenchGate."""

from __future__ import annotations

import asyncio
import io
import json
import os
import queue
import re
import threading
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from benchgate import load_benchgate_env, resolve_repo_input_path
from benchgate.agents.factory import set_llm_credentials
from benchgate.agents.routing import (
    BUILTIN_GEMINI_PRESETS,
    HARDCODED_ROLE_DEFAULTS,
    PROVIDER_SPECS,
    add_custom_model,
    describe_routing,
    list_available_presets,
    list_configured_env_providers,
    load_custom_models,
    normalize_provider_id,
    provider_env_var,
    remove_custom_model,
)
from benchgate.agents.setup_agent import (
    SetupAgent,
    deterministic_fallback_setup_plan,
    inspect_repo,
)
from benchgate.cli import reset_demo_files
from benchgate.harness.orchestrator import BenchGateHarness
from benchgate.harness.report import render_html_report, render_markdown_report
from benchgate.languages.base import default_registry
from benchgate.memory import CodebaseMemory
from benchgate.models import HotspotResult, RunConfig, SessionReport
from benchgate.prompts.loader import PROMPTS_DIR, list_prompts
from benchgate.registry import resolve_targets
from benchgate.skills.loader import SKILLS_DIR, load_all_skills

load_benchgate_env()

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"
ICON_SVG = STATIC_DIR / "benchgate-icon.svg"
if os.access(Path.cwd(), os.W_OK):
    DEFAULT_RUNS_DIR = Path(".benchgate_runs")
    DEFAULT_UPLOADS_DIR = Path(".benchgate_uploads")
else:
    DEFAULT_RUNS_DIR = Path.home() / ".cache" / "benchgate" / "runs"
    DEFAULT_UPLOADS_DIR = Path.home() / ".cache" / "benchgate" / "uploads"
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_UPLOAD_IGNORE_PARTS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache"})

app = FastAPI(
    title="BenchGate Live Dashboard",
    description="Dual-loop polyglot performance optimization & tail-latency CI gatekeeper.",
    version="0.2.0",
)

_raw_origins = os.environ.get("BENCHGATE_ALLOWED_ORIGINS", "*").strip()
_allowed_origins = (
    ["*"]
    if not _raw_origins or _raw_origins == "*"
    else [o.strip() for o in _raw_origins.split(",") if o.strip()]
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@dataclass
class RunSession:
    """In-memory state for an active or completed BenchGate web run."""

    run_id: str
    config: RunConfig
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    events_history: list[dict[str, Any]] = field(default_factory=list)
    subscribers: list[queue.Queue[dict[str, Any] | None]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    gate_event: threading.Event = field(default_factory=threading.Event)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    gate_decision: str = "approve_continue"
    gate_apply_patch: bool | None = None
    cancelled: bool = False
    done: bool = False
    error: str | None = None
    report: SessionReport | None = None
    api_keys: dict[str, str] = field(default_factory=dict, repr=False)
    api_base: str | None = None

    def publish(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.events_history.append(event)
            for sub in list(self.subscribers):
                sub.put(event)

    def finish(self) -> None:
        with self.lock:
            self.done = True
            for sub in list(self.subscribers):
                sub.put(None)

    def subscribe(self) -> tuple[list[dict[str, Any]], queue.Queue[dict[str, Any] | None], bool]:
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        with self.lock:
            replay = list(self.events_history)
            already_done = self.done
            if not already_done:
                self.subscribers.append(q)
        return replay, q, already_done

    def unsubscribe(self, q: queue.Queue[dict[str, Any] | None]) -> None:
        with self.lock:
            if q in self.subscribers:
                self.subscribers.remove(q)


_SESSIONS: dict[str, RunSession] = {}
_SESSIONS_LOCK = threading.Lock()


class IndexRequest(BaseModel):
    repo_path: str = "shop_metrics_demo"


class SetupPreviewRequest(BaseModel):
    repo_path: str = "shop_metrics_demo"
    dry_run: bool = True
    setup_model: str | None = None
    api_keys: dict[str, str] = Field(default_factory=dict)
    api_base: str | None = None


class StartRunRequest(BaseModel):
    repo_path: str = "shop_metrics_demo"
    targets: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=lambda: ["python", "c", "cpp"])
    entrypoint: str | None = None
    runs: int = 50
    warmup: int = 5
    max_retries: int = 3
    min_p99_improvement_pct: float = 5.0
    dry_run: bool = True
    auto_approve: bool = False
    apply_patches: bool = False
    use_pytest: bool = True
    discover: bool = True
    synthesize_tests: str = "auto"
    concurrency: int = 1
    setup_mode: str = "auto"
    keep_setup_env: bool = False
    role_models: dict[str, str] = Field(default_factory=dict)
    api_keys: dict[str, str] = Field(default_factory=dict)
    api_base: str | None = None


class KeyConfigRequest(BaseModel):
    provider: str = "gemini"
    api_key: str
    persist: bool = False


class CustomModelRequest(BaseModel):
    action: str = Field(default="add", pattern="^(add|remove)$")
    model: str
    api_base: str | None = None


class DecisionRequest(BaseModel):
    decision: str
    apply_patch: bool | None = None


def _get_allowed_repo_roots() -> list[Path]:
    raw = os.environ.get("BENCHGATE_ALLOWED_REPO_ROOTS", "").strip()
    if not raw:
        return []
    return [Path(p.strip()).resolve() for p in raw.split(os.pathsep) if p.strip()]


def _resolve_repo_or_file(repo_path: str) -> tuple[Path, str | None]:
    """Resolve a user-supplied path as either a repository directory or a single source file.

    Returns `(repo_root, single_file_rel_path_or_None)`.
    """
    allowed = _get_allowed_repo_roots()
    if allowed:
        p = Path(repo_path).expanduser().resolve()
        if not any(p == a or p.is_relative_to(a) for a in allowed):
            raise HTTPException(
                status_code=403,
                detail=f"Path '{repo_path}' is outside BENCHGATE_ALLOWED_REPO_ROOTS.",
            )
    else:
        p = resolve_repo_input_path(repo_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {repo_path}")
    if p.is_file():
        return p.parent, p.name
    if not p.is_dir():
        raise HTTPException(status_code=400, detail=f"Unsupported path: {repo_path}")
    return p, None


def _validate_repo_path(repo_path: str) -> Path:
    root, _ = _resolve_repo_or_file(repo_path)
    return root


def _load_persisted_report(run_id: str) -> SessionReport | None:
    if not _SAFE_RUN_ID_RE.match(run_id):
        return None
    session_file = (DEFAULT_RUNS_DIR / run_id / "session.json").resolve()
    runs_root = DEFAULT_RUNS_DIR.resolve()
    if not session_file.is_relative_to(runs_root) or not session_file.is_file():
        return None
    try:
        data = json.loads(session_file.read_text(encoding="utf-8"))
        return SessionReport.model_validate(data)
    except Exception:
        return None


def _summarize_report(report: SessionReport, *, active: bool = False) -> dict[str, Any]:
    accepted = sum(1 for r in report.results if r.accepted)
    total = len(report.results)
    speedups: list[float] = []
    for r in report.results:
        if r.accepted and r.final_metrics and r.final_metrics.p99_ms > 0:
            speedups.append(round(r.baseline.p99_ms / r.final_metrics.p99_ms, 2))
    return {
        "run_id": report.run_id,
        "repo_path": report.repo_path,
        "timestamp": report.timestamp,
        "status": "running" if active else "completed",
        "dry_run": report.config.dry_run,
        "accepted": accepted,
        "total": total,
        "max_speedup_x": max(speedups) if speedups else 1.0,
        "role_models": report.role_models,
    }


@app.get("/", response_class=HTMLResponse)
def serve_index() -> HTMLResponse:
    if not INDEX_HTML.is_file():
        raise HTTPException(status_code=500, detail="Dashboard static/index.html is missing.")
    return HTMLResponse(content=INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/favicon.svg")
@app.get("/favicon.ico")
@app.get("/static/benchgate-icon.svg")
def serve_icon() -> Response:
    if not ICON_SVG.is_file():
        raise HTTPException(status_code=404, detail="benchgate-icon.svg is missing.")
    return Response(
        content=ICON_SVG.read_bytes(),
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    reg = default_registry()
    return {
        "status": "ok",
        "languages": [a.language for a in reg.all_adapters()],
    }


@app.get("/api/adapters")
def api_adapters() -> dict[str, Any]:
    """Return all registered LanguageAdapters dynamically from LanguageRegistry."""
    reg = default_registry()
    adapters = [
        {
            "language": a.language,
            "extensions": sorted(list(a.extensions)),
            "class_name": type(a).__name__,
        }
        for a in reg.all_adapters()
    ]
    return {"count": len(adapters), "adapters": adapters}


@app.get("/api/fs/browse")
def api_fs_browse(path: str | None = Query(default=None)) -> dict[str, Any]:
    """Browse local directories for Drive-style repository selection."""
    allowed = _get_allowed_repo_roots()
    if path and path.strip():
        target = Path(path).expanduser().resolve()
    elif allowed:
        target = allowed[0]
    else:
        target = Path.cwd().resolve()

    if allowed and not any(target == a or target.is_relative_to(a) for a in allowed):
        raise HTTPException(
            status_code=403,
            detail=f"Directory '{target}' is outside BENCHGATE_ALLOWED_REPO_ROOTS.",
        )
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Directory not found: {target}")

    parent = target.parent if target.parent != target else None
    if parent is not None and allowed and not any(parent == a or parent.is_relative_to(a) for a in allowed):
        parent = None

    reg = default_registry()
    supported_exts = {ext.lower() for a in reg.all_adapters() for ext in a.extensions}
    entries: list[dict[str, Any]] = []
    try:
        children = sorted(
            target.iterdir(),
            key=lambda p: (0 if p.is_dir() else 1, p.name.lower()),
        )
        for child in children:
            if child.name.startswith(".") and child.name not in (".", ".."):
                continue
            if child.is_dir():
                if child.name in ("__pycache__", "node_modules", "venv", ".venv"):
                    continue
                badges: list[str] = []
                if (child / "benchgate.toml").is_file():
                    badges.append("benchgate.toml")
                if (child / ".git").exists():
                    badges.append("git")
                if (child / "pyproject.toml").is_file() or (child / "setup.py").is_file():
                    badges.append("python")
                if (child / "CMakeLists.txt").is_file():
                    badges.append("cmake")
                if (child / "Makefile").is_file():
                    badges.append("make")
                entries.append(
                    {
                        "name": child.name,
                        "path": str(child.resolve()),
                        "kind": "dir",
                        "badges": badges,
                    }
                )
            elif child.is_file() and child.suffix.lower() in supported_exts:
                adapter = reg.for_path(child)
                entries.append(
                    {
                        "name": child.name,
                        "path": str(child.resolve()),
                        "kind": "file",
                        "badges": [adapter.language] if adapter else [],
                    }
                )
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Permission denied reading directory: {target}")

    # Build clickable breadcrumbs + quick-access shortcuts (VS Code Open Folder style)
    breadcrumbs: list[dict[str, str]] = []
    for anc in reversed([target, *target.parents]):
        if allowed and not any(anc == a or anc.is_relative_to(a) for a in allowed):
            continue
        breadcrumbs.append({"name": anc.name or str(anc), "path": str(anc)})

    shortcuts: list[dict[str, str]] = []
    candidates = [
        ("Workspace", Path.cwd().resolve()),
        ("Projects", (Path.home() / "projects").resolve()),
        ("Home", Path.home().resolve()),
    ]
    seen_sc: set[str] = set()
    for label, sc_path in candidates:
        if not sc_path.is_dir():
            continue
        if allowed and not any(sc_path == a or sc_path.is_relative_to(a) for a in allowed):
            continue
        sp = str(sc_path)
        if sp not in seen_sc:
            seen_sc.add(sp)
            shortcuts.append({"label": label, "path": sp})

    return {
        "current": str(target),
        "parent": str(parent) if parent else None,
        "breadcrumbs": breadcrumbs,
        "shortcuts": shortcuts,
        "entries": entries[:200],
    }


def _safe_rel_upload_path(raw_name: str) -> Path | None:
    norm = raw_name.replace("\\", "/").lstrip("/")
    if not norm:
        return None
    parts = [p for p in norm.split("/") if p and p != "."]
    if not parts or any(p == ".." for p in parts):
        raise HTTPException(status_code=400, detail=f"Invalid upload path traversal: {raw_name}")
    if any(p in _UPLOAD_IGNORE_PARTS for p in parts):
        return None
    return Path(*parts)


@app.post("/api/codebase/upload")
async def api_codebase_upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Drive-style local folder or .zip repository upload into .benchgate_uploads/."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    upload_id = f"upload_{stamp}_{uuid.uuid4().hex[:6]}"
    upload_root = (DEFAULT_UPLOADS_DIR / upload_id).resolve()
    upload_root.mkdir(parents=True, exist_ok=True)

    written = 0
    if len(files) == 1 and (files[0].filename or "").lower().endswith(".zip"):
        raw_bytes = await files[0].read()
        try:
            zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid .zip archive.")
        with zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                rel = _safe_rel_upload_path(member.filename)
                if rel is None:
                    continue
                dest = (upload_root / rel).resolve()
                if not dest.is_relative_to(upload_root):
                    raise HTTPException(status_code=400, detail=f"Zip-slip blocked: {member.filename}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))
                written += 1
    else:
        for uf in files:
            rel = _safe_rel_upload_path(uf.filename or "")
            if rel is None:
                continue
            dest = (upload_root / rel).resolve()
            if not dest.is_relative_to(upload_root):
                raise HTTPException(status_code=400, detail=f"Path traversal blocked: {uf.filename}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(await uf.read())
            written += 1

    if written == 0:
        raise HTTPException(status_code=400, detail="No valid source files found in upload.")

    # If the upload wrapped everything in a single top-level folder (standard folder/zip upload), unwrap it
    top_children = [p for p in upload_root.iterdir() if not p.name.startswith("__MACOSX")]
    repo_root = top_children[0] if (len(top_children) == 1 and top_children[0].is_dir()) else upload_root

    reg = default_registry()
    memory = CodebaseMemory(repo_root)
    sync_stats = memory.sync(reg)
    targets = resolve_targets(repo_root, registry=reg, memory=memory)
    return {
        "upload_id": upload_id,
        "repo_path": str(repo_root.resolve()),
        "files_uploaded": written,
        "sync": sync_stats,
        "summary": memory.get_summary(),
        "targets": [t.model_dump(mode="json") for t in targets],
    }


@app.get("/api/ready")
def api_ready() -> dict[str, Any]:
    reg = default_registry()
    return {
        "ready": True,
        "languages": [a.language for a in reg.all_adapters()],
        "static_ui": INDEX_HTML.is_file(),
        "icon_svg": ICON_SVG.is_file(),
        "prompts_count": len(list_prompts()),
        "skills_count": len(load_all_skills()),
    }


def _allow_persist_keys() -> bool:
    return os.environ.get("BENCHGATE_DISABLE_KEY_PERSIST", "").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    )


@app.get("/api/config/status")
def api_config_status() -> dict[str, Any]:
    reg = default_registry()
    configured_providers = list_configured_env_providers()
    providers_meta = [
        {
            "id": spec["id"],
            "label": spec["label"],
            "env_var": spec["env_vars"][0],
            "default_api_base": spec["default_api_base"],
        }
        for spec in PROVIDER_SPECS.values()
    ]
    return {
        "api_key_configured": len(configured_providers) > 0,
        "configured_providers": configured_providers,
        "providers": providers_meta,
        "custom_models": load_custom_models(),
        "allow_persist_keys": _allow_persist_keys(),
        "languages": [a.language for a in reg.all_adapters()],
        "allowed_roots": [str(p) for p in _get_allowed_repo_roots()],
        "runs_dir": str(DEFAULT_RUNS_DIR.resolve()),
    }


@app.post("/api/config/keys")
def api_config_keys(req: KeyConfigRequest) -> dict[str, Any]:
    key_val = req.api_key.strip()
    if not key_val:
        raise HTTPException(status_code=400, detail="API key cannot be empty.")
    norm_prov = normalize_provider_id(req.provider)
    env_var = provider_env_var(norm_prov)
    if req.persist:
        if not _allow_persist_keys():
            raise HTTPException(
                status_code=403,
                detail="Persisting API keys to server disk is disabled (BENCHGATE_DISABLE_KEY_PERSIST=1). Keys are kept in your browser session only.",
            )
        from benchgate import get_user_env_file
        from benchgate.cli import _upsert_env_file

        _upsert_env_file(get_user_env_file(), {env_var: key_val})
        os.environ[env_var] = key_val
        return {
            "status": "saved",
            "provider": norm_prov,
            "env_var": env_var,
            "persisted": True,
        }
    return {
        "status": "validated",
        "provider": norm_prov,
        "env_var": env_var,
        "persisted": False,
    }


@app.post("/api/config/models")
def api_config_models(req: CustomModelRequest) -> dict[str, Any]:
    model_name = req.model.strip()
    if not model_name:
        raise HTTPException(status_code=400, detail="Model name cannot be empty.")
    if req.action == "add":
        updated = add_custom_model(model_name, api_base=req.api_base)
    else:
        updated = remove_custom_model(model_name)
    return {
        "status": "ok",
        "custom_models": updated,
        "presets": list_available_presets(),
    }


@app.get("/api/models")
def api_models(repo: str | None = Query(default="shop_metrics_demo")) -> dict[str, Any]:
    repo_path = Path(repo) if repo else None
    routing = describe_routing(repo_path=repo_path if (repo_path and repo_path.exists()) else None)
    return {
        "routing": routing,
        "defaults": HARDCODED_ROLE_DEFAULTS,
        "presets": list_available_presets(),
        "builtin_presets": BUILTIN_GEMINI_PRESETS,
        "custom_models": load_custom_models(),
    }


@app.get("/api/skills")
def api_skills(repo: str | None = Query(default=None)) -> dict[str, Any]:
    repo_path = _validate_repo_path(repo) if repo else None
    skills = load_all_skills(repo_path=repo_path)
    items = []
    for s in skills:
        skill_path = Path(getattr(s, "path", getattr(s, "source_path", SKILLS_DIR))).resolve()
        is_override = not skill_path.is_relative_to(SKILLS_DIR.resolve())
        items.append(
            {
                "name": s.name,
                "description": s.description,
                "languages": s.languages,
                "triggers": s.triggers,
                "roles": s.roles,
                "source_path": str(skill_path),
                "is_override": is_override,
            }
        )
    return {"count": len(items), "skills": items}


@app.get("/api/prompts")
def api_prompts(repo: str | None = Query(default=None)) -> dict[str, Any]:
    repo_path = _validate_repo_path(repo) if repo else None
    found = list_prompts(repo_path=repo_path)
    items = []
    for name, path in found.items():
        is_override = not path.resolve().is_relative_to(PROMPTS_DIR.resolve())
        items.append(
            {
                "name": name,
                "path": str(path),
                "size_bytes": path.stat().st_size if path.is_file() else 0,
                "is_override": is_override,
            }
        )
    return {"count": len(items), "prompts": items}


@app.post("/api/setup/preview")
def api_setup_preview(req: SetupPreviewRequest) -> dict[str, Any]:
    root, single_file = _resolve_repo_or_file(req.repo_path)
    snapshot = inspect_repo(root)
    if single_file is not None:
        snapshot = snapshot.model_copy(update={"sample_source_files": [single_file]})
    if req.dry_run:
        plan = deterministic_fallback_setup_plan(snapshot)
        model_used = "deterministic-fallback (dry-run)"
    else:
        overrides = {"setup": req.setup_model} if req.setup_model else {}
        agent = SetupAgent(overrides=overrides, repo_path=root)
        set_llm_credentials(req.api_keys, req.api_base)
        try:
            plan, meta = agent.plan(snapshot)
        finally:
            set_llm_credentials(None, None)
        model_used = meta.model_used
    return {
        "repo_path": str(root),
        "model_used": model_used,
        "snapshot": snapshot.model_dump(mode="json"),
        "plan": plan.model_dump(mode="json"),
    }


@app.post("/api/codebase/index")
def api_codebase_index(req: IndexRequest) -> dict[str, Any]:
    root = _validate_repo_path(req.repo_path)
    reg = default_registry()
    memory = CodebaseMemory(root)
    sync_stats = memory.sync(reg)
    targets = resolve_targets(root, registry=reg, memory=memory)
    return {
        "repo_path": str(root),
        "sync": sync_stats,
        "summary": memory.get_summary(),
        "targets": [t.model_dump(mode="json") for t in targets],
    }


@app.get("/api/codebase/memory")
def api_codebase_memory(repo: str = Query(default="shop_metrics_demo")) -> dict[str, Any]:
    root, single_file = _resolve_repo_or_file(repo)
    memory = CodebaseMemory(root)
    summary = memory.get_summary()
    symbols = summary["symbols"]
    files = summary["files"]
    if single_file is not None:
        if isinstance(symbols, dict):
            symbols = {k: v for k, v in symbols.items() if v.get("file_path") == single_file}
        elif isinstance(symbols, list):
            symbols = [v for v in symbols if isinstance(v, dict) and v.get("file_path") == single_file]
        if isinstance(files, dict):
            files = {k: v for k, v in files.items() if k == single_file}
        elif isinstance(files, list):
            files = [v for v in files if v == single_file or (isinstance(v, dict) and v.get("path") == single_file)]
        summary = {
            **summary,
            "total_files": len(files),
            "total_symbols": len(symbols),
            "files": files,
            "symbols": symbols,
        }
    return {
        "repo_path": str(root / single_file) if single_file else str(root),
        "single_file": single_file,
        "summary": summary,
        "files": files,
        "symbols": symbols,
        "call_graph": summary["call_graph"],
        "edge_cases": summary["edge_cases"],
        "recent_history": summary["recent_history"],
    }


@app.get("/api/hotspots")
def api_hotspots(
    repo: str = Query(default="shop_metrics_demo"),
    lang: str | None = Query(default=None),
) -> dict[str, Any]:
    root, single_file = _resolve_repo_or_file(repo)
    reg = default_registry()
    languages = None
    if lang and lang.lower() not in ("all", "*"):
        languages = [p.strip().lower() for p in lang.split(",") if p.strip()]
    if single_file is not None:
        file_path = root / single_file
        adapter = reg.for_path(file_path)
        specs = []
        if adapter is not None and (not languages or adapter.language in languages):
            from benchgate.models import HotspotSpec

            _, cards = adapter.index_file(file_path, root, "")
            for card in cards:
                if card.kind == "function" and not card.name.startswith("_") and card.name != "main":
                    specs.append(
                        HotspotSpec(
                            name=card.name,
                            file_path=single_file,
                            language=adapter.language,
                            repo_root=str(root),
                            comparison_mode="native_exact" if adapter.language in ("c", "cpp") else "exact",
                        )
                    )
    else:
        specs = resolve_targets(root, languages=languages, registry=reg)
    return {
        "repo_path": str(root / single_file) if single_file else str(root),
        "single_file": single_file,
        "hotspots": [s.model_dump(mode="json") for s in specs],
    }


def _run_harness_thread(session: RunSession) -> None:
    def _on_event(ev: dict[str, Any]) -> None:
        session.publish(ev)

    def _on_user_gate(_result: HotspotResult) -> str | tuple[str, bool]:
        if session.cancelled:
            return "stop"
        session.gate_event.clear()
        signaled = session.gate_event.wait(timeout=1800)
        if not signaled or session.cancelled:
            return "stop"
        if session.gate_apply_patch is not None:
            return (session.gate_decision, session.gate_apply_patch)
        return session.gate_decision

    try:
        harness = BenchGateHarness(
            config=session.config,
            event_callback=_on_event,
            user_gate_callback=None if session.config.auto_approve else _on_user_gate,
            run_id=session.run_id,
            cancel_event=session.cancel_event,
            api_keys=session.api_keys,
            api_base=session.api_base,
        )
        report = harness.run()
        session.report = report
    except Exception as exc:
        session.error = str(exc)
        session.publish(
            {
                "type": "error",
                "run_id": session.run_id,
                "message": str(exc),
            }
        )
    finally:
        session.finish()


@app.get("/api/runs")
def api_list_runs(
    limit: int = Query(default=25, ge=1, le=200),
    scope: str = Query(default="all", pattern="^(session|all)$"),
) -> dict[str, Any]:
    runs_by_id: dict[str, dict[str, Any]] = {}

    if scope == "all" and DEFAULT_RUNS_DIR.is_dir():
        for run_dir in sorted(DEFAULT_RUNS_DIR.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue
            rep = _load_persisted_report(run_dir.name)
            if rep is not None:
                runs_by_id[rep.run_id] = _summarize_report(rep, active=False)

    with _SESSIONS_LOCK:
        active_sessions = list(_SESSIONS.values())

    for s in active_sessions:
        if s.report is not None:
            item = _summarize_report(s.report, active=not s.done)
            if s.cancelled:
                item["status"] = "cancelled"
            runs_by_id[s.run_id] = item
        else:
            status = "cancelled" if s.cancelled else ("error" if s.error else ("completed" if s.done else "running"))
            runs_by_id[s.run_id] = {
                "run_id": s.run_id,
                "repo_path": s.config.repo_path,
                "timestamp": s.created_at,
                "status": status,
                "dry_run": s.config.dry_run,
                "accepted": 0,
                "total": len(s.config.targets),
                "max_speedup_x": 1.0,
                "role_models": s.config.role_models,
            }

    ordered = sorted(
        runs_by_id.values(),
        key=lambda x: str(x.get("timestamp", "")),
        reverse=True,
    )[:limit]
    return {"count": len(ordered), "runs": ordered}


@app.post("/api/runs")
def api_start_run(req: StartRunRequest) -> dict[str, Any]:
    root, single_file = _resolve_repo_or_file(req.repo_path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"run_{stamp}_{uuid.uuid4().hex[:6]}"
    targets = list(req.targets)
    languages = list(req.languages) if req.languages else ["python", "c", "cpp"]
    setup_mode = req.setup_mode
    discover = req.discover
    if single_file is not None:
        reg = default_registry()
        file_path = root / single_file
        adapter = reg.for_path(file_path)
        if adapter is not None:
            languages = [adapter.language]
            if not targets:
                _imports, cards = adapter.index_file(file_path, root, "")
                targets = [
                    f"{single_file}:{c.name}"
                    for c in cards
                    if c.kind == "function" and not c.name.startswith("_") and c.name != "main"
                ]
            else:
                targets = [t if ":" in t else f"{single_file}:{t}" for t in targets]
        if setup_mode == "auto":
            setup_mode = "off"
        discover = False
    config = RunConfig(
        repo_path=str(root),
        targets=targets,
        languages=languages,
        entrypoint=req.entrypoint,
        runs=req.runs,
        warmup=req.warmup,
        max_retries=req.max_retries,
        min_p99_improvement_pct=req.min_p99_improvement_pct,
        dry_run=req.dry_run,
        auto_approve=req.auto_approve,
        apply_patches=req.apply_patches,
        use_pytest=req.use_pytest,
        discover=discover,
        synthesize_tests=req.synthesize_tests,
        concurrency=max(1, req.concurrency),
        setup_mode=setup_mode,
        keep_setup_env=req.keep_setup_env,
        role_models=req.role_models,
    )
    session = RunSession(
        run_id=run_id,
        config=config,
        api_keys=dict(req.api_keys or {}),
        api_base=req.api_base,
    )
    with _SESSIONS_LOCK:
        _SESSIONS[run_id] = session

    thread = threading.Thread(
        target=_run_harness_thread,
        args=(session,),
        name=f"benchgate-{run_id}",
        daemon=True,
    )
    thread.start()
    return {"run_id": run_id, "status": "started"}


@app.post("/api/runs/{run_id}/cancel")
def api_cancel_run(run_id: str) -> dict[str, Any]:
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(run_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    session.cancelled = True
    session.cancel_event.set()
    session.gate_decision = "stop"
    session.gate_event.set()
    session.publish({"type": "run_cancelled", "run_id": run_id, "message": "Cancellation requested — stopping active stage."})
    return {"run_id": run_id, "status": "cancelling"}


@app.get("/api/runs/{run_id}/events")
async def api_run_events(run_id: str) -> StreamingResponse:
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(run_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    replay, q, already_done = session.subscribe()

    async def event_generator():
        try:
            for item in replay:
                yield f"data: {json.dumps(item, default=str)}\n\n"
            if already_done:
                return
            loop = asyncio.get_running_loop()
            while True:
                try:
                    item = await loop.run_in_executor(None, q.get, True, 15.0)
                except queue.Empty:
                    yield f"data: {json.dumps({'type': 'heartbeat', 'run_id': run_id})}\n\n"
                    continue
                if item is None:
                    break
                yield f"data: {json.dumps(item, default=str)}\n\n"
        finally:
            session.unsubscribe(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/runs/{run_id}/decision")
def api_run_decision(run_id: str, req: DecisionRequest) -> dict[str, Any]:
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(run_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    decision = req.decision.strip().lower()
    if decision not in ("approve_continue", "approve_stop", "skip", "stop"):
        raise HTTPException(
            status_code=400,
            detail="Invalid decision. Must be one of: approve_continue, approve_stop, skip, stop.",
        )
    session.gate_decision = decision
    session.gate_apply_patch = req.apply_patch
    session.gate_event.set()
    return {
        "run_id": run_id,
        "decision": decision,
        "apply_patch": req.apply_patch,
        "status": "delivered",
    }


@app.get("/api/runs/{run_id}/report")
def api_run_report(
    run_id: str,
    format: str = Query(default="json", pattern="^(html|md|json)$"),
    download: bool = Query(default=False),
):
    with _SESSIONS_LOCK:
        session = _SESSIONS.get(run_id)
    report: SessionReport | None = session.report if session is not None else None
    if report is None:
        if session is not None and not session.done:
            raise HTTPException(status_code=409, detail="Report is not ready yet; run still in progress.")
        report = _load_persisted_report(run_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    dl_headers = (
        {"Content-Disposition": f'attachment; filename="benchgate_{run_id}.{format}"'}
        if download
        else {}
    )
    if format == "html":
        return HTMLResponse(content=render_html_report(report), headers=dl_headers)
    if format == "md":
        return PlainTextResponse(
            content=render_markdown_report(report),
            media_type="text/markdown",
            headers=dl_headers,
        )
    return JSONResponse(content=report.model_dump(mode="json"), headers=dl_headers)


@app.post("/api/demo/reset")
def api_demo_reset(repo: str = Query(default="shop_metrics_demo")) -> dict[str, Any]:
    root = _validate_repo_path(repo)
    restored = reset_demo_files(root)
    return {"status": "ok", "repo_path": str(root), "restored": restored}
