# Extending & Customizing BenchGate

BenchGate is designed from the ground up to be **modular, polyglot, and fine-tunable without rewriting the core harness**. Prompts, domain performance skills, agent roles, LLM routing, language backends, and repository manifests are all cleanly decoupled.

---

## 1. Architecture Map: 6 Extensible Surfaces

```text
                       ┌───────────────────────────────────────────┐
                       │       <repo>/benchgate.toml  (or Stage 00)│
                       │    Targets, edge cases, scoped pytest     │
                       └─────────────────────┬─────────────────────┘
                                             ▼
┌─────────────────────┐  ┌───────────────────────────┐  ┌──────────────────────────┐
│ benchgate/languages/│  │  benchgate/agents/        │  │ benchgate/prompts/       │
│  LanguageAdapter    │◄─┤   agents.toml + routing.py├─►│  *.md + repo overrides   │
│  Python / C / C++   │  │   6 roles, ADK + LiteLLM  │  ├──────────────────────────┤
│  + your custom lang │  │   + custom agent wrappers │  │ benchgate/skills/        │
└─────────────────────┘  └───────────────────────────┘  │  YAML-frontmatter *.md   │
                                                        └──────────────────────────┘
```

| Surface | Location | Repo-Local Override | Purpose |
| :--- | :--- | :--- | :--- |
| **Language Adapters** | `benchgate/languages/` | N/A (register in Python) | Add new languages (Rust, Go, Java, TypeScript, Zig, …) |
| **Performance Skills** | `benchgate/skills/*.md` | `<repo>/.benchgate/skills/*.md` | Domain optimization playbooks auto-matched by language, role & code triggers |
| **Prompt Templates** | `benchgate/prompts/*.md` | `<repo>/.benchgate/prompts/*.md` | Role instructions & per-language optimizer templates (`optimizer_<lang>.md`) |
| **Agent & Role Config** | `benchgate/agents/agents.toml` | `<repo>/benchgate.toml` `[models]` | Default models, prompts, skill tags, temperatures, tool bindings |
| **Repository Manifest** | `<repo>/benchgate.toml` | Auto-generated ephemerally by Stage 00 | Declares targets, workloads, scoped `pytest_targets`, `bench_command`, edge cases |
| **Agent Wrappers** | `benchgate/agents/*_agent.py` | N/A | Custom ADK agent orchestration, structured output parsing, or extra tools |

---

## 2. Adding a New Language Adapter (`benchgate/languages/`)

Every language backend implements `LanguageAdapter` in `benchgate/languages/base.py` and registers with `LanguageRegistry`.

### `LanguageAdapter` Contract

| Method / Attribute | Signature & Responsibility |
| :--- | :--- |
| `language` | `str` — canonical lowercase name (e.g. `"rust"`, `"go"`). |
| `extensions` | `tuple[str, ...]` — file extensions handled (e.g. `(".rs",)`). |
| `index_file` | `(file_path: Path, repo_root: Path, file_hash: str) -> tuple[list[str], list[SymbolCard]]` — parse imports and AST/brace-sliced `SymbolCard`s for incremental `CodebaseMemory`. |
| `discover` | `(repo_root: Path, entrypoint: str \| None = None) -> list[ProfiledHotspot]` — runtime or static hotspot discovery for Stage 01. |
| `slice_function` | `(spec: HotspotSpec) -> SliceResult` — extract only the target function span + imports header and compute `token_savings_pct`. |
| `patch_sandbox` | `(spec: HotspotSpec, proposed_code: str, sandbox_root: Path) -> SandboxPatchResult` — copy repo/required files into `sandbox_root`, swap **only** the target function (preserving any new file-local helper functions/structs placed above it), generate `unified_diff`, and syntax/compile-check. |
| `sanitize` | `(spec: HotspotSpec, sandbox_root: Path, edge_cases: list[EdgeCase] \| None = None) -> SanitizerResult` — run static safety checks and/or runtime memory/UB sanitizers. |
| `benchmark_baseline` | `(spec: HotspotSpec, runs: int = 50, warmup: int = 5, snapshot_path: Path \| None = None) -> BenchmarkMetrics` — measure baseline `p50`/`p90`/`p95`/`p99` in an isolated subprocess and capture differential baseline snapshot. |
| `benchmark_and_verify` | `(spec, sandbox_root, baseline, runs=50, warmup=5, min_p99_improvement_pct=5.0, edge_cases=None, use_pytest=True, snapshot_path=None) -> tuple[BenchmarkMetrics \| None, GateResult]` — run sanitizer, differential output equivalence, edge-case battery, optional test suite, and `p99` latency gate. |
| `commit_patch` | `(spec: HotspotSpec, sandbox_root: Path) -> Path` — copy the verified patched file from `sandbox_root` back to the target repo (only when `--apply` is approved). |
| `reset_baseline` | `(repo_root: Path) -> list[str]` — optional helper to restore `_baseline/` backups. |

### Minimal Copy-Paste Skeleton (`RustAdapter`)

Create `benchgate/languages/rust_adapter.py`:

```python
"""Rust LanguageAdapter skeleton for BenchGate."""

from __future__ import annotations

import difflib
import shutil
import subprocess
from pathlib import Path

from benchgate.languages.base import LanguageAdapter, SandboxPatchResult
from benchgate.models import (
    BenchmarkMetrics,
    EdgeCase,
    GateResult,
    HotspotSpec,
    ProfiledHotspot,
    SanitizerResult,
    SliceResult,
    SymbolCard,
)


class RustAdapter(LanguageAdapter):
    language = "rust"
    extensions = (".rs",)

    def index_file(
        self, file_path: Path, repo_root: Path, file_hash: str
    ) -> tuple[list[str], list[SymbolCard]]:
        rel_path = file_path.relative_to(repo_root).as_posix()
        text = file_path.read_text(encoding="utf-8", errors="replace")
        imports = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("use ")]
        # Parse `fn <name>(...)` spans with a brace-balanced scanner or tree-sitter-rust
        cards: list[SymbolCard] = []
        return imports, cards

    def discover(
        self, repo_root: Path, entrypoint: str | None = None
    ) -> list[ProfiledHotspot]:
        # Run `cargo bench` / `perf record` or scan `src/**/*.rs` for candidate `pub fn` symbols
        return []

    def slice_function(self, spec: HotspotSpec) -> SliceResult:
        src_path = Path(spec.repo_root) / spec.file_path
        full_text = src_path.read_text(encoding="utf-8")
        func_source = full_text  # Replace with exact `fn` span extractor
        savings = max(0.0, (1.0 - len(func_source) / max(1, len(full_text))) * 100.0)
        return SliceResult(
            func_name=spec.name,
            file_path=spec.file_path,
            language=self.language,
            source=func_source,
            full_file_chars=len(full_text),
            slice_chars=len(func_source),
            token_savings_pct=round(savings, 2),
        )

    def patch_sandbox(
        self, spec: HotspotSpec, proposed_code: str, sandbox_root: Path
    ) -> SandboxPatchResult:
        repo_root = Path(spec.repo_root)
        shutil.copytree(
            repo_root,
            sandbox_root,
            ignore=shutil.ignore_patterns(".git", "target", ".benchgate", ".benchgate_runs"),
            dirs_exist_ok=True,
        )
        patched_file = sandbox_root / spec.file_path
        original = patched_file.read_text(encoding="utf-8")
        updated = original  # Replace target `fn` span (+ preserve helper fns/structs above it)
        patched_file.write_text(updated, encoding="utf-8")

        check = subprocess.run(
            ["cargo", "check", "--quiet"], cwd=sandbox_root, capture_output=True, text=True
        )
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=f"a/{spec.file_path}",
                tofile=f"b/{spec.file_path}",
            )
        )
        return SandboxPatchResult(
            sandbox_root=sandbox_root,
            patched_file=patched_file,
            unified_diff=diff,
            syntax_ok=(check.returncode == 0),
            error=check.stderr if check.returncode != 0 else "",
        )

    def sanitize(
        self,
        spec: HotspotSpec,
        sandbox_root: Path,
        edge_cases: list[EdgeCase] | None = None,
    ) -> SanitizerResult:
        # Run `cargo clippy -- -D warnings`, block new `unsafe { ... }`, or run Miri/ASan
        return SanitizerResult(passed=True, tool="cargo-clippy", findings=[])

    def benchmark_baseline(
        self,
        spec: HotspotSpec,
        runs: int = 50,
        warmup: int = 5,
        snapshot_path: Path | None = None,
    ) -> BenchmarkMetrics:
        raise NotImplementedError("Run isolated release-mode timing harness and save snapshot")

    def benchmark_and_verify(
        self,
        spec: HotspotSpec,
        sandbox_root: Path,
        baseline: BenchmarkMetrics,
        runs: int = 50,
        warmup: int = 5,
        min_p99_improvement_pct: float = 5.0,
        edge_cases: list[EdgeCase] | None = None,
        use_pytest: bool = True,
        snapshot_path: Path | None = None,
    ) -> tuple[BenchmarkMetrics | None, GateResult]:
        raise NotImplementedError("Run sanitize(), differential check, cargo test, and timing")

    def commit_patch(self, spec: HotspotSpec, sandbox_root: Path) -> Path:
        dst = Path(spec.repo_root) / spec.file_path
        shutil.copy2(sandbox_root / spec.file_path, dst)
        return dst
```

### Registering Your Adapter

1. **Built-in registration**: Add `reg.register(RustAdapter())` inside `default_registry()` in `benchgate/languages/base.py`.
2. **Programmatic / plugin registration**: Pass a custom registry directly to `BenchGateHarness`:

```python
from benchgate.harness.orchestrator import BenchGateHarness
from benchgate.languages.base import default_registry
from benchgate.languages.rust_adapter import RustAdapter

registry = default_registry()
registry.register(RustAdapter())
harness = BenchGateHarness(config, registry=registry)
```

3. **Add language prompt & routing**: Create `benchgate/prompts/optimizer_rust.md` and add `rust = "optimizer_rust.md"` under `[roles.optimizer.prompt_files_by_language]` in `benchgate/agents/agents.toml`.

### Adapter Checklist
- **Sandbox Isolation**: Never mutate `spec.repo_root` inside `patch_sandbox`, `sanitize`, or `benchmark_and_verify`. Only `commit_patch` writes back.
- **Ignore Heavy Directories**: Exclude `.git`, build outputs (`target/`, `build/`, `dist/`, `node_modules/`), `.venv`, and `.benchgate*` when copying to `sandbox_root`.
- **Sanitizer Safety**: Reject dangerous constructs statically (e.g., shell execution, unguarded `unsafe`) and run runtime memory/UB checks (ASan/UBSan/Miri/race detector) where supported.
- **CodebaseMemory Integration**: Populate `SymbolCard.calls`, `constants`, and `use_cases` in `index_file()` so 1-hop callee pre-bundling and `get_symbol()` work automatically with zero extra harness code.

---

## 3. Adding or Fine-Tuning Performance Skills (`benchgate/skills/`)

Skills are standalone Markdown playbooks loaded dynamically at runtime by `benchgate/skills/loader.py`. They are matched to each hotspot by **language**, **agent role**, and **code-context triggers** (substring matches against the sliced source & imports).

### YAML Frontmatter Schema

| Field | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `name` | `string` | Yes | Unique skill ID (repo override with same `name` replaces built-in skill). |
| `languages` | `list[str]` | Yes | Matching languages (e.g. `[python]`, `[c, cpp]`, or `[all]`). |
| `triggers` | `list[str]` | No | Keywords/APIs in source code that activate this skill (empty = always eligible for matching language/role). |
| `roles` | `list[str]` | Yes | Roles that receive this skill (`setup`, `profiler`, `analyzer`, `optimizer`, `verifier`, `reporter`, or `[all]`). |
| `description` | `string` | No | One-line summary of the optimization pattern. |

### Per-Repository Overrides & Custom Skills

Place any `.md` skill file in `<repo>/.benchgate/skills/` to add domain-specific playbooks or override a built-in skill with the same `name` — no changes to BenchGate's source tree required.

### Copy-Paste Example (`rust_zero_copy.md`)

```markdown
---
name: rust_zero_copy
languages: [rust]
triggers: [.clone(), String::from, .to_string(), Vec::new(), HashMap]
roles: [analyzer, optimizer]
description: Eliminate redundant heap allocations and string clones on hot paths.
---

## Pattern: Borrow Slices & Pre-Allocate Buffers
1. Replace `String` / `Vec<T>` clones inside inner loops with `&str` / `&[T]` borrows.
2. When building output collections of known upper bound, replace `Vec::new()` with `Vec::with_capacity(n)`.
3. For repeated membership checks over `Vec<String>`, build a `HashSet<&str>` borrowing directly from the input slice rather than cloning keys.
4. Preserve exact output ordering, empty-slice handling, and UTF-8 boundary behavior.
```

---

## 4. Customizing or Overriding Prompts (`benchgate/prompts/`)

Every agent prompt lives in a standalone `.md` file loaded via `benchgate/prompts/loader.py:load_prompt()`.

### Resolution Precedence
1. `<repo_path>/.benchgate/prompts/<name>.md` (per-repository fine-tuning override)
2. `benchgate/prompts/<name>.md` (built-in default)

### Built-In Prompt Files
- `setup.md` — Stage 00 repository onboarding (`SetupAgent`)
- `profiler.md` — Stage 01 discovery summary (`ProfilerAgent`)
- `analyzer.md` — Stage 02 root-cause bottleneck diagnosis (`AnalyzerAgent`)
- `optimizer_python.md`, `optimizer_c.md`, `optimizer_cpp.md` — Stage 03 per-language code synthesis (`OptimizerAgent`)
- `verifier_test_synth.md` — Stage 04 adversarial edge-case synthesis (`VerifierAgent`)
- `verifier_microbench.md` — Stage 04 C/C++ custom-struct micro-bench driver synthesis (`VerifierAgent`)
- `reporter.md` — Stage 05 executive summary (`ReporterAgent`)

### Available Template Placeholders

`render_prompt_template()` replaces only known `{identifier}` keys, so literal braces in Python/C/C++/JSON code blocks (like `{"a": 1}` or `int main() { ... }`) are safely preserved.

| Placeholder | Available In | Meaning |
| :--- | :--- | :--- |
| `{func_name}`, `{file_path}`, `{language}` | `analyzer`, `optimizer_*`, `verifier_*` | Target hotspot identity |
| `{source_code}` | `analyzer`, `optimizer_*`, `verifier_*` | AST/brace-sliced target function |
| `{imports_header}` | `optimizer_*` | File imports / `#include` directives |
| `{called_symbols}`, `{extracted_constants}` | `analyzer`, `optimizer_*`, `verifier_*` | Call graph & literal constants from `CodebaseMemory` |
| `{direct_callees_context}` | `optimizer_*` | Pre-bundled 1-hop callee definitions (capped at 2,500 chars) |
| `{p50_ms}`, `{p90_ms}`, `{p99_ms}`, `{sql_query_count}` | `analyzer`, `optimizer_*` | Baseline isolated subprocess metrics |
| `{diagnosis}` | `optimizer_*` | Cached Stage 02 `AnalyzerAgent` root-cause diagnosis |
| `{skills_context}` | `setup`, `analyzer`, `optimizer_*`, `verifier_*` | Matched Markdown performance skill playbooks |
| `{previous_failure}` | `analyzer`, `optimizer_*` | Exact Stage 04 rejection diagnostics (equivalence diff, ASan trace, SQL count, p99 delta) |
| `{previous_error}` | `setup` | Exact stderr/traceback from a failed Stage 00 smoke check |

### Adding `optimizer_<lang>.md`
1. Create `benchgate/prompts/optimizer_<lang>.md` (or `<repo>/.benchgate/prompts/optimizer_<lang>.md`).
2. Map `<lang> = "optimizer_<lang>.md"` under `[roles.optimizer.prompt_files_by_language]` in `benchgate/agents/agents.toml`.

---

## 5. Delegating Custom LLMs & Multi-Provider Routing

BenchGate splits work across **6 specialized roles** so fast reasoning models handle planning/diagnosis while high-precision code models handle patching/verification:

| Role | Stage | Default Model | Env Var Override | CLI Flag |
| :--- | :--- | :--- | :--- | :--- |
| `setup` | 00 Setup | `gemini-4-neon` | `BENCHGATE_SETUP_MODEL` | `--setup-model` |
| `profiler` | 01 Profile | `gemini-4-neon` | `BENCHGATE_PROFILER_MODEL` | `--profiler-model` |
| `analyzer` | 02 Diagnose | `gemini-4-neon` | `BENCHGATE_ANALYZER_MODEL` | `--analyzer-model` |
| `optimizer` | 03 Patch | `gemini-helium` | `BENCHGATE_OPTIMIZER_MODEL` | `--optimizer-model` |
| `verifier` | 04 Verify | `gemini-helium` | `BENCHGATE_VERIFIER_MODEL` | `--verifier-model` |
| `reporter` | 05 Report | `gemini-4-neon` | `BENCHGATE_REPORTER_MODEL` | `--reporter-model` |

### Exact 6-Level Precedence Order (`benchgate/agents/routing.py`)
For each role, BenchGate resolves the active model in strict top-down order:
1. **Explicit CLI / Web UI override**: `--<role>-model` (then global `--model`) or `role_models` in `POST /api/runs`.
2. **Per-role environment variable**: `BENCHGATE_<ROLE>_MODEL` (e.g. `BENCHGATE_OPTIMIZER_MODEL`).
3. **Repository manifest**: `<repo>/benchgate.toml` `[models]` section (`<role> = "..."` or `default = "..."`).
4. **Agent registry**: `benchgate/agents/agents.toml` `[roles.<role>].default_model`.
5. **Global environment variable**: `BENCHGATE_MODEL`.
6. **Hardcoded role fallback**: `HARDCODED_ROLE_DEFAULTS` in `benchgate/agents/routing.py`.

Inspect active routing and sources at any time:
```bash
benchgate models --repo /path/to/repo
```

### Multi-Provider Support (Native Google ADK + LiteLLM)
- **Native Gemini models** (no `/` prefix, or `google/` / `gemini/` / `vertex_ai/` prefix) route natively through `google-adk` + `google-genai` using `GEMINI_API_KEY`.
- **External providers** (`provider/model` format) route through ADK's `LiteLlm` adapter (`uv pip install litellm` + provider API key):

```bash
# OpenAI for optimizer, Anthropic for analyzer, local Ollama for setup
benchgate run --repo shop_metrics_demo \
  --setup-model ollama/qwen2.5-coder:14b \
  --analyzer-model anthropic/claude-sonnet-4-20250514 \
  --optimizer-model openai/gpt-4.1
```

---

## 6. Onboarding Any Target Repository

You have two ways to onboard a repository: **zero-config via Stage 00 Setup Agent** or **declarative via `<repo>/benchgate.toml`**.

### Option A: Zero-Config Stage 00 Setup Agent (`--setup auto`)
When a repository has **no `benchgate.toml`** and no explicit `--entrypoint`, Stage 00 activates automatically:
1. `inspect_repo()` scans top-level structure, `src/` layouts, packaging (`pyproject.toml`/`setup.py`), build files (`CMakeLists.txt`/`Makefile`), and test files (read-only).
2. `SetupAgent` (`gemini-4-neon`) synthesizes a `SetupPlan` with `pythonpath`, a deterministic `_benchgate_workload.py`, and scoped `pytest_targets`.
3. `EphemeralSetupManager` copies the repo to `/tmp/benchgate_setup_<run_id>/repo/`, provisions the runtime, runs a self-healing smoke check (up to 2 retries), executes Loop 1 & Loop 2 inside the ephemeral copy, and deletes `/tmp/benchgate_setup_<run_id>/` automatically on exit (leaving the original repo untouched unless `--apply` is approved).

Preview a `SetupPlan` without mutating anything:
```bash
benchgate setup --repo /path/to/any-repo [--dry-run]
```

### Option B: Declarative `<repo>/benchgate.toml`
Use a manifest when you want pinned targets, custom input factories, SQL query limits, custom native `bench_command` benchmarks, or curated edge cases:

```toml
[project]
name = "my-service"
root = "."
pythonpath = ["src"]                         # Added to PYTHONPATH (supports src/ layouts)
workload = "bench/workload.py:run_workload"  # Stage 01 cProfile entrypoint
pytest_targets = ["tests/test_hotpath.py"]   # Scoped tests (avoids running huge test suites)

[models]
# Optional per-repo model overrides (precedence level 3)
optimizer = "gemini-helium"
analyzer = "gemini-4-neon"

[gate]
min_p99_improvement_pct = 5.0
warmup_runs = 5
timed_runs = 50
max_retries = 3

[[targets]]
name = "compute_scores"
language = "python"
file = "src/my_service/scoring.py"
symbol = "compute_scores"
input_factory = "bench/workload.py:make_scoring_inputs"
comparison_mode = "allclose"                 # exact | exact_records | allclose | json_equal | native_exact
max_sql_queries = 5                          # Optional SQLite N+1 query ceiling
pytest_targets = ["tests/test_scoring.py"]   # Per-target pytest override
description = "Vectorize per-row scoring loop."

[[targets.edge_cases]]
name = "empty_and_boundary"
rationale = "Verifies empty input and exact threshold boundaries."
source = "manifest"
inputs = { numpy_array = [0.0, 80.0, 120.0] }

[[targets]]
name = "match_orders_cpp"
language = "cpp"
file = "native/matcher.cpp"
symbol = "match_orders_cpp"
comparison_mode = "native_exact"
# Optional custom native benchmark command (for repos with custom build/bench binaries)
# bench_command = "./build/bench_matcher --runs {runs} --warmup {warmup}"
```

---

## 7. Contributor Verification Checklist

Before opening a PR, run the full regression and CLI smoke suite from the repository root:

```bash
# 1. Core + integration + Stage 00 + FastAPI test suite
.venv/bin/pytest tests/test_benchgate.py -v

# 2. Polyglot demo equivalence suite
PYTHONPATH=shop_metrics_demo .venv/bin/pytest shop_metrics_demo/tests/test_equivalence.py -v

# 3. CLI smoke checks
.venv/bin/benchgate models
.venv/bin/benchgate index --repo shop_metrics_demo
.venv/bin/benchgate setup --repo shop_metrics_demo --dry-run
.venv/bin/benchgate run --dry-run --auto --lang all --runs 20 --concurrency 2
.venv/bin/benchgate reset-demo
```

Ensure all tests pass with zero warnings/regressions, no temporary files are left inside target repositories, and any new prompts/skills/configs remain external `.md`/`.toml` files rather than hardcoded Python strings.
