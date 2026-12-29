# BenchGate

Deterministic, polyglot performance optimizer and tail-latency (`p50`/`p90`/`p95`/`p99`) CI gatekeeper for **Python, C11, and C++17**.

**Live Workbench (Cloud Run):** https://benchgate-36563511479.asia-south1.run.app *(hosted demo active Dec 29, 2026 only; run locally via CLI or Docker anytime)*

Given a repository or standalone source file—configured or unconfigured—BenchGate isolates it in a sandbox, profiles hotspots, slices only the target function AST/brace span, synthesizes patches via multi-agent LLM routing, and rejects any patch that fails static safety, memory/UB sanitizers, differential equivalence, database query limits, scoped tests, or your `p99` drop threshold (default `5.0%`). Source repositories are never mutated until approved at the User Gate or with `--apply`.

---

## Architecture

BenchGate runs **three nested loops**: a self-healing setup loop for unconfigured repositories, an outer hotspot-queue loop driven by `CodebaseMemory`, and an inner optimize-and-verify retry loop.

```mermaid
flowchart TD
    Start["Target repo or single file"] --> Check{"benchgate.toml or --entrypoint?"}

    subgraph L0["Loop 0 — Stage 00: Hermetic Setup & Smoke Loop"]
        S0A["Copy repo to /tmp + provision isolated .venv"]
        S0B["SetupAgent synthesizes workload & scoped pytest targets"]
        S0C{"Smoke check passes?"}
        S0A --> S0B --> S0C
        S0C -- "Failed (repair plan, up to 2 retries)" --> S0B
    end

    Check -- "No" --> S0A
    Check -- "Yes" --> S1

    subgraph L1["Loop 1 — Outer Profiling & Hotspot Queue"]
        S1["01 Profile & AST/Brace Slice (cProfile / perf / gprof / microbench + CodebaseMemory)"]
        Q["Pop next ranked hotspot"]
        S1 --> Q
    end

    S0C -- "Passed" --> S1

    subgraph L2["Loop 2 — Inner Optimize & Deterministic Verify Loop"]
        S2["02 Root-Cause Diagnose (AnalyzerAgent)"]
        S3["03 Patch Synthesis (OptimizerAgent + get_symbol)"]
        S4["04 Deterministic Gate (AST safety, ASan/UBSan, equivalence, edge cases, SQL/DB hook, scoped pytest, p99)"]
        S2 --> S3 --> S4
        S4 -- "Rejected (exact stderr / diff / SQL / p99 feedback, up to max_retries)" --> S3
    end

    Q --> S2

    UG{"Interactive User Gate"}
    S4 -- "Passed" --> UG
    S4 -- "Retries exhausted" --> Next{"More hotspots?"}

    UG -- "Approve & Continue / Skip" --> Next
    Next -- "Yes" --> Q

    S5["05 Executive Report (report.md, report.html, session.json)"]
    UG -- "Approve & Stop / Stop" --> S5
    Next -- "No" --> S5
```

- **Loop 0 — Stage 00 (`setup_env.py`, `setup_agent.py`)**: Activates automatically when a repo has no `benchgate.toml` and no `--entrypoint`. Clones the target into `/tmp/benchgate_setup_<run_id>/repo/`, creates an isolated `.venv` using the active Python interpreter (`PYTHONNOUSERSITE=1`), synthesizes a workload and scoped test list, retries failed smoke checks, and cleans up on exit.
- **Loop 1 — Outer Profiling & Hotspot Queue (`loop_profile.py`, `memory.py`)**: Incrementally indexes imports, call graphs, literal constants, and inferred use cases into `.benchgate/memory/`. Slices only the target function span, captures isolated subprocess baseline `p50`/`p90`/`p95`/`p99` timings and output snapshots, and iterates through ranked hotspots one at a time.
- **Loop 2 — Inner Optimize & Verify Loop (`loop_optimize.py`)**: Diagnoses root causes, applies candidate patches in a sandbox copy, and enforces six deterministic checks before a patch can reach the User Gate:
  1. **AST Safety (Python)**: Blocks `eval`, `exec`, `compile`, `__import__`, `subprocess`, `os.system`, and `os.popen`.
  2. **Memory & UB Sanitizers (C11/C++17)**: Probes `-fsanitize=address,undefined` and falls back to `-fsanitize=address`, `-fsanitize=undefined`, or `-fstack-protector-strong` if sanitizer runtimes are absent.
  3. **Differential Equivalence**: Compares outputs against baseline snapshots (`exact`, `exact_records`, `allclose`, `json_equal`, `native_exact`).
  4. **Edge Cases**: Runs manifest-defined and `VerifierAgent`-synthesized boundary inputs.
  5. **Universal SQL / Cloud DB Hook**: Counts queries (`max_sql_queries`) across **SQLite**, PEP 249 DB-API (`psycopg`/`PyMySQL`/`pg8000`/`spanner_dbapi`), **SQLAlchemy**, and **BigQuery**. Wraps iterations in savepoints/rollbacks (suppressing `.commit()` unless `BENCHGATE_ALLOW_DB_COMMIT=1`), blocks mutating BigQuery DML by default (`BENCHGATE_ALLOW_DB_WRITES=1` to override), and supports `BENCHGATE_DB_READONLY=1`.
  6. **Scoped `pytest` & `p99` Gate**: Runs targeted tests with `--disable-plugin-autoload -p anyio` (immune to host ROS 2 / Conda `PYTHONPATH` pollution) and verifies `p99` improvement in isolated subprocesses.

---

## Multi-Model Routing & API Keys

Role defaults live in [benchgate/agents/agents.toml](benchgate/agents/agents.toml): reasoning/reporting roles default to **`gemini-4-neon`**, and code-synthesis/verification roles default to **`gemini-helium`**.

| Role | Stage | Default Model | Tools | Env Override | CLI Flag |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `setup` | 00 Setup | `gemini-4-neon` | — | `BENCHGATE_SETUP_MODEL` | `--setup-model` |
| `profiler` | 01 Profile | `gemini-4-neon` | — | `BENCHGATE_PROFILER_MODEL` | `--profiler-model` |
| `analyzer` | 02 Diagnose | `gemini-4-neon` | — | `BENCHGATE_ANALYZER_MODEL` | `--analyzer-model` |
| `optimizer` | 03 Patch | `gemini-helium` | `get_symbol` | `BENCHGATE_OPTIMIZER_MODEL` | `--optimizer-model` |
| `verifier` | 04 Verify | `gemini-helium` | `get_symbol` | `BENCHGATE_VERIFIER_MODEL` | `--verifier-model` |
| `reporter` | 05 Report | `gemini-4-neon` | — | `BENCHGATE_REPORTER_MODEL` | `--reporter-model` |

- **Built-in Gemini 4 presets**: `gemini-4-neon`, `gemini-helium`, `gemini-4-carbon`, `gemini-3.5-flash-lite` (via `google-adk` / `google-genai`).
- **Vendor-agnostic custom models (`vendor/model-id`)**: Supports OpenAI, Anthropic, OpenRouter, Groq, Mistral, DeepSeek, xAI, Together AI, Fireworks AI, Cohere, Ollama (`http://localhost:11434/v1`), or any OpenAI-compatible endpoint via `LiteLlm` or the built-in `VendorAgnosticHttpLlm` (`httpx`) fallback.
- **Model precedence (highest to lowest)**: CLI/Web override → `BENCHGATE_<ROLE>_MODEL` → `<repo>/benchgate.toml` `[models]` → `benchgate/agents/agents.toml` → `BENCHGATE_MODEL` → hardcoded fallback. Run `benchgate models --repo <path>` to inspect active resolution.
- **API key sources (never written to reports)**:
  1. `.env` loaded in order: `./.env` → `~/.config/benchgate/.env` → `<benchgate_source>/.env` (exported shell env always wins).
  2. Global CLI: `benchgate config --set-key <KEY>` (or `--provider <vendor> --set-key <KEY> --add-model <vendor/model>`), or per-run `--api-key`, `--provider-key VENDOR=KEY`, `--api-base`.
  3. Web Workbench: **`Keys & Models`** modal (stored in browser `sessionStorage` by default; server persistence disabled when `BENCHGATE_DISABLE_KEY_PERSIST=1`).

---

## Supported Platforms

| Platform | Python (3.11–3.13) | C11 / C++17 | Notes |
| :--- | :---: | :---: | :--- |
| **Linux (`x86_64`, `ARM64`)** | Full | Full (`gcc`/`clang`, ASan/UBSan, `perf`/`gprof`, CMake/Make) | Reference platform. |
| **Windows 10/11 via WSL2** | Full | Full (`gcc`/`clang`, ASan/UBSan, `perf`/`gprof`, CMake/Make) | Recommended for C/C++ on Windows. |
| **macOS 13+ (Apple Silicon & Intel)** | Full | Full (Xcode CLT `clang`/`clang++`, Apple ASan/UBSan) | Linux `perf`/`gprof` skipped automatically; uses static + microbench discovery. |
| **Docker / Google Cloud Run** | Full (3.12) | Full (`build-essential` + `cmake`) | Reproducible single-container image via [Dockerfile](Dockerfile). |
| **Native Windows (PowerShell/CMD)** | Full | Use WSL2 or Docker | Python optimization and Web Workbench work natively. |

**Prerequisites**: Python 3.11–3.13, `git`, and a C/C++ toolchain (`build-essential cmake` on Debian/Ubuntu, `gcc gcc-c++ make cmake` on Fedora/RHEL, or `xcode-select --install && brew install cmake` on macOS).

---


## Quickstart (Local or Global)

### Option A — Local Only (`.venv`, nothing added to `PATH`)

```bash
git clone https://github.com/ThoughtStorm06/Benchgate.git
cd Benchgate

# With uv (fastest):
uv venv && uv pip install -e .
# Or standard Python venv:
# python3 -m venv .venv && .venv/bin/pip install -e .
```

Run directly via `.venv/bin/benchgate` (or `source .venv/bin/activate` first):

```bash
.venv/bin/benchgate doctor
.venv/bin/benchgate run --dry-run --auto --lang all --runs 20 --concurrency 2
.venv/bin/benchgate run /path/to/any/repo-or-file.py
.venv/bin/benchgate serve --port 8080
```

### Option B — Global CLI (call `benchgate` from any directory)

```bash
git clone https://github.com/ThoughtStorm06/Benchgate.git
cd Benchgate
./scripts/install-global.sh
```

`install-global.sh` creates `.venv`, installs BenchGate in editable mode, writes a thin wrapper at `~/.local/bin/benchgate` pointing to `.venv/bin/python` (nothing is installed into system Python), updates your shell `PATH` if needed, and runs `benchgate doctor`.

*(Already have `.venv`? Run `.venv/bin/benchgate install-global`. Remove anytime with `benchgate uninstall-global`.)*

### Configure Key & Run

```bash
benchgate config --set-key YOUR_GEMINI_API_KEY

# Offline deterministic demo (no API key required)
benchgate run --dry-run --auto --lang all --runs 20 --concurrency 2

# Optimize any local repo or standalone file from anywhere
benchgate run /path/to/repo
benchgate run path/to/file.py

# Launch the Web Workbench (http://localhost:8080)
benchgate serve --port 8080
```

Built-in demos (`shop_metrics_demo` and `cpp_orderbook_demo`) resolve by name from any working directory.

###  Run From Any Directory

```bash
# Offline deterministic demo (no API key required)
benchgate run --dry-run --auto --lang all --runs 20 --concurrency 2

# Optimize any local repo or standalone file from anywhere
benchgate run /path/to/repo
benchgate run path/to/file.py

# Launch the Web Workbench (http://localhost:8080)
benchgate serve --port 8080
```

Built-in demos (`shop_metrics_demo` and `cpp_orderbook_demo`) resolve by name from any working directory.

---

## CLI & Web Workbench

### CLI Commands

| Command | Purpose | Key Flags |
| :--- | :--- | :--- |
| `benchgate run [path]` | Run full dual-loop optimization & verification | `--repo`, `--lang all\|python\|c\|cpp`, `--target`, `--entrypoint mod.py:fn`, `--dry-run`, `--runs` (`50`), `--warmup` (`5`), `--max-retries` (`3`), `--min-p99-drop` (`5.0`), `--auto`, `--apply`, `--no-pytest`, `--no-discover`, `--synthesize-tests auto\|always\|off`, `--concurrency` (`1`), `--setup auto\|always\|off`, `--keep-setup-env`, `--model`, `--<role>-model`, `--api-key`, `--provider-key`, `--api-base` |
| `benchgate profile [path]` | Run Stage 01 hotspot discovery and print ranked table | `--repo`, `--entrypoint`, `--lang` |
| `benchgate index [path]` | Build or refresh incremental `.benchgate/memory/` | `--repo` |
| `benchgate setup [path]` | Preview Stage 00 `SetupPlan` without mutating files | `--repo`, `--dry-run`, `--setup-model` |
| `benchgate models` | Print resolved 6-role model routing and winning source | `--repo` |
| `benchgate config` | View or update `~/.config/benchgate/.env` and custom models | `--show`, `--provider`, `--set-key`, `--set KEY=VAL`, `--add-model`, `--remove-model` |
| `benchgate doctor` | Check OS, Python `.venv`, `PATH`, API keys, compilers, sanitizers | — |
| `benchgate install-global` / `uninstall-global` | Register or remove `~/.local/bin/benchgate` launcher | `--bin-dir`, `--no-shell-rc` |
| `benchgate reset-demo` | Restore `shop_metrics_demo` hotspots from `_baseline/` | `--repo` |
| `benchgate serve` | Start the FastAPI + SSE Web Workbench | `--host` (`0.0.0.0`), `--port` (`8080`), `--reload` |

### Web Workbench Views (`benchgate serve`)

1. **Run Studio**: Pick any local repository or single file (`.py`, `.c`, `.cpp`) via the directory browser or `.zip`/file upload, configure languages, concurrency, dry-run/auto/apply, and per-role models.
2. **Live Pipeline & User Gate**: Streams SSE events across Stages 00–05 with activity heartbeats, retry diagnostics, `p50`/`p90`/`p95`/`p99` deltas, multi-file Git Diff cards, and approval controls.
3. **Codebase Memory**: Inspects sliced symbol cards, call graphs, constants, and inferred use cases for the active repo or file.
4. **Run History**: Inspects session and archived `.benchgate_runs/` reports and diffs inline, with report downloads.

---

## Optional `benchgate.toml` Manifest

Repositories work zero-config via Stage 00. Add `benchgate.toml` only when you want pinned targets, custom input factories, SQL ceilings, or curated edge cases (full example: [shop_metrics_demo/benchgate.toml](shop_metrics_demo/benchgate.toml)):

```toml
[project]
name = "my-service"
root = "."
pythonpath = ["src"]
workload = "bench/workload.py:run_workload"
pytest_targets = ["tests/test_hotpath.py"]

[models]
optimizer = "gemini-helium"
analyzer = "gemini-4-neon"

[gate]
min_p99_improvement_pct = 5.0
warmup_runs = 5
timed_runs = 50
max_retries = 3

[[targets]]
name = "compute_scores"
language = "python"                          # python | c | cpp
file = "src/my_service/scoring.py"
symbol = "compute_scores"
input_factory = "bench/workload.py:make_scoring_inputs"
comparison_mode = "allclose"                 # exact | exact_records | allclose | json_equal | native_exact
max_sql_queries = 5
pytest_targets = ["tests/test_scoring.py"]
```

---

## Docker & Cloud Run

[Dockerfile](Dockerfile) builds a single `python:3.12-slim` container with `build-essential`, `cmake`, `uv`, and both bundled demos, listening on `0.0.0.0:${PORT:-8080}`.

```bash
# Local container
docker build -t benchgate:latest .
docker run --rm -p 8080:8080 -e GEMINI_API_KEY="$GEMINI_API_KEY" benchgate:latest

# Scale-to-zero Google Cloud Run deployment (BYOK + Dry-Run mode)
gcloud run deploy benchgate \
  --region=asia-south1 \
  --source . \
  --min-instances=0 \
  --max-instances=2 \
  --cpu=1 \
  --memory=1Gi \
  --concurrency=20 \
  --cpu-throttling \
  --no-invoker-iam-check \
  --set-env-vars="BENCHGATE_DISABLE_KEY_PERSIST=1,BENCHGATE_ALLOWED_REPO_ROOTS=/app/shop_metrics_demo:/app/cpp_orderbook_demo:/app/.benchgate_uploads,BENCHGATE_MODEL=gemini-3.5-flash-lite"
```

---

## Bundled Demos, Extending & Tests

- **[shop_metrics_demo/](shop_metrics_demo)**: 6 polyglot hotspots (SQLite N+1 `LEFT JOIN`, NumPy vectorization, Pandas vectorization, single-pass JSON, C11 `O(N*W)` → `O(N)` rolling sum with ASan/UBSan, C++17 `O(N*M)` → `O(N+M)` hash SKU matcher with ASan/UBSan). Reset anytime with `benchgate reset-demo`.
- **[cpp_orderbook_demo/](cpp_orderbook_demo)**: Multi-file C++17 orderbook (`CMakeLists.txt` + `Makefile`) with no `benchgate.toml` to test zero-config Stage 00 onboarding.
- **Extending**: Add language adapters (`benchgate/languages/`), Markdown skills (`benchgate/skills/`), or prompts (`benchgate/prompts/`) without modifying the core harness — see [docs/EXTENDING.md](docs/EXTENDING.md).

```bash
# Run full automated test suite
.venv/bin/pytest tests/test_benchgate.py -v
PYTHONPATH=shop_metrics_demo .venv/bin/pytest shop_metrics_demo/tests/test_equivalence.py -v
```
