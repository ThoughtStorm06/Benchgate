---
name: repo_onboarding
languages: [all]
triggers: [pyproject.toml, setup.py, src/, Makefile, CMakeLists.txt, pytest, tests/, workload]
roles: [setup]
description: Onboarding arbitrary unconfigured Python, C, and C++ repositories into isolated ephemeral BenchGate workspaces.
---

## Playbook: Zero-Config Repository Onboarding

1. **Mandatory Environment Isolation (NEVER reuse BenchGate's `.venv`)**:
   - For ANY packaged Python repository containing `pyproject.toml`, `setup.py`, or `setup.cfg`, **ALWAYS set `install_strategy = "editable"`** so Stage 00 provisions a clean, isolated ephemeral `.venv` under `/tmp/benchgate_setup_<run_id>/.venv`!
   - Reusing the harness's own `.venv` causes `site-packages` entry-point and `conftest.py` collisions (for example, `Mixed configuration` errors when a target library or pytest plugin is also installed in the harness environment).
   - Use `install_strategy = "none"` ONLY for small, unpackaged standalone scripts/modules with no `pyproject.toml`/`setup.py`/`setup.cfg`.

2. **Python Layout Detection**:
   - **`src/` layout** (`src/<pkg>/__init__.py`): set `pythonpath = ["src", "."]`.
   - **Flat package layout** (`<pkg>/__init__.py` at repo root): set `pythonpath = ["."]`.
   - **Single-module / script repo**: set `pythonpath = ["."]`.

3. **Synthesizing `_benchgate_workload.py`**:
   - Import 1–3 pure compute functions from the repository's public modules (avoid CLI argument parsers, HTTP servers, GUI/plotting calls, or disk/network I/O).
   - Construct medium-sized deterministic inputs (seeded with `42`) so `run_workload()` runs in **0.3–2.5s** total — long enough for `cProfile` to collect accurate hotspot percentages, short enough for fast CI.
   - Always include an `if __name__ == "__main__": run_workload()` guard so smoke checks can execute the file directly.

4. **Scoping Verification Tests (`pytest_targets`)**:
   - Large repositories often contain hundreds of test files. Match each candidate module (e.g. `pkg/algorithms/shortest_paths.py`) to its closest test file(s) (e.g. `pkg/algorithms/tests/test_shortest_paths.py` or `tests/test_shortest_paths.py`).
   - Stage 00 smoke-tests BOTH `_benchgate_workload.py` AND `pytest_targets` inside the isolated `.venv` before Stage 01 starts, catching any missing test dependencies or collection errors early.

5. **Native C / C++ Repositories**:
   - If `CMakeLists.txt` or `Makefile` is present, include `"c"` / `"cpp"` in `languages` and let BenchGate's native adapter build & profile via `perf` / `gprof`.
