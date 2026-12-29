---
name: benchgate-env-isolation
description: Mandatory environment-isolation rule for BenchGate Stage 00 onboarding — always isolate packaged target Python repositories in a clean ephemeral `.venv` and smoke-test both workload and scoped `pytest` before Stage 01.
---

# BenchGate Stage 00 Environment Isolation

## Failure Mode Caught
When BenchGate reused its own `.venv` (`sys.executable`) to profile and verify an external packaged Python repository, third-party distributions and pytest entry-point plugins already installed in BenchGate's `site-packages` collided with the target repo's source tree and `conftest.py` (for example, `Mixed configuration` / entry-point collisions in `networkx/conftest.py` when a distribution with the same name or plugin entry points existed in BenchGate's `.venv`). Because Stage 00 had only smoke-tested `_benchgate_workload.py` and not `pytest`, the broken test environment surfaced only in Stage 04, wasting LLM optimization retries.

## Mandatory Rules
1. **Never reuse BenchGate's `.venv` for packaged Python repositories**:
   - Whenever a target repo has `pyproject.toml`, `setup.py`, `setup.cfg`, `requirements.txt`, or `Pipfile` — OR `plan.install_strategy == "editable"` — OR any candidate public module collides with a distribution in `sys.executable`'s `site-packages` — **always** create a clean ephemeral venv at `/tmp/benchgate_setup_<run_id>/.venv` via `uv venv --python 3.12 <venv_dir>`.
2. **Offline-first fast provisioning inside `<setup_root>/.venv`**:
   - Install `pytest` with `uv pip install --python <venv_py> --offline pytest` first (sub-second from cache), falling back online only if not cached.
   - Install the target repo editable with `SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0` (required when `.git` is stripped by `copytree`) in fast-to-fallback order, stopping on the first `returncode == 0`:
     1. `uv pip install --python <venv_py> --offline -e <repo_copy>` (installs editable package + cached `[project].dependencies` in ~10ms)
     2. `uv pip install --python <venv_py> --offline --no-deps -e <repo_copy>` (3ms cached build-backend install when a dependency isn't cached)
     3. `uv pip install --python <venv_py> --no-build-isolation --no-deps -e <repo_copy>`
     4. `uv pip install --python <venv_py> --no-deps -e <repo_copy>` (online fallback when network is enabled)
   - Install any `plan.extra_packages` offline-first, then online fallback.
   - Never fall back to BenchGate's `sys.executable` once the isolated venv exists.
3. **Dual Smoke-Test in Stage 00**:
   - Smoke-test **both** `_benchgate_workload.py` **and** scoped `plan.pytest_targets` (`<venv_py> -m pytest -q <targets...>`) inside the clean ephemeral venv before handing off to Stage 01.
   - If either fails, feed the exact stderr/stdout back into Stage 00's self-healing retry loop so Stage 04 never wastes Optimizer retries on a broken test environment.
4. **Guaranteed Cleanup**:
   - Always delete `/tmp/benchgate_setup_<run_id>/` (including its `.venv`) in `__exit__` and on `__enter__` exceptions unless `keep_setup_env=True`.
5. **Host PYTHONPATH & User-Site Immunity**:
   - BenchGate strips external `PYTHONPATH` and sets `PYTHONNOUSERSITE=1` across all worker, `uv pip install`, and `pytest` subprocesses, prunes external `site-packages`/`dist-packages` from `sys.path` inside `.venv` via `sanitize_venv_sys_path()`, and configures `addopts = ["--disable-plugin-autoload", "-p", "anyio"]` in `pyproject.toml` so global host environments (e.g. ROS 2 `/opt/ros/...`, Conda, `~/.local`) never crash `pytest` or shadow `.venv` packages on any user's machine.
