"""BenchGate modular Dual-Loop Harness."""

from benchgate.harness.config import load_repo_toml, resolve_run_config
from benchgate.harness.loop_optimize import UserGateCallback, optimize_hotspot
from benchgate.harness.loop_profile import (
    EventCallback,
    ProfiledTarget,
    discover_hotspots,
    profile_and_slice_target,
)
from benchgate.harness.orchestrator import BenchGateHarness
from benchgate.harness.report import (
    render_html_report,
    render_markdown_report,
    write_session_report,
)

__all__ = [
    "BenchGateHarness",
    "EventCallback",
    "ProfiledTarget",
    "UserGateCallback",
    "discover_hotspots",
    "load_repo_toml",
    "optimize_hotspot",
    "profile_and_slice_target",
    "render_html_report",
    "render_markdown_report",
    "resolve_run_config",
    "write_session_report",
]
