"""Rich CLI for BenchGate dual-loop performance optimization & CI gatekeeper."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from benchgate import (
    get_user_env_file,
    load_benchgate_env,
    resolve_repo_input_path,
)
from benchgate.agents.factory import set_llm_credentials
from benchgate.agents.routing import (
    HARDCODED_ROLE_DEFAULTS,
    ROLES,
    add_custom_model,
    describe_routing,
    list_configured_env_providers,
    load_custom_models,
    provider_env_var,
    remove_custom_model,
)
from benchgate.agents.setup_agent import (
    SetupAgent,
    deterministic_fallback_setup_plan,
    inspect_repo,
)
from benchgate.harness.loop_profile import discover_hotspots
from benchgate.harness.orchestrator import BenchGateHarness
from benchgate.languages.base import default_registry
from benchgate.memory import CodebaseMemory
from benchgate.models import HotspotResult, RunConfig, SessionReport

console = Console()

DEMO_BASELINE_PAIRS: tuple[tuple[str, str], ...] = (
    ("_baseline/service.py", "service.py"),
    ("native/_baseline/order_rollup.c", "native/order_rollup.c"),
    ("native/_baseline/sku_matcher.cpp", "native/sku_matcher.cpp"),
)


def reset_demo_files(repo_path: str | Path = "shop_metrics_demo") -> list[str]:
    """Restore shop_metrics_demo hotspot source files from their `_baseline/` copies."""
    root = resolve_repo_input_path(repo_path)
    restored: list[str] = []
    for src_rel, dst_rel in DEMO_BASELINE_PAIRS:
        src = root / src_rel
        dst = root / dst_rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            restored.append(dst_rel)
    return restored


def _parse_languages(lang_arg: str) -> list[str]:
    val = lang_arg.strip().lower()
    if val in ("all", "*"):
        return ["python", "c", "cpp"]
    parts = [p.strip().lower() for p in val.split(",") if p.strip()]
    normalized: list[str] = []
    for p in parts:
        if p == "c++":
            p = "cpp"
        if p not in ("python", "c", "cpp"):
            raise ValueError(f"Unsupported language '{p}'. Choose from: all, python, c, cpp.")
        if p not in normalized:
            normalized.append(p)
    return normalized or ["python", "c", "cpp"]


def _parse_targets(raw_targets: list[str] | None) -> list[str]:
    if not raw_targets:
        return []
    out: list[str] = []
    for item in raw_targets:
        for piece in item.split(","):
            piece = piece.strip()
            if piece:
                out.append(piece)
    return out


def _build_role_overrides(args: argparse.Namespace) -> dict[str, str]:
    overrides: dict[str, str] = {}
    if getattr(args, "model", None):
        overrides["*"] = args.model.strip()
    for role in ROLES:
        val = getattr(args, f"{role}_model", None)
        if val:
            overrides[role] = val.strip()
    return overrides


def _print_models_table(
    overrides: dict[str, str] | None = None,
    repo_path: str | Path | None = None,
) -> None:
    routing = describe_routing(overrides=overrides, repo_path=repo_path)
    table = Table(
        title="BenchGate Per-Role LLM Routing",
        header_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("Role", style="bold white", no_wrap=True)
    table.add_column("Active Model", style="bold green", no_wrap=True)
    table.add_column("Default", style="dim")
    table.add_column("Source", style="yellow")
    table.add_column("Provider", style="magenta")
    table.add_column("Env Override", style="cyan")

    for role in ROLES:
        meta = routing[role]
        table.add_row(
            role,
            meta["model"],
            meta.get("default", HARDCODED_ROLE_DEFAULTS[role]),
            meta["source"],
            meta["provider"],
            meta["env_var"],
        )
    console.print(table)


def _print_discovered_table(hotspots: list[Any]) -> None:
    if not hotspots:
        console.print("[yellow]No hotspots discovered in Stage 01.[/yellow]")
        return
    table = Table(
        title="Stage 01 • Discovered Hotspots",
        header_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("#", justify="right", style="dim")
    table.add_column("Symbol", style="bold white")
    table.add_column("Lang", style="magenta")
    table.add_column("File", style="cyan")
    table.add_column("Self (ms)", justify="right", style="yellow")
    table.add_column("Cum (ms)", justify="right", style="green")
    table.add_column("Calls", justify="right")
    table.add_column("% Total", justify="right")

    for idx, h in enumerate(hotspots[:20], start=1):
        table.add_row(
            str(idx),
            h.name,
            h.language,
            f"{h.file_path}:{h.lineno}",
            f"{h.tottime_ms:.2f}",
            f"{h.cumtime_ms:.2f}",
            str(h.ncalls),
            f"{h.pct_total:.1f}%",
        )
    console.print(table)


def _print_session_summary(report: SessionReport) -> None:
    table = Table(
        title=f"BenchGate Session Summary ({report.run_id})",
        header_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("Hotspot", style="bold white")
    table.add_column("Lang", style="magenta")
    table.add_column("Base p99", justify="right")
    table.add_column("New p99", justify="right", style="bold green")
    table.add_column("Speedup", justify="right", style="bold cyan")
    table.add_column("SQL", justify="right")
    table.add_column("Sanitizer", justify="center")
    table.add_column("AST Savings", justify="right")
    table.add_column("Attempts", justify="right")
    table.add_column("Status", style="bold")

    for r in report.results:
        base = r.baseline
        fin = r.final_metrics
        last_gate = r.attempts[-1].gate if r.attempts else None
        sql_str = (
            f"{base.sql_query_count}->{fin.sql_query_count}"
            if base.sql_query_count is not None and fin and fin.sql_query_count is not None
            else "-"
        )
        san_ok = last_gate.sanitizer_ok if last_gate else False
        san_str = "[green]PASS[/green]" if san_ok else "[red]FAIL[/red]"
        speedup = f"{last_gate.speedup_x:.2f}x" if (last_gate and last_gate.passed) else "-"
        new_p99 = f"{fin.p99_ms:.2f} ms" if fin else "-"
        status_str = (
            f"[green]{r.user_decision}[/green]"
            if r.accepted
            else f"[yellow]{r.user_decision}[/yellow]"
        )
        table.add_row(
            r.spec.name,
            r.spec.language,
            f"{base.p99_ms:.2f} ms",
            new_p99,
            speedup,
            sql_str,
            san_str,
            f"{r.slice_info.token_savings_pct:.1f}%",
            str(len(r.attempts)),
            status_str,
        )
    console.print(table)
    if report.executive_summary:
        console.print(
            Panel(
                report.executive_summary.strip(),
                title="05 • Executive Summary",
                border_style="cyan",
            )
        )
    if report.output_dir:
        console.print(f"[bold green]Reports written to:[/bold green] {report.output_dir}")


def _cli_event_handler(ev: dict[str, Any]) -> None:
    etype = ev.get("type", "")
    hotspot = ev.get("hotspot", "")

    if etype == "llm_working":
        st = ev.get("status", "")
        role = ev.get("role", "llm")
        model = ev.get("model", "")
        elapsed = ev.get("elapsed_s", 0.0)
        if st == "start":
            console.print(f"  [dim]⋯ [{role} • {model}] thinking…[/dim]")
        elif st == "heartbeat":
            console.print(f"  [dim]⋯ [{role} • {model}] still working ({elapsed:.0f}s elapsed)…[/dim]")
        elif st == "timeout":
            console.print(f"  [bold yellow]⚠ [{role} • {model}] timed out after {elapsed:.0f}s — activating safe fallback[/bold yellow]")
    elif etype == "warning":
        console.print(f"  [yellow]⚠ {ev.get('message', '')}[/yellow]")
    elif etype == "setup_start":
        console.print(
            f"[bold magenta]00 SETUP[/bold magenta] Inspecting unconfigured repository "
            f"[cyan]{ev.get('repo_path', '')}[/cyan] "
            f"[dim](mode={ev.get('setup_mode', 'auto')}, model={ev.get('model', 'gemini-4-neon')})[/dim]"
        )
    elif etype == "setup_plan":
        plan = ev.get("plan") if isinstance(ev.get("plan"), dict) else ev
        console.print(
            f"  [magenta]00 Plan[/magenta]: langs={plan.get('languages', [])} | "
            f"pythonpath={plan.get('pythonpath', [])} | "
            f"install={plan.get('install_strategy', 'none')} | "
            f"entrypoint=[cyan]{plan.get('entrypoint', '')}[/cyan] | "
            f"scoped_pytest={len(plan.get('pytest_targets', []))} file(s)"
        )
    elif etype == "setup_smoke_retry":
        console.print(
            f"  [yellow]↻ 00 SETUP SMOKE RETRY[/yellow] (Attempt {ev.get('attempt', '?')}): "
            f"{str(ev.get('error', ''))[:160]}"
        )
    elif etype == "setup_ready":
        console.print(
            f"  [bold green]00 SETUP READY[/bold green]: ephemeral workspace "
            f"[dim]{ev.get('repo_copy', '')}[/dim] "
            f"(smoke={'PASS' if ev.get('smoke_ok') else 'WARN'}, attempts={ev.get('attempts_used', 1)})"
        )
    elif etype == "setup_cleanup":
        action = "kept" if ev.get("kept") else "cleaned up"
        console.print(
            f"[dim]00 SETUP[/dim] Ephemeral workspace {action}: {ev.get('setup_root', '')}"
        )
    elif etype == "memory_synced":
        stats = ev.get("stats", {})
        console.print(
            f"[cyan]01 PROFILE[/cyan] Memory synced: "
            f"[bold]{stats.get('total_files', 0)}[/bold] files "
            f"([green]+{stats.get('indexed', 0)}[/green] indexed, "
            f"{stats.get('skipped', 0)} cached), "
            f"[bold]{stats.get('total_symbols', 0)}[/bold] symbols."
        )
    elif etype == "hotspot_start":
        console.rule(
            f"[bold white]{hotspot}[/bold white] [magenta]({ev.get('language')})[/magenta] • {ev.get('file_path')}"
        )
    elif etype == "slice_ready":
        console.print(
            f"  [cyan]AST Slice[/cyan]: {ev.get('slice_chars')} / {ev.get('full_file_chars')} chars "
            f"([bold green]{ev.get('token_savings_pct', 0):.1f}% token savings[/bold green])"
        )
    elif etype == "baseline_ready":
        b = ev.get("baseline", {})
        sql_part = (
            f" | SQL=[bold yellow]{b['sql_query_count']}[/bold yellow]"
            if b.get("sql_query_count") is not None
            else ""
        )
        console.print(
            f"  [cyan]01 Baseline[/cyan]: p50={b.get('p50_ms', 0):.2f}ms "
            f"p90={b.get('p90_ms', 0):.2f}ms p99=[bold]{b.get('p99_ms', 0):.2f}ms[/bold]{sql_part}"
        )
    elif etype == "diagnosis":
        text = str(ev.get("diagnosis", "")).strip().splitlines()[0] if ev.get("diagnosis") else ""
        console.print(
            f"  [blue]02 DIAGNOSE[/blue] [dim]({ev.get('model')})[/dim]: {text[:140]}"
        )
    elif etype == "symbol_lookup":
        console.print(
            f"  [bright_cyan]get_symbol[/bright_cyan]([bold]{ev.get('symbol')}[/bold]) -> fetched from CodebaseMemory"
        )
    elif etype == "attempt_result":
        attempt = ev.get("attempt")
        max_r = ev.get("max_retries")
        gate = ev.get("gate", {})
        passed = bool(gate.get("passed"))
        patched = ev.get("patched") or {}
        model = ev.get("model", "")
        if passed:
            sql_note = ""
            if patched.get("sql_query_count") is not None:
                sql_note = f" | SQL={patched['sql_query_count']}"
            san = gate.get("sanitizer") or {}
            san_tool = san.get("tool", "sanitizer")
            pytest_note = ""
            if gate.get("pytest_ok") is not None:
                pytest_note = f" | pytest={'PASS' if gate['pytest_ok'] else 'FAIL'}"
            console.print(
                f"  [bold green]04 VERIFY PASS[/bold green] (Attempt {attempt}/{max_r}, {model}): "
                f"p99=[bold green]{patched.get('p99_ms', 0):.2f}ms[/bold green] "
                f"([bold cyan]{gate.get('speedup_x', 0):.2f}x[/bold cyan], "
                f"-{gate.get('p99_improvement_pct', 0):.1f}%)"
                f"{sql_note} | {san_tool}=PASS{pytest_note}"
            )
        else:
            reasons = "; ".join(gate.get("failure_reasons", [])) or "Verification failed"
            console.print(
                f"  [bold red]04 VERIFY REJECTED[/bold red] (Attempt {attempt}/{max_r}, {model}): "
                f"[red]{reasons}[/red]"
            )
            san = gate.get("sanitizer") or {}
            if san and not san.get("passed") and san.get("findings"):
                console.print(
                    f"    [red]Sanitizer ({san.get('tool')})[/red]: {' | '.join(san['findings'][:3])}"
                )
    elif etype == "retry_scheduled":
        console.print(
            f"  [yellow]↻ RETRY LOOP (04 -> 03)[/yellow] Feeding exact diagnostic into Attempt {ev.get('next_attempt')}..."
        )


def _interactive_user_gate(result: HotspotResult) -> str:
    """Display syntax-highlighted diff & metrics and prompt for User Gate decision."""
    if result.final_diff:
        console.print(
            Panel(
                Syntax(result.final_diff, "diff", theme="monokai", word_wrap=False),
                title=f"Unified Diff • {result.spec.file_path}:{result.spec.name}",
                border_style="green",
            )
        )
    console.print(
        Text.from_markup(
            "[bold yellow]USER GATE[/bold yellow]: "
            "[bold green][a][/bold green] Approve & Continue  "
            "[bold cyan][f][/bold cyan] Approve & Stop  "
            "[bold yellow][s][/bold yellow] Skip  "
            "[bold red][q][/bold red] Stop"
        )
    )
    choice = Prompt.ask("Decision", choices=["a", "f", "s", "q"], default="a")
    mapping = {
        "a": "approve_continue",
        "f": "approve_stop",
        "s": "skip",
        "q": "stop",
    }
    return mapping[choice]


def _resolve_target_path(raw: str | Path) -> tuple[Path, str | None]:
    """Resolve a target folder or single source file into `(repo_root, single_file_name_or_None)`."""
    p = resolve_repo_input_path(raw)
    if p.is_file():
        return p.parent, p.name
    return p, None


def _apply_single_file_run_options(
    repo_root: Path,
    single_file: str,
    targets: list[str],
    languages: list[str],
) -> tuple[list[str], list[str]]:
    """Derive language and qualified `file:func` targets when running against a single file."""
    reg = default_registry()
    file_path = repo_root / single_file
    adapter = reg.for_path(file_path)
    resolved_langs = [adapter.language] if adapter else languages
    if not targets and adapter is not None:
        _imports, cards = adapter.index_file(file_path, repo_root, "")
        resolved_targets = [
            f"{single_file}:{c.name}"
            for c in cards
            if c.kind == "function" and not c.name.startswith("_") and c.name != "main"
        ]
    else:
        resolved_targets = [
            t if ":" in t else f"{single_file}:{t}" for t in targets
        ]
    return resolved_targets, resolved_langs


def _cmd_run(args: argparse.Namespace) -> int:
    repo_root, single_file = _resolve_target_path(args.repo_pos or args.repo)
    repo_str = str(repo_root)
    languages = _parse_languages(args.lang)
    targets = _parse_targets(args.target)
    setup_mode = args.setup
    discover = not args.no_discover
    if single_file is not None:
        targets, languages = _apply_single_file_run_options(
            repo_root, single_file, targets, languages
        )
        if setup_mode == "auto":
            setup_mode = "off"
        discover = False
    role_overrides = _build_role_overrides(args)

    display_target = str(repo_root / single_file) if single_file else repo_str
    console.print(
        Panel.fit(
            f"[bold white]BenchGate Dual-Loop Performance Gatekeeper[/bold white]\n"
            f"Repo: [cyan]{display_target}[/cyan] | Languages: [magenta]{', '.join(languages)}[/magenta] | "
            f"Mode: [yellow]{'Dry-Run Trap Demo' if args.dry_run else 'Live Gemini ADK'}[/yellow]",
            border_style="bright_cyan",
        )
    )
    _print_models_table(overrides=role_overrides, repo_path=repo_str)

    config = RunConfig(
        repo_path=repo_str,
        targets=targets,
        languages=languages,
        entrypoint=args.entrypoint,
        runs=args.runs,
        warmup=args.warmup,
        max_retries=args.max_retries,
        min_p99_improvement_pct=args.min_p99_drop,
        dry_run=args.dry_run,
        auto_approve=args.auto,
        apply_patches=args.apply,
        use_pytest=not args.no_pytest,
        discover=discover,
        synthesize_tests=args.synthesize_tests,
        concurrency=max(1, args.concurrency),
        setup_mode=setup_mode,
        keep_setup_env=args.keep_setup_env,
        role_models=role_overrides,
    )

    cli_keys, cli_base = _collect_cli_credentials(args)
    gate_cb = None if args.auto else _interactive_user_gate
    harness = BenchGateHarness(
        config=config,
        event_callback=_cli_event_handler,
        user_gate_callback=gate_cb,
        api_keys=cli_keys,
        api_base=cli_base,
    )
    report = harness.run()
    _print_session_summary(report)
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    repo_root, single_file = _resolve_target_path(args.repo_pos or args.repo)
    languages = _parse_languages(args.lang)
    registry = default_registry()
    console.print(f"[cyan]Stage 01 Profiling[/cyan] {repo_root} ({', '.join(languages)})...")
    discovered = discover_hotspots(
        repo_root=repo_root,
        languages=languages,
        entrypoint=args.entrypoint,
        registry=registry,
    )
    if single_file is not None:
        discovered = [h for h in discovered if h.file_path == single_file]
    _print_discovered_table(discovered)
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    repo_root, single_file = _resolve_target_path(args.repo_pos or args.repo)
    memory = CodebaseMemory(repo_root)
    stats = memory.sync(default_registry())
    summary = memory.get_summary()

    symbols = summary["symbols"]
    total_files = stats["total_files"]
    if single_file is not None:
        symbols = [c for c in symbols if c.get("file_path") == single_file]
        total_files = 1

    console.print(
        Panel.fit(
            f"[bold cyan]CodebaseMemory Sync Complete[/bold cyan]\n"
            f"Repo: {stats['repo_root']}"
            + (f" (file: {single_file})" if single_file else "")
            + f"\nFiles: [bold]{total_files}[/bold] "
            f"(+{stats['indexed']} indexed, {stats['skipped']} cached, -{stats['removed']} removed)\n"
            f"Symbols: [bold]{len(symbols)}[/bold] | "
            f"Persisted Edge Cases: [bold]{summary['total_edge_cases']}[/bold]",
            border_style="green",
        )
    )

    table = Table(
        title="Indexed Symbol Cards (AST / C / C++)",
        header_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("Symbol", style="bold white")
    table.add_column("Lang", style="magenta")
    table.add_column("File:Line", style="cyan")
    table.add_column("Calls", style="dim")
    table.add_column("Constants", style="yellow")
    table.add_column("Inferred Use Cases", style="green")

    for card in symbols[:40]:
        table.add_row(
            card["name"],
            card["language"],
            f"{card['file_path']}:{card['lineno']}",
            ", ".join(card.get("calls", [])[:4]) or "-",
            ", ".join(card.get("constants", [])[:4]) or "-",
            "; ".join(card.get("use_cases", [])[:2]) or "-",
        )
    console.print(table)
    return 0


def _cmd_setup(args: argparse.Namespace) -> int:
    repo_root, single_file = _resolve_target_path(args.repo_pos or args.repo)
    snapshot = inspect_repo(repo_root)
    if single_file is not None:
        snapshot = snapshot.model_copy(update={"sample_source_files": [single_file]})
    overrides: dict[str, str] = {}
    if args.setup_model:
        overrides["setup"] = args.setup_model.strip()

    if args.dry_run:
        plan = deterministic_fallback_setup_plan(snapshot)
        model_used = "deterministic-fallback (--dry-run)"
    else:
        cli_keys, cli_base = _collect_cli_credentials(args)
        agent = SetupAgent(overrides=overrides, repo_path=repo_root)
        set_llm_credentials(cli_keys, cli_base)
        try:
            plan, meta = agent.plan(snapshot)
        finally:
            set_llm_credentials(None, None)
        model_used = meta.model_used

    console.print(
        Panel.fit(
            f"[bold magenta]Stage 00 • SetupPlan Preview (read-only)[/bold magenta]\n"
            f"Repo: [cyan]{snapshot.repo_root}[/cyan]\n"
            f"Model: [green]{model_used}[/green] | "
            f"Languages: [magenta]{', '.join(plan.languages) or '-'}[/magenta]\n"
            f"PYTHONPATH: [yellow]{', '.join(plan.pythonpath) or '.'}[/yellow] | "
            f"Install Strategy: [bold]{plan.install_strategy}[/bold]\n"
            f"Entrypoint: [cyan]{plan.entrypoint or '-'}[/cyan] | "
            f"Scoped Pytest Targets: [bold]{len(plan.pytest_targets)}[/bold]",
            border_style="magenta",
        )
    )

    if plan.pytest_targets:
        console.print(
            f"[bold]Scoped pytest targets:[/bold] {', '.join(plan.pytest_targets[:10])}"
        )

    if plan.candidate_targets:
        table = Table(
            title="Proposed Candidate Hotspot Targets",
            header_style="bold cyan",
            border_style="bright_black",
        )
        table.add_column("File", style="cyan")
        table.add_column("Symbol", style="bold white")
        table.add_column("Lang", style="magenta")
        table.add_column("Comparison", style="yellow")
        table.add_column("Pytest Targets", style="dim")
        for cand in plan.candidate_targets:
            table.add_row(
                cand.file_path,
                cand.symbol,
                cand.language,
                cand.comparison_mode,
                ", ".join(cand.pytest_targets[:3]) or "-",
            )
        console.print(table)

    if plan.rationale:
        console.print(Panel(plan.rationale.strip(), title="Rationale", border_style="cyan"))

    if plan.workload_code:
        console.print(
            Panel(
                Syntax(plan.workload_code, "python", theme="monokai", word_wrap=False),
                title=f"Proposed {plan.workload_filename} (not written to disk)",
                border_style="green",
            )
        )
    return 0


def _cmd_models(args: argparse.Namespace) -> int:
    _print_models_table(repo_path=args.repo)
    return 0


def _cmd_reset_demo(args: argparse.Namespace) -> int:
    repo_root = resolve_repo_input_path(args.repo)
    restored = reset_demo_files(repo_root)
    if not restored:
        console.print(f"[yellow]No _baseline files found under {repo_root}.[/yellow]")
        return 1
    console.print(
        f"[bold green]Restored demo baseline files:[/bold green] {', '.join(restored)}"
    )
    return 0


def _default_global_bin_dir() -> Path:
    return (Path.home() / ".local" / "bin").expanduser()


def _path_contains(target_dir: Path) -> bool:
    target = target_dir.resolve()
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        try:
            if Path(entry).expanduser().resolve() == target:
                return True
        except OSError:
            continue
    return False


def _cmd_install_global(args: argparse.Namespace) -> int:
    bin_dir = Path(args.bin_dir).expanduser() if args.bin_dir else _default_global_bin_dir()
    bin_dir.mkdir(parents=True, exist_ok=True)
    # Use abspath (NOT Path.resolve()) so venv python symlinks preserve sys.prefix!
    py_exe = os.path.abspath(sys.executable)

    if os.name == "nt":
        launcher = bin_dir / "benchgate.cmd"
        launcher.write_text(
            f'@echo off\r\n"{py_exe}" -m benchgate.cli %*\r\n',
            encoding="utf-8",
        )
    else:
        launcher = bin_dir / "benchgate"
        launcher.write_text(
            "#!/usr/bin/env bash\n"
            "# Auto-generated by `benchgate install-global`\n"
            f'exec "{py_exe}" -m benchgate.cli "$@"\n',
            encoding="utf-8",
        )
        launcher.chmod(0o755)

    rc_updated: list[str] = []
    in_path = _path_contains(bin_dir)
    if (
        not in_path
        and not args.no_shell_rc
        and os.name != "nt"
        and bin_dir.resolve() == _default_global_bin_dir().resolve()
    ):
        snippet = '\n# benchgate global cli\nexport PATH="$HOME/.local/bin:$PATH"\n'
        rc_candidates = [Path.home() / ".bashrc"]
        zshrc = Path.home() / ".zshrc"
        if zshrc.is_file():
            rc_candidates.append(zshrc)
        for rc in rc_candidates:
            existing = rc.read_text(encoding="utf-8") if rc.is_file() else ""
            if "# benchgate global cli" not in existing and '$HOME/.local/bin' not in existing:
                rc.write_text(existing + snippet, encoding="utf-8")
                rc_updated.append(str(rc))

    rc_note = (
        f"\nUpdated shell rc: [cyan]{', '.join(rc_updated)}[/cyan] (open a new shell or `source` it)"
        if rc_updated
        else ""
    )
    path_note = (
        "[green]already on PATH[/green]"
        if in_path
        else f"[yellow]not currently on PATH[/yellow] — add `{bin_dir}` to PATH"
    )
    console.print(
        Panel.fit(
            f"[bold green]BenchGate Global CLI Installed[/bold green]\n"
            f"Launcher: [cyan]{launcher}[/cyan] ({path_note}){rc_note}\n\n"
            f"Try from any folder:\n"
            f"  [bold]benchgate doctor[/bold]\n"
            f"  [bold]benchgate run .[/bold]\n"
            f"  [bold]benchgate serve[/bold]",
            border_style="green",
        )
    )
    return 0


def _cmd_uninstall_global(args: argparse.Namespace) -> int:
    bin_dir = Path(args.bin_dir).expanduser() if args.bin_dir else _default_global_bin_dir()
    removed: list[str] = []
    for name in ("benchgate", "benchgate.cmd"):
        target = bin_dir / name
        if target.exists() or target.is_symlink():
            target.unlink()
            removed.append(str(target))
    if not removed:
        console.print(f"[yellow]No global benchgate launcher found in {bin_dir}.[/yellow]")
        return 0
    console.print(f"[bold green]Removed global launcher(s):[/bold green] {', '.join(removed)}")
    return 0


def _mask_secret(value: str | None) -> str:
    if not value:
        return "[yellow]not set[/yellow]"
    v = value.strip()
    if len(v) <= 8:
        return "[green]set[/green] (****)"
    return f"[green]set[/green] ({v[:4]}…{v[-4:]})"


def _upsert_env_file(env_path: Path, updates: dict[str, str]) -> None:
    env_path.parent.mkdir(parents=True, exist_ok=True)
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []
    remaining = dict(updates)
    out_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k in remaining:
                out_lines.append(f"{k}={remaining.pop(k)}")
                continue
        out_lines.append(line)
    for k, v in remaining.items():
        out_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    if os.name != "nt":
        try:
            env_path.chmod(0o600)
        except OSError:
            pass


def _collect_cli_credentials(args: argparse.Namespace) -> tuple[dict[str, str], str | None]:
    api_keys: dict[str, str] = {}
    if getattr(args, "api_key", None):
        api_keys["*"] = args.api_key.strip()
    for pair in getattr(args, "provider_keys", None) or []:
        if "=" not in pair:
            raise ValueError(f"Invalid --provider-key '{pair}'. Expected VENDOR=KEY.")
        vendor, key = pair.split("=", 1)
        vendor = vendor.strip()
        key = key.strip()
        if not vendor or not key:
            raise ValueError(f"Invalid --provider-key '{pair}'. Vendor and key cannot be empty.")
        api_keys[vendor] = key
    api_base = getattr(args, "api_base", None)
    return api_keys, (api_base.strip() if api_base and api_base.strip() else None)


def _cmd_config(args: argparse.Namespace) -> int:
    env_file = get_user_env_file()
    updates: dict[str, str] = {}
    if args.set_key:
        env_key = provider_env_var(args.provider or "gemini")
        updates[env_key] = args.set_key.strip()
    if args.api_base and not args.add_model:
        updates["BENCHGATE_API_BASE"] = args.api_base.strip()
    for pair in args.set_items or []:
        if "=" not in pair:
            raise ValueError(f"Invalid --set '{pair}'. Expected KEY=VALUE.")
        k, v = pair.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Invalid --set '{pair}'. Key cannot be empty.")
        updates[k] = v.strip()

    if updates:
        _upsert_env_file(env_file, updates)
        for k, v in updates.items():
            os.environ[k] = v
        keys_str = ", ".join(sorted(updates.keys()))
        console.print(
            f"[bold green]Updated {env_file}[/bold green] (keys: [cyan]{keys_str}[/cyan])"
        )

    mutated_models = False
    if args.add_model:
        add_custom_model(args.add_model.strip(), api_base=args.api_base)
        console.print(
            f"[bold green]Registered custom model:[/bold green] [cyan]{args.add_model.strip()}[/cyan]"
            + (f" (api_base={args.api_base.strip()})" if args.api_base else "")
        )
        mutated_models = True
    if args.remove_model:
        remove_custom_model(args.remove_model.strip())
        console.print(
            f"[bold yellow]Removed custom model:[/bold yellow] [cyan]{args.remove_model.strip()}[/cyan]"
        )
        mutated_models = True

    if args.show or (not updates and not mutated_models):
        loaded = load_benchgate_env()
        global_bin = shutil.which("benchgate") or "(not on PATH)"
        providers = list_configured_env_providers()
        provider_lines = []
        for prov in providers:
            ek = provider_env_var(prov)
            val = os.environ.get(ek) or (os.environ.get("GOOGLE_API_KEY") if prov == "gemini" else None)
            provider_lines.append(f"  {prov} ({ek}): {_mask_secret(val)}")
        if not provider_lines:
            provider_lines.append("  (none configured — offline --dry-run ready)")
        custom_models = load_custom_models()
        cm_str = ", ".join(m["model"] for m in custom_models) if custom_models else "(none — built-in Gemini 4 family)"
        console.print(
            Panel.fit(
                f"[bold cyan]BenchGate Global Configuration[/bold cyan]\n"
                f"Global CLI: [white]{global_bin}[/white]\n"
                f"User .env: [cyan]{env_file}[/cyan] ({'exists' if env_file.is_file() else 'not created yet'})\n"
                f"Loaded .env files: {', '.join(loaded) if loaded else '(none)'}\n"
                f"Configured Provider Keys:\n" + "\n".join(provider_lines) + "\n"
                f"Custom Models: [magenta]{cm_str}[/magenta]",
                border_style="cyan",
            )
        )
        _print_models_table()
    return 0


def _os_install_hint(tool: str) -> str:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        hints = {
            "c": "xcode-select --install",
            "cpp": "xcode-select --install",
            "make": "xcode-select --install",
            "cmake": "brew install cmake",
            "uv": "brew install uv",
            "perf": "macOS uses Instruments/dtrace (gprof/perf optional)",
        }
        return hints.get(tool, f"brew install {tool}")
    if sys_name == "windows":
        return "Recommended: use WSL2 Ubuntu (`wsl --install`) + `apt install build-essential cmake`"
    if shutil.which("dnf"):
        hints = {
            "c": "sudo dnf install gcc",
            "cpp": "sudo dnf install gcc-c++",
            "asan": "sudo dnf install libasan libubsan",
            "make": "sudo dnf install make",
            "cmake": "sudo dnf install cmake",
            "perf": "sudo dnf install perf binutils",
            "uv": "curl -LsSf https://astral.sh/uv/install.sh | sh",
        }
        return hints.get(tool, f"sudo dnf install {tool}")
    hints = {
        "c": "sudo apt-get install -y build-essential",
        "cpp": "sudo apt-get install -y build-essential",
        "asan": "sudo apt-get install -y build-essential",
        "make": "sudo apt-get install -y build-essential",
        "cmake": "sudo apt-get install -y cmake",
        "perf": "sudo apt-get install -y linux-tools-common binutils",
        "uv": "curl -LsSf https://astral.sh/uv/install.sh | sh",
    }
    return hints.get(tool, f"sudo apt-get install -y {tool}")


def _probe_c_cpp_compilers() -> tuple[str | None, str | None, bool, str]:
    c_comp: str | None = None
    cpp_comp: str | None = None
    try:
        from benchgate.languages.c_cpp_adapter import (
            resolve_c_compiler,
            resolve_cpp_compiler,
        )

        c_comp = resolve_c_compiler()
        cpp_comp = resolve_cpp_compiler()
    except Exception:
        c_comp = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        cpp_comp = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")

    if not c_comp:
        return c_comp, cpp_comp, False, "No C compiler found"

    try:
        from benchgate.languages.c_cpp_adapter import _probe_sanitizer_flags

        flags, san_ok = _probe_sanitizer_flags(c_comp, "-std=c11")
        return c_comp, cpp_comp, san_ok, " ".join(flags) if flags else "ASan/UBSan flags unavailable"
    except Exception:
        with tempfile.TemporaryDirectory(prefix="bg_doc_") as tmp:
            src = Path(tmp) / "t.c"
            exe = Path(tmp) / "t"
            src.write_text("int main(void){return 0;}\n", encoding="utf-8")
            proc = subprocess.run(
                [c_comp, "-fsanitize=address,undefined", str(src), "-o", str(exe)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            ok = proc.returncode == 0
            return c_comp, cpp_comp, ok, "-fsanitize=address,undefined" if ok else "link failed"


def _cmd_doctor(_args: argparse.Namespace) -> int:
    table = Table(
        title="BenchGate Environment Doctor",
        header_style="bold cyan",
        border_style="bright_black",
    )
    table.add_column("Check", style="bold white", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Details", style="dim")
    table.add_column("Hint", style="yellow")

    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"
    table.add_row("OS / Arch", "[green]OK[/green]", os_info, "-")

    in_venv = sys.prefix != sys.base_prefix
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    table.add_row(
        "Python & Venv",
        "[green]OK[/green]" if in_venv else "[yellow]SYSTEM[/yellow]",
        f"Python {py_ver} ({sys.executable})",
        "-" if in_venv else "Prefer running inside .venv for isolation",
    )

    bg_bin = shutil.which("benchgate")
    table.add_row(
        "Global benchgate",
        "[green]OK[/green]" if bg_bin else "[yellow]MISSING[/yellow]",
        bg_bin or "Not found on PATH",
        "-" if bg_bin else "Run `benchgate install-global`",
    )

    configured_providers = list_configured_env_providers()
    table.add_row(
        "LLM API Keys",
        "[green]OK[/green]" if configured_providers else "[yellow]NOT SET[/yellow]",
        f"Configured provider(s): {', '.join(configured_providers)}" if configured_providers else "Offline --dry-run works; live runs need a key",
        "-" if configured_providers else "Run `benchgate config --provider <vendor> --set-key <KEY>` or pass `--api-key`",
    )

    uv_bin = shutil.which("uv")
    pytest_bin = shutil.which("pytest") or (
        str(Path(sys.executable).parent / "pytest")
        if (Path(sys.executable).parent / "pytest").exists()
        else None
    )
    table.add_row(
        "uv & pytest",
        "[green]OK[/green]" if (uv_bin and pytest_bin) else "[yellow]PARTIAL[/yellow]",
        f"uv={uv_bin or 'missing'} | pytest={pytest_bin or 'missing'}",
        "-" if uv_bin else _os_install_hint("uv"),
    )

    c_comp, cpp_comp, san_ok, san_detail = _probe_c_cpp_compilers()
    table.add_row(
        "C Compiler",
        "[green]OK[/green]" if c_comp else "[yellow]OPTIONAL[/yellow]",
        c_comp or "Not found",
        "-" if c_comp else _os_install_hint("c"),
    )
    table.add_row(
        "C++ Compiler",
        "[green]OK[/green]" if cpp_comp else "[yellow]OPTIONAL[/yellow]",
        cpp_comp or "Not found",
        "-" if cpp_comp else _os_install_hint("cpp"),
    )
    table.add_row(
        "ASan / UBSan",
        "[green]OK[/green]" if san_ok else "[yellow]OPTIONAL[/yellow]",
        san_detail,
        "-" if san_ok else _os_install_hint("asan"),
    )

    make_bin = shutil.which("make")
    cmake_bin = shutil.which("cmake")
    table.add_row(
        "make & cmake",
        "[green]OK[/green]" if (make_bin and cmake_bin) else "[yellow]OPTIONAL[/yellow]",
        f"make={make_bin or 'missing'} | cmake={cmake_bin or 'missing'}",
        "-" if (make_bin and cmake_bin) else _os_install_hint("cmake"),
    )

    perf_bin = shutil.which("perf")
    gprof_bin = shutil.which("gprof")
    table.add_row(
        "perf / gprof",
        "[green]OK[/green]" if (perf_bin or gprof_bin) else "[yellow]OPTIONAL[/yellow]",
        f"perf={perf_bin or 'missing'} | gprof={gprof_bin or 'missing'}",
        "-" if (perf_bin or gprof_bin) else _os_install_hint("perf"),
    )

    console.print(table)
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    console.print(
        f"[bold cyan]Starting BenchGate Live Dashboard[/bold cyan] on "
        f"http://{args.host}:{args.port}"
    )
    uvicorn.run(
        "benchgate.web:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchgate",
        description="BenchGate — Dual-loop polyglot performance optimization & tail-latency CI gatekeeper.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # benchgate run
    p_run = sub.add_parser("run", help="Run the dual-loop optimization & verification harness.")
    p_run.add_argument(
        "repo_pos",
        nargs="?",
        default=None,
        help="Optional target folder or source file path (overrides --repo).",
    )
    p_run.add_argument("--repo", default="shop_metrics_demo", help="Path to target local codebase.")
    p_run.add_argument("--lang", default="all", help="Language filter: all|python|c|cpp (comma-separated).")
    p_run.add_argument(
        "--target",
        action="append",
        default=[],
        help="Target hotspot name or rel/file.py:func (repeatable or comma-separated).",
    )
    p_run.add_argument("--entrypoint", default=None, help="Optional custom workload entrypoint (module.py:func).")
    p_run.add_argument("--dry-run", action="store_true", help="Run deterministic offline trap-recovery demo.")
    p_run.add_argument("--runs", type=int, default=50, help="Timed benchmark iterations per run.")
    p_run.add_argument("--warmup", type=int, default=5, help="Warmup iterations before timing.")
    p_run.add_argument("--max-retries", type=int, default=3, help="Max self-healing retries per hotspot.")
    p_run.add_argument("--min-p99-drop", type=float, default=5.0, help="Minimum p99 improvement %% to pass.")
    p_run.add_argument("--auto", action="store_true", help="Non-interactive CI mode (auto-approve passing patches).")
    p_run.add_argument("--apply", action="store_true", help="Commit approved patches back to source files.")
    p_run.add_argument("--no-pytest", action="store_true", help="Skip pytest verification suite.")
    p_run.add_argument("--no-discover", action="store_true", help="Skip Stage 01 cProfile/native discovery.")
    p_run.add_argument(
        "--synthesize-tests",
        choices=["auto", "always", "off"],
        default="auto",
        help="Context-driven edge-case synthesis mode.",
    )
    p_run.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Max concurrent disjoint-file hotspot optimizations in --auto mode",
    )
    p_run.add_argument(
        "--setup",
        choices=["auto", "always", "off"],
        default="auto",
        help="Stage 00 Setup Agent mode for unconfigured repositories.",
    )
    p_run.add_argument(
        "--keep-setup-env",
        action="store_true",
        help="Keep ephemeral /tmp/benchgate_setup_<run_id> workspace after run.",
    )
    p_run.add_argument("--model", default=None, help="Global model override for all roles.")
    p_run.add_argument("--setup-model", default=None, help="Override model for Stage 00 Setup role.")
    p_run.add_argument("--profiler-model", default=None, help="Override model for Profiler role.")
    p_run.add_argument("--analyzer-model", default=None, help="Override model for Analyzer role.")
    p_run.add_argument("--optimizer-model", default=None, help="Override model for Optimizer role.")
    p_run.add_argument("--verifier-model", default=None, help="Override model for Verifier role.")
    p_run.add_argument("--reporter-model", default=None, help="Override model for Reporter role.")
    p_run.add_argument("--api-key", default=None, help="Vendor-agnostic API key for the active model(s) (never saved to disk).")
    p_run.add_argument(
        "--provider-key",
        dest="provider_keys",
        action="append",
        default=[],
        metavar="VENDOR=KEY",
        help="Per-vendor API key for mixed-model runs (e.g. --provider-key openai=sk-...). Repeatable.",
    )
    p_run.add_argument("--api-base", default=None, help="Optional API base URL for OpenAI-compatible/local custom models.")
    p_run.set_defaults(func=_cmd_run)

    # benchgate profile
    p_prof = sub.add_parser("profile", help="Run Stage 01 hotspot discovery and print ranked table.")
    p_prof.add_argument(
        "repo_pos",
        nargs="?",
        default=None,
        help="Optional target folder or source file path (overrides --repo).",
    )
    p_prof.add_argument("--repo", default="shop_metrics_demo", help="Path to target codebase.")
    p_prof.add_argument("--entrypoint", default=None, help="Optional workload entrypoint (module.py:func).")
    p_prof.add_argument("--lang", default="all", help="Language filter: all|python|c|cpp.")
    p_prof.set_defaults(func=_cmd_profile)

    # benchgate index
    p_idx = sub.add_parser("index", help="Incrementally index repository into .benchgate/memory/.")
    p_idx.add_argument(
        "repo_pos",
        nargs="?",
        default=None,
        help="Optional target folder or source file path (overrides --repo).",
    )
    p_idx.add_argument("--repo", default="shop_metrics_demo", help="Path to target codebase.")
    p_idx.set_defaults(func=_cmd_index)

    # benchgate setup
    p_setup = sub.add_parser(
        "setup",
        help="Preview Stage 00 SetupPlan for any local repository without mutating it.",
    )
    p_setup.add_argument(
        "repo_pos",
        nargs="?",
        default=None,
        help="Optional target folder or source file path (overrides --repo).",
    )
    p_setup.add_argument("--repo", default="shop_metrics_demo", help="Path to target codebase.")
    p_setup.add_argument(
        "--dry-run",
        action="store_true",
        help="Use deterministic offline fallback planner instead of live Gemini ADK.",
    )
    p_setup.add_argument("--setup-model", default=None, help="Override model for Stage 00 Setup role.")
    p_setup.add_argument("--api-key", default=None, help="Vendor-agnostic API key for the setup model (never saved to disk).")
    p_setup.add_argument(
        "--provider-key",
        dest="provider_keys",
        action="append",
        default=[],
        metavar="VENDOR=KEY",
        help="Per-vendor API key (e.g. --provider-key anthropic=sk-...). Repeatable.",
    )
    p_setup.add_argument("--api-base", default=None, help="Optional API base URL for OpenAI-compatible/local custom models.")
    p_setup.set_defaults(func=_cmd_setup)

    # benchgate models
    p_mod = sub.add_parser("models", help="Display active per-role LLM routing table.")
    p_mod.add_argument("--repo", default=None, help="Optional repo path to inspect benchgate.toml [models].")
    p_mod.set_defaults(func=_cmd_models)

    # benchgate reset-demo
    p_rst = sub.add_parser("reset-demo", help="Restore shop_metrics_demo source files from _baseline/.")
    p_rst.add_argument("--repo", default="shop_metrics_demo", help="Path to shop_metrics_demo.")
    p_rst.set_defaults(func=_cmd_reset_demo)

    # benchgate serve
    p_srv = sub.add_parser("serve", help="Launch the FastAPI live demo dashboard via uvicorn.")
    p_srv.add_argument("--host", default="0.0.0.0", help="Bind host.")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port.")
    p_srv.add_argument("--reload", action="store_true", help="Enable auto-reload.")
    p_srv.set_defaults(func=_cmd_serve)

    # benchgate install-global
    p_inst = sub.add_parser(
        "install-global",
        help="Install a global `benchgate` launcher onto PATH so it runs from any directory.",
    )
    p_inst.add_argument(
        "--bin-dir",
        default=None,
        help="Target bin directory (default: ~/.local/bin).",
    )
    p_inst.add_argument(
        "--no-shell-rc",
        action="store_true",
        help="Do not modify ~/.bashrc or ~/.zshrc when bin-dir is not on PATH.",
    )
    p_inst.set_defaults(func=_cmd_install_global)

    # benchgate uninstall-global
    p_uninst = sub.add_parser(
        "uninstall-global",
        help="Remove the global `benchgate` launcher from bin-dir.",
    )
    p_uninst.add_argument(
        "--bin-dir",
        default=None,
        help="Target bin directory (default: ~/.local/bin).",
    )
    p_uninst.set_defaults(func=_cmd_uninstall_global)

    # benchgate config
    p_cfg = sub.add_parser(
        "config",
        help="Inspect or update global BenchGate settings in ~/.config/benchgate/.env.",
    )
    p_cfg.add_argument("--show", action="store_true", help="Show active config and masked key status.")
    p_cfg.add_argument(
        "--provider",
        default="gemini",
        help="Provider name for --set-key (gemini, openai, anthropic, openrouter, groq, mistral, deepseek, xai, ollama, or custom).",
    )
    p_cfg.add_argument("--set-key", default=None, help="Save API key for --provider in ~/.config/benchgate/.env (0600 perms).")
    p_cfg.add_argument("--add-model", default=None, metavar="VENDOR/MODEL", help="Register a custom vendor model for CLI & Web UI dropdowns.")
    p_cfg.add_argument("--remove-model", default=None, metavar="VENDOR/MODEL", help="Remove a registered custom vendor model.")
    p_cfg.add_argument("--api-base", default=None, help="Optional API base URL when registering --add-model or setting BENCHGATE_API_BASE.")
    p_cfg.add_argument(
        "--set",
        dest="set_items",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Set any KEY=VALUE in ~/.config/benchgate/.env (repeatable).",
    )
    p_cfg.set_defaults(func=_cmd_config)

    # benchgate doctor
    p_doc = sub.add_parser(
        "doctor",
        help="Check Python, compilers, ASan/UBSan, cmake, perf/gprof, and API key readiness.",
    )
    p_doc.set_defaults(func=_cmd_doctor)

    return parser


def main(argv: list[str] | None = None) -> int:
    load_benchgate_env()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        return 130
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
