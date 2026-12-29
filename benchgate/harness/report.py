"""Stage 05 Diff Report writer (`report.md`, `report.html`, `session.json`)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from benchgate.models import HotspotResult, SessionReport


def _speedup_str(r: HotspotResult) -> str:
    if r.final_metrics and r.final_metrics.p99_ms > 0:
        return f"{r.baseline.p99_ms / r.final_metrics.p99_ms:.2f}x"
    return "1.00x"


def _sql_delta_str(r: HotspotResult) -> str:
    if r.baseline.sql_query_count is None:
        return "—"
    after = (
        r.final_metrics.sql_query_count
        if r.final_metrics and r.final_metrics.sql_query_count is not None
        else r.baseline.sql_query_count
    )
    return f"{r.baseline.sql_query_count} -> {after}"


def _sanitizer_badge(r: HotspotResult) -> str:
    if not r.attempts:
        return "N/A"
    last = r.attempts[-1]
    san = last.gate.sanitizer
    tool = san.tool if san else "sanitizer"
    if last.gate.sanitizer_ok:
        had_prior_fail = any(not a.gate.sanitizer_ok for a in r.attempts[:-1])
        return f"PASS ({tool}, healed)" if had_prior_fail else f"PASS ({tool})"
    return f"FAIL ({tool})"


def render_markdown_report(report: SessionReport) -> str:
    """Render a comprehensive Markdown Diff Report."""
    lines: list[str] = [
        f"# BenchGate Diff Report — `{report.run_id}`",
        "",
        f"- **Repository**: `{report.repo_path}`",
        f"- **Timestamp**: `{report.timestamp}`",
        f"- **Mode**: `{'dry-run' if report.config.dry_run else 'live-adk'}`",
        f"- **Runs / Warmup**: `{report.config.runs}` / `{report.config.warmup}`",
        "",
        "## Per-Role LLM Delegation",
        "",
        "| Role | Active Model |",
        "|---|---|",
    ]
    for role, model in report.role_models.items():
        lines.append(f"| `{role}` | `{model}` |")

    if report.executive_summary:
        lines.extend(["", "## Executive Summary", "", report.executive_summary.strip()])

    lines.extend(
        [
            "",
            "## Tail-Latency & Verification Summary",
            "",
            "| Hotspot | Lang | Status | Baseline p50/p90/p95/p99 (ms) | Patched p50/p90/p95/p99 (ms) | p99 Speedup | SQL Queries | AST Savings | Sanitizer | Retries | Decision |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for r in report.results:
        b = r.baseline
        base_str = f"{b.p50_ms:.2f} / {b.p90_ms:.2f} / {b.p95_ms:.2f} / {b.p99_ms:.2f}"
        if r.final_metrics:
            p = r.final_metrics
            patch_str = f"{p.p50_ms:.2f} / {p.p90_ms:.2f} / {p.p95_ms:.2f} / {p.p99_ms:.2f}"
        else:
            patch_str = "—"
        status = "PASS" if r.accepted else "FAIL"
        lines.append(
            f"| `{r.spec.name}` | `{r.spec.language}` | **{status}** | {base_str} | {patch_str} | "
            f"**{_speedup_str(r)}** | {_sql_delta_str(r)} | {r.slice_info.token_savings_pct:.1f}% | "
            f"{_sanitizer_badge(r)} | {len(r.attempts)} | `{r.user_decision}` |"
        )

    lines.extend(["", "## Hotspot Audit Log & Unified Diffs"])
    for r in report.results:
        lines.extend(
            [
                "",
                f"### `{r.spec.name}` (`{r.spec.file_path}`, `{r.spec.language}`)",
                f"- **Skills Used**: {', '.join(f'`{s}`' for s in r.skills_used) or 'none'}",
                f"- **AST Slice Savings**: {r.slice_info.token_savings_pct:.1f}% ({r.slice_info.slice_chars} / {r.slice_info.full_file_chars} chars)",
                "",
                "#### Attempt Audit Log",
            ]
        )
        for a in r.attempts:
            verdict = "PASS" if a.gate.passed else "REJECTED"
            reasons = "; ".join(a.gate.failure_reasons) if a.gate.failure_reasons else "All gates passed"
            syms = ", ".join(a.symbols_fetched) if a.symbols_fetched else "none"
            lines.append(
                f"- **Attempt {a.attempt}** (`{a.model_used}`) — **{verdict}** "
                f"| `get_symbol`: `{syms}` | edge_cases={a.gate.edge_cases_run} | {reasons}"
            )
            if a.gate.sanitizer and a.gate.sanitizer.findings:
                for finding in a.gate.sanitizer.findings[:5]:
                    lines.append(f"  - Sanitizer (`{a.gate.sanitizer.tool}`): `{finding}`")

        if r.final_diff:
            lines.extend(
                [
                    "",
                    "#### Unified Diff",
                    "```diff",
                    r.final_diff.strip(),
                    "```",
                ]
            )

    lines.append("")
    return "\n".join(lines)


def render_html_report(report: SessionReport) -> str:
    """Render a self-contained dark-mode HTML Diff Report."""
    role_badges = "".join(
        f'<span class="badge"><strong>{html.escape(role)}</strong>: {html.escape(model)}</span>'
        for role, model in report.role_models.items()
    )

    rows_html: list[str] = []
    details_html: list[str] = []
    for r in report.results:
        b = r.baseline
        p = r.final_metrics
        status_cls = "pass" if r.accepted else "fail"
        status_txt = "PASS" if r.accepted else "FAIL"
        p_str = (
            f"{p.p50_ms:.2f} / {p.p90_ms:.2f} / {p.p95_ms:.2f} / <strong>{p.p99_ms:.2f}</strong>"
            if p
            else "—"
        )
        rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(r.spec.name)}</code></td>"
            f"<td><span class='lang'>{html.escape(r.spec.language)}</span></td>"
            f"<td><span class='status {status_cls}'>{status_txt}</span></td>"
            f"<td>{b.p50_ms:.2f} / {b.p90_ms:.2f} / {b.p95_ms:.2f} / <strong>{b.p99_ms:.2f}</strong></td>"
            f"<td>{p_str}</td>"
            f"<td><strong>{html.escape(_speedup_str(r))}</strong></td>"
            f"<td>{html.escape(_sql_delta_str(r))}</td>"
            f"<td>{r.slice_info.token_savings_pct:.1f}%</td>"
            f"<td>{html.escape(_sanitizer_badge(r))}</td>"
            f"<td>{len(r.attempts)}</td>"
            f"<td><code>{html.escape(r.user_decision)}</code></td>"
            f"</tr>"
        )

        attempt_items = []
        for a in r.attempts:
            acls = "pass" if a.gate.passed else "fail"
            alabel = "PASS" if a.gate.passed else "REJECTED"
            reasons = html.escape(
                "; ".join(a.gate.failure_reasons) if a.gate.failure_reasons else "All gates passed"
            )
            syms = html.escape(", ".join(a.symbols_fetched) if a.symbols_fetched else "none")
            attempt_items.append(
                f"<li><span class='status {acls}'>{alabel}</span> "
                f"<strong>Attempt {a.attempt}</strong> (<code>{html.escape(a.model_used)}</code>) "
                f"— <code>get_symbol</code>: {syms} — {reasons}</li>"
            )

        diff_block = (
            f"<pre class='diff'>{html.escape(r.final_diff.strip())}</pre>"
            if r.final_diff
            else "<p class='muted'>No accepted diff.</p>"
        )
        details_html.append(
            f"<section class='card'>"
            f"<h3><code>{html.escape(r.spec.name)}</code> "
            f"<span class='muted'>({html.escape(r.spec.file_path)})</span></h3>"
            f"<ul>{''.join(attempt_items)}</ul>"
            f"{diff_block}"
            f"</section>"
        )

    exec_html = (
        f"<section class='card'><h2>Executive Summary</h2>"
        f"<pre class='summary'>{html.escape(report.executive_summary.strip())}</pre></section>"
        if report.executive_summary
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>BenchGate Report — {html.escape(report.run_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f141b; color: #e6edf3; margin: 0; padding: 28px; line-height: 1.5; }}
  h1, h2, h3 {{ color: #ffffff; margin-top: 0; }}
  .meta {{ color: #9aa7b8; margin-bottom: 16px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 20px; }}
  .badge {{ background: #1c2430; border: 1px solid #2d3848; border-radius: 999px; padding: 4px 12px; font-size: 13px; }}
  .card {{ background: #161d27; border: 1px solid #273244; border-radius: 12px; padding: 18px; margin-bottom: 18px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 10px 8px; border-bottom: 1px solid #263142; text-align: left; }}
  th {{ color: #9aa7b8; font-weight: 600; }}
  .status {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 12px; }}
  .status.pass {{ background: rgba(20, 184, 166, 0.2); color: #2dd4bf; }}
  .status.fail {{ background: rgba(248, 113, 113, 0.2); color: #f87171; }}
  .lang {{ background: #243044; padding: 2px 7px; border-radius: 4px; font-size: 12px; }}
  pre.diff, pre.summary {{ background: #0b1017; border: 1px solid #243042; border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 12px; }}
  .muted {{ color: #8b98a9; }}
</style>
</head>
<body>
  <h1>BenchGate Diff Report — <code>{html.escape(report.run_id)}</code></h1>
  <div class="meta">Repo: <code>{html.escape(report.repo_path)}</code> · Timestamp: <code>{html.escape(report.timestamp)}</code> · Mode: <code>{'dry-run' if report.config.dry_run else 'live-adk'}</code></div>
  <div class="badges">{role_badges}</div>
  {exec_html}
  <section class="card">
    <h2>Tail-Latency &amp; Gate Results</h2>
    <table>
      <thead>
        <tr>
          <th>Hotspot</th><th>Lang</th><th>Status</th>
          <th>Baseline p50/p90/p95/p99 (ms)</th><th>Patched p50/p90/p95/p99 (ms)</th>
          <th>Speedup</th><th>SQL</th><th>AST Savings</th><th>Sanitizer</th><th>Retries</th><th>Decision</th>
        </tr>
      </thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </section>
  {''.join(details_html)}
</body>
</html>
"""


def write_session_report(
    report: SessionReport,
    base_dir: str | Path | None = None,
) -> Path:
    """Write `report.md`, `report.html`, and `session.json` under `.benchgate_runs/<run_id>/`."""
    root = Path(base_dir) if base_dir is not None else Path.cwd() / ".benchgate_runs"
    out_dir = root / report.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    report.output_dir = str(out_dir)

    md_text = render_markdown_report(report)
    html_text = render_html_report(report)

    (out_dir / "report.md").write_text(md_text, encoding="utf-8")
    (out_dir / "report.html").write_text(html_text, encoding="utf-8")
    (out_dir / "session.json").write_text(
        json.dumps(report.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return out_dir
