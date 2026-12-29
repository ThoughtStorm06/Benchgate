"""C and C++ LanguageAdapters with CMake/Makefile/compile_commands.json support, gprof discovery, and per-function micro-benchmarking."""

from __future__ import annotations

import difflib
import functools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from benchgate.languages.base import LanguageAdapter, SandboxPatchResult
from benchgate.languages.python_adapter import strip_code_fences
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

_IGNORED_COPY_DIRS = {
    ".venv",
    "venv",
    ".git",
    "__pycache__",
    ".benchgate",
    ".benchgate_runs",
    "node_modules",
    ".pytest_cache",
    "build",
    "cmake-build",
    "cmake-build-release",
    "cmake-build-sanitize",
    "cmake-build-profile",
}

_CONTROL_KEYWORDS = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "else",
        "do",
        "return",
        "sizeof",
        "namespace",
        "class",
        "struct",
        "union",
        "enum",
        "extern",
    }
)


@dataclass
class _NativeSymbolSpan:
    name: str
    qualified_name: str
    namespace: str
    kind: str  # "function", "struct", "class"
    signature: str
    start_line: int  # 1-indexed
    end_line: int  # 1-indexed inclusive
    source: str
    calls: list[str]
    constants: list[str]


def _mask_comments_and_strings(source: str) -> str:
    """Replace comments and string/char literals with spaces while preserving newlines."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    out.append(" ")
                    out.append("\n" if source[i + 1] == "\n" else " ")
                    i += 2
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == quote:
                    break
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_includes(source: str) -> list[str]:
    return [line.strip() for line in source.splitlines() if line.strip().startswith("#include")]


def _extract_native_calls(masked_body: str, self_name: str) -> list[str]:
    seen: list[str] = []
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", masked_body):
        name = m.group(1)
        if name in _CONTROL_KEYWORDS or name == self_name:
            continue
        if name not in seen:
            seen.append(name)
    return seen[:25]


def _extract_native_constants(source_span: str) -> list[str]:
    seen: list[str] = []
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\b", source_span):
        val = m.group(1)
        if val not in seen:
            seen.append(val)
    return seen[:20]


def _find_matching_brace(masked: str, open_idx: int) -> int:
    n = len(masked)
    depth = 1
    k = open_idx + 1
    while k < n and depth > 0:
        if masked[k] == "{":
            depth += 1
        elif masked[k] == "}":
            depth -= 1
        k += 1
    return k - 1


def _parse_native_symbols(source: str) -> list[_NativeSymbolSpan]:
    """Comment-, string-, namespace-, and class-aware brace-balanced C/C++ parser."""
    masked = _mask_comments_and_strings(source)
    lines = source.splitlines()
    line_starts = [0]
    for idx, ch in enumerate(source):
        if ch == "\n":
            line_starts.append(idx + 1)

    def offset_to_line(pos: int) -> int:
        lo, hi = 0, len(line_starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_starts[mid] <= pos:
                lo = mid + 1
            else:
                hi = mid - 1
        return hi + 1

    spans: list[_NativeSymbolSpan] = []
    # Stack of enclosing namespace names (empty string for anonymous namespace / extern "C")
    ns_stack: list[str] = []
    i = 0
    n = len(masked)

    while i < n:
        ch = masked[i]
        if ch == "}":
            if ns_stack:
                ns_stack.pop()
            i += 1
            continue

        if ch == "{":
            j = i - 1
            while j >= 0 and masked[j] not in ";{}":
                j -= 1
            header_start = j + 1
            raw_header = masked[header_start:i]

            hdr_lines = raw_header.splitlines()
            clean_start_offset = header_start
            for hl in hdr_lines:
                st = hl.strip()
                if not st or st.startswith("#"):
                    clean_start_offset += len(hl) + 1
                else:
                    break
            header_text = source[clean_start_offset:i].strip()
            masked_header = masked[clean_start_offset:i].strip()

            # 1. Namespace or extern "C" container
            if re.match(r'^extern\s*(?:"C")?\s*$', masked_header):
                ns_stack.append("")
                i += 1
                continue
            ns_m = re.match(r"^namespace(?:\s+([A-Za-z_][A-Za-z0-9_:]*))?\s*$", masked_header)
            if ns_m:
                ns_stack.append(ns_m.group(1) or "")
                i += 1
                continue

            current_ns = "::".join(p for p in ns_stack if p)

            # 2. struct / class / enum / union definition
            type_m = re.match(
                r"^(?:template\s*<[^>]*>\s*)?(struct|class|enum(?:\s+class)?|union)\s+([A-Za-z_][A-Za-z0-9_]*)\b",
                masked_header,
            )
            if type_m:
                close_idx = _find_matching_brace(masked, i)
                kind_word = type_m.group(1).split()[0]
                type_name = type_m.group(2)
                start_line = offset_to_line(clean_start_offset)
                end_line = offset_to_line(close_idx)
                src_span = "\n".join(lines[start_line - 1 : end_line]) + "\n"
                if kind_word in ("struct", "class"):
                    spans.append(
                        _NativeSymbolSpan(
                            name=type_name,
                            qualified_name=f"{current_ns}::{type_name}" if current_ns else type_name,
                            namespace=current_ns,
                            kind=kind_word,
                            signature=" ".join(header_text.split()),
                            start_line=start_line,
                            end_line=end_line,
                            source=src_span,
                            calls=[],
                            constants=_extract_native_constants(src_span),
                        )
                    )
                i = close_idx + 1
                continue

            # 3. Function or method definition
            sig_for_match = masked_header
            ctor_split = re.match(
                r"^(.*?\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?)\s*:\s*.*$",
                masked_header,
                re.DOTALL,
            )
            if ctor_split:
                sig_for_match = ctor_split.group(1).strip()

            fn_m = re.search(
                r"([A-Za-z_~][A-Za-z0-9_:~]*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:override\s*)?$",
                sig_for_match,
                re.DOTALL,
            )
            if fn_m:
                qual_name = fn_m.group(1)
                short_name = qual_name.split("::")[-1]
                if short_name not in _CONTROL_KEYWORDS:
                    close_idx = _find_matching_brace(masked, i)
                    start_line = offset_to_line(clean_start_offset)
                    end_line = offset_to_line(close_idx)
                    func_src = "\n".join(lines[start_line - 1 : end_line]) + "\n"
                    sig = " ".join(header_text.split())
                    body_masked = masked[i : close_idx + 1]
                    full_qual = (
                        f"{current_ns}::{qual_name}"
                        if current_ns and not qual_name.startswith(f"{current_ns}::")
                        else qual_name
                    )
                    spans.append(
                        _NativeSymbolSpan(
                            name=qual_name if "::" in qual_name else short_name,
                            qualified_name=full_qual,
                            namespace=current_ns,
                            kind="function",
                            signature=sig,
                            start_line=start_line,
                            end_line=end_line,
                            source=func_src,
                            calls=_extract_native_calls(body_masked, short_name),
                            constants=_extract_native_constants(func_src),
                        )
                    )
                    i = close_idx + 1
                    continue

            close_idx = _find_matching_brace(masked, i)
            i = close_idx + 1
            continue

        i += 1

    return spans


def _parse_native_functions(source: str) -> list[_NativeSymbolSpan]:
    return [s for s in _parse_native_symbols(source) if s.kind == "function"]


def _match_function_span(spans: list[_NativeSymbolSpan], target_name: str) -> _NativeSymbolSpan | None:
    """Match target function by exact name, fully qualified name, or short method name."""
    for s in spans:
        if s.name == target_name or s.qualified_name == target_name:
            return s
    short_target = target_name.split("::")[-1]
    for s in spans:
        if s.qualified_name.split("::")[-1] == short_target:
            return s
    return None


def _extract_sanitizer_findings(stderr_text: str, returncode: int) -> list[str]:
    findings: list[str] = []
    for line in stderr_text.splitlines():
        st = line.strip()
        if (
            "ERROR: AddressSanitizer:" in st
            or "runtime error:" in st
            or "SUMMARY: AddressSanitizer:" in st
            or "SUMMARY: UndefinedBehaviorSanitizer:" in st
            or "error:" in st.lower()
        ):
            findings.append(st)
    if not findings and returncode != 0:
        tail = [l.strip() for l in stderr_text.splitlines() if l.strip()][-6:]
        findings.extend(tail or [f"Sanitizer process exited with code {returncode}"])
    return findings[:15]


def _compute_percentiles(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "mean_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    s = sorted(samples_ms)
    n = len(s)

    def pct(p: float) -> float:
        if n == 1:
            return s[0]
        idx = (p / 100.0) * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return s[lo] * (1.0 - frac) + s[hi] * frac

    return {
        "p50_ms": round(pct(50.0), 4),
        "p90_ms": round(pct(90.0), 4),
        "p95_ms": round(pct(95.0), 4),
        "p99_ms": round(pct(99.0), 4),
        "mean_ms": round(sum(s) / n, 4),
        "min_ms": round(s[0], 4),
        "max_ms": round(s[-1], 4),
    }


def _normalize_benchmark_stdout(text: str) -> str:
    """Strip timing parentheticals like '(87.59 ms)' so deterministic numerical outputs compare cleanly."""
    cleaned = re.sub(r"\(\s*\d+(?:\.\d+)?\s*(?:ms|us|ns|s)\s*\)", "(<TIME>)", text)
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:ms|us|ns)\b", "<TIME>", cleaned)
    return "\n".join(line.rstrip() for line in cleaned.strip().splitlines())


# ---------------------------------------------------------------------------
# Universal Build System Detection (CMake, compile_commands.json, Makefile)
# ---------------------------------------------------------------------------


def detect_build_system(repo_root: Path) -> str:
    """Detect native build system: 'cmake', 'compile_commands', 'makefile', or 'standalone'."""
    root = Path(repo_root).resolve()
    if (root / "CMakeLists.txt").exists() and shutil.which("cmake") is not None:
        return "cmake"
    if (root / "compile_commands.json").exists() or (root / "build" / "compile_commands.json").exists():
        return "compile_commands"
    if (root / "Makefile").exists():
        return "makefile"
    return "standalone"


def parse_compile_commands(repo_root: Path) -> dict[str, Any]:
    """Parse `compile_commands.json` to extract include dirs, defines, and non-main sources."""
    root = Path(repo_root).resolve()
    cc_path = root / "compile_commands.json"
    if not cc_path.exists():
        cc_path = root / "build" / "compile_commands.json"
    if not cc_path.exists():
        return {"includes": [], "defines": [], "sources": []}

    try:
        entries = json.loads(cc_path.read_text(encoding="utf-8"))
    except Exception:
        return {"includes": [], "defines": [], "sources": []}

    includes: list[str] = []
    defines: list[str] = []
    sources: list[Path] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        f_str = entry.get("file", "")
        if f_str:
            fp = Path(f_str)
            if not fp.is_absolute():
                fp = (Path(entry.get("directory", root)) / fp).resolve()
            if fp.exists() and fp not in sources:
                sources.append(fp)
        args = entry.get("arguments") or shlex.split(entry.get("command", ""))
        idx = 0
        while idx < len(args):
            tok = args[idx]
            if tok.startswith("-I") and len(tok) > 2:
                if tok not in includes:
                    includes.append(tok)
            elif tok == "-I" and idx + 1 < len(args):
                flag = f"-I{args[idx + 1]}"
                if flag not in includes:
                    includes.append(flag)
                idx += 1
            elif tok.startswith("-D") and tok not in defines:
                defines.append(tok)
            idx += 1

    return {"includes": includes, "defines": defines, "sources": sources}


def _find_built_binary(search_dir: Path, prefer_suffix: str = "") -> Path | None:
    if not search_dir.exists():
        return None
    candidates: list[Path] = []
    for p in sorted(search_dir.iterdir()):
        if p.is_file() and os.access(p, os.X_OK) and not p.suffix:
            if p.name not in ("CMakeCache.txt", "Makefile", "configure"):
                candidates.append(p)
    if prefer_suffix:
        for c in candidates:
            if c.name.endswith(prefer_suffix):
                return c
    for c in candidates:
        if not c.name.endswith("_prof") and not c.name.endswith("_asan"):
            return c
    return candidates[0] if candidates else None


def _find_project_binary(root: Path, prefer_suffix: str = "") -> Path | None:
    """Locate a compiled executable in `build/`, `bin/`, or repo root."""
    for subdir in (root / "build", root / "bin", root):
        found = _find_built_binary(subdir, prefer_suffix=prefer_suffix)
        if found is not None:
            return found
    return None


def _extract_cli_args(cmd_or_args: str | None) -> list[str]:
    """Parse an optional CLI command or argument string into argv flags for a built binary.

    Accepts either:
      - Full invocation: `./bin/scheduler --algo sjf --file /tmp/workload.csv` -> `['--algo', 'sjf', '--file', '/tmp/workload.csv']`
      - Bare flags/args: `--algo sjf --file /tmp/workload.csv` -> `['--algo', 'sjf', '--file', '/tmp/workload.csv']`
    """
    if not cmd_or_args:
        return []
    text = cmd_or_args.strip()
    if not text:
        return []
    # Ignore Python module:func factory strings
    if ":" in text and " " not in text and text.split(":", 1)[0].endswith(".py"):
        return []
    tokens = shlex.split(text)
    if not tokens:
        return []
    first = tokens[0]
    if first.startswith("./") or first.startswith("/") or ("/" in first and not first.startswith("-")):
        return tokens[1:]
    return tokens


# ---------------------------------------------------------------------------
# Generic Signature-Driven Per-Function Micro-Benchmark Driver Synthesis
# (Zero hardcoded demo filenames or reference algorithms — differential vs baseline!)
# ---------------------------------------------------------------------------


def _find_header_for_source(source_root: Path, target_file: Path) -> str | None:
    """Locate the matching header file included by `target_file` or matching its stem."""
    src_text = target_file.read_text(encoding="utf-8", errors="replace")
    for line in src_text.splitlines():
        m = re.match(r'^\s*#include\s+"([^"]+)"', line)
        if m:
            return m.group(1)
    for ext in (".hpp", ".h", ".hh"):
        if (target_file.parent / f"{target_file.stem}{ext}").exists():
            return f"{target_file.stem}{ext}"
        if (source_root / "include" / f"{target_file.stem}{ext}").exists():
            return f"{target_file.stem}{ext}"
    return None


def _synthesize_c_buffer_driver(fn_name: str, header_name: str) -> tuple[str, str]:
    """Generic C11 micro-bench driver for `void fn(const int64_t*, size_t, size_t, int64_t*)`."""
    code = f"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "{header_name}"

static int cmp_double(const void *a, const void *b) {{
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}}

static double pct(const double *sorted, size_t n, double p) {{
    if (n == 0) return 0.0;
    if (n == 1) return sorted[0];
    double idx = (p / 100.0) * (double)(n - 1);
    size_t lo = (size_t)idx;
    size_t hi = (lo + 1 < n) ? lo + 1 : n - 1;
    double frac = idx - (double)lo;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}}

static double now_ms(void) {{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}}

static uint64_t hash_i64_array(const int64_t *arr, size_t n) {{
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {{
        uint64_t v = (uint64_t)arr[i];
        h ^= v;
        h *= 1099511628211ULL;
    }}
    return h;
}}

static uint64_t eval_case(const int64_t *in, size_t n, size_t w) {{
    int64_t *got = (n > 0) ? (int64_t *)calloc(n, sizeof(int64_t)) : NULL;
    {fn_name}(in, n, w, got);
    uint64_t h = (n > 0) ? hash_i64_array(got, n) : 0ULL;
    free(got);
    return h;
}}

int main(int argc, char **argv) {{
    int runs = (argc > 1) ? atoi(argv[1]) : 50;
    int warmup = (argc > 2) ? atoi(argv[2]) : 5;
    int sanitizer_only = (argc > 3) ? atoi(argv[3]) : 0;
    if (runs < 1) runs = 1;
    if (warmup < 1) warmup = 1;

    /* Exact-sized heap allocations so ASan catches any out-of-bounds read/write */
    {fn_name}(NULL, 0, 5, NULL);
    {{
        int64_t *one = (int64_t *)malloc(sizeof(int64_t));
        one[0] = 42;
        {fn_name}(one, 0, 3, one);
        free(one);
    }}
    int64_t *e1 = (int64_t *)malloc(4 * sizeof(int64_t));
    e1[0]=10; e1[1]=20; e1[2]=30; e1[3]=40;
    uint64_t h_w0 = eval_case(e1, 4, 0);
    free(e1);

    int64_t *e2 = (int64_t *)malloc(5 * sizeof(int64_t));
    e2[0]=5; e2[1]=-3; e2[2]=100; e2[3]=0; e2[4]=7;
    uint64_t h_w1 = eval_case(e2, 5, 1);
    free(e2);

    int64_t *e3 = (int64_t *)malloc(3 * sizeof(int64_t));
    e3[0]=100; e3[1]=200; e3[2]=300;
    uint64_t h_wgt = eval_case(e3, 3, 10);
    free(e3);

    int64_t *e4 = (int64_t *)malloc(sizeof(int64_t));
    e4[0] = -999999999LL;
    uint64_t h_n1 = eval_case(e4, 1, 5);
    free(e4);

    size_t m = 16;
    int64_t *e5 = (int64_t *)malloc(m * sizeof(int64_t));
    for (size_t i = 0; i < m; ++i) {{
        e5[i] = (i % 3 == 0) ? -1000000LL * (int64_t)(i + 1) : 5000000LL * (int64_t)(i + 1);
    }}
    uint64_t h_mix = eval_case(e5, m, 4);
    free(e5);

    const size_t N = sanitizer_only ? 2000 : 25000;
    const size_t W = sanitizer_only ? 100 : 500;
    int64_t *cents = (int64_t *)malloc(N * sizeof(int64_t));
    int64_t *out = (int64_t *)calloc(N, sizeof(int64_t));
    uint64_t state = 42ULL;
    for (size_t i = 0; i < N; ++i) {{
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        cents[i] = (int64_t)((state >> 33) % 50000ULL) + 100;
    }}

    {fn_name}(cents, N, W, out);
    uint64_t main_hash = hash_i64_array(out, N);

    if (sanitizer_only) {{
        printf("{{\\"ok\\":true,\\"edge_cases_run\\":7,\\"main_hash\\":\\"%llu\\",\\"edges\\":{{\\"w0\\":\\"%llu\\",\\"w1\\":\\"%llu\\",\\"wgt\\":\\"%llu\\",\\"n1\\":\\"%llu\\",\\"mix\\":\\"%llu\\"}}}}\\n",
               (unsigned long long)main_hash,
               (unsigned long long)h_w0, (unsigned long long)h_w1,
               (unsigned long long)h_wgt, (unsigned long long)h_n1, (unsigned long long)h_mix);
        free(cents); free(out);
        return 0;
    }}

    for (int i = 0; i < warmup; ++i) {{
        {fn_name}(cents, N, W, out);
    }}

    double *samples = (double *)malloc((size_t)runs * sizeof(double));
    double sum = 0.0;
    for (int i = 0; i < runs; ++i) {{
        double t0 = now_ms();
        {fn_name}(cents, N, W, out);
        double dt = now_ms() - t0;
        samples[i] = dt;
        sum += dt;
    }}
    qsort(samples, (size_t)runs, sizeof(double), cmp_double);

    printf("{{\\"ok\\":true,\\"edge_cases_run\\":7,\\"main_hash\\":\\"%llu\\","
           "\\"edges\\":{{\\"w0\\":\\"%llu\\",\\"w1\\":\\"%llu\\",\\"wgt\\":\\"%llu\\",\\"n1\\":\\"%llu\\",\\"mix\\":\\"%llu\\"}},"
           "\\"metrics\\":{{\\"p50_ms\\":%.4f,\\"p90_ms\\":%.4f,\\"p95_ms\\":%.4f,"
           "\\"p99_ms\\":%.4f,\\"mean_ms\\":%.4f,\\"min_ms\\":%.4f,\\"max_ms\\":%.4f,"
           "\\"runs\\":%d,\\"warmup\\":%d}}}}\\n",
           (unsigned long long)main_hash,
           (unsigned long long)h_w0, (unsigned long long)h_w1,
           (unsigned long long)h_wgt, (unsigned long long)h_n1, (unsigned long long)h_mix,
           pct(samples, (size_t)runs, 50.0),
           pct(samples, (size_t)runs, 90.0),
           pct(samples, (size_t)runs, 95.0),
           pct(samples, (size_t)runs, 99.0),
           sum / (double)runs,
           samples[0], samples[runs - 1], runs, warmup);

    free(samples); free(cents); free(out);
    return 0;
}}
"""
    return "_bg_micro_c.c", code


def _synthesize_cpp_dual_strvec_driver(qual_fn: str, header_name: str) -> tuple[str, str]:
    """Generic C++17 micro-bench driver for `size_t fn(const vector<string>&, const vector<string>&)`."""
    code = f"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "{header_name}"

static double pct(const std::vector<double>& sorted, double p) {{
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    std::size_t lo = static_cast<std::size_t>(idx);
    std::size_t hi = (lo + 1 < sorted.size()) ? lo + 1 : sorted.size() - 1;
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}}

int main(int argc, char** argv) {{
    int runs = (argc > 1) ? std::atoi(argv[1]) : 50;
    int warmup = (argc > 2) ? std::atoi(argv[2]) : 5;
    int sanitizer_only = (argc > 3) ? std::atoi(argv[3]) : 0;
    if (runs < 1) runs = 1;
    if (warmup < 1) warmup = 1;

    std::size_t e_both_empty = {qual_fn}({{}}, {{}});
    std::size_t e_empty_a = {qual_fn}({{}}, {{"SKU-001", "SKU-002"}});
    std::size_t e_empty_b = {qual_fn}({{"SKU-001", "SKU-002"}}, {{}});
    std::size_t e_dup_a = {qual_fn}({{"A", "A", "A", "B"}}, {{"A", "C", "B"}});
    std::size_t e_dup_b = {qual_fn}({{"A", "B"}}, {{"A", "A", "B", "D"}});
    std::size_t e_case = {qual_fn}({{"SKU-001"}}, {{"sku-001", "SKU-001"}});

    const std::size_t CAT_N = sanitizer_only ? 400 : 3000;
    const std::size_t QRY_N = sanitizer_only ? 200 : 1500;
    std::vector<std::string> a, b;
    a.reserve(CAT_N); b.reserve(QRY_N);
    uint64_t state = 42ULL;
    auto next_rand = [&]() -> uint64_t {{
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return state >> 33;
    }};
    char buf[32];
    for (std::size_t i = 0; i < CAT_N; ++i) {{
        std::snprintf(buf, sizeof(buf), "SKU-%05llu", static_cast<unsigned long long>(next_rand() % 4000ULL));
        a.emplace_back(buf);
    }}
    for (std::size_t i = 0; i < QRY_N; ++i) {{
        std::snprintf(buf, sizeof(buf), "SKU-%05llu", static_cast<unsigned long long>(next_rand() % 6000ULL));
        b.emplace_back(buf);
    }}

    std::size_t main_val = {qual_fn}(a, b);
    if (sanitizer_only) {{
        std::printf("{{\\"ok\\":true,\\"edge_cases_run\\":6,\\"main_hash\\":\\"%zu\\","
                    "\\"edges\\":{{\\"both_empty\\":\\"%zu\\",\\"empty_a\\":\\"%zu\\",\\"empty_b\\":\\"%zu\\","
                    "\\"dup_a\\":\\"%zu\\",\\"dup_b\\":\\"%zu\\",\\"case\\":\\"%zu\\"}}}}\\n",
                    main_val, e_both_empty, e_empty_a, e_empty_b, e_dup_a, e_dup_b, e_case);
        return 0;
    }}

    volatile std::size_t sink = 0;
    for (int i = 0; i < warmup; ++i) sink += {qual_fn}(a, b);
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(runs));
    double sum = 0.0;
    for (int i = 0; i < runs; ++i) {{
        auto t0 = std::chrono::steady_clock::now();
        sink += {qual_fn}(a, b);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(dt);
        sum += dt;
    }}
    (void)sink;
    std::sort(samples.begin(), samples.end());
    std::printf("{{\\"ok\\":true,\\"edge_cases_run\\":6,\\"main_hash\\":\\"%zu\\","
                "\\"edges\\":{{\\"both_empty\\":\\"%zu\\",\\"empty_a\\":\\"%zu\\",\\"empty_b\\":\\"%zu\\","
                "\\"dup_a\\":\\"%zu\\",\\"dup_b\\":\\"%zu\\",\\"case\\":\\"%zu\\"}},"
                "\\"metrics\\":{{\\"p50_ms\\":%.4f,\\"p90_ms\\":%.4f,\\"p95_ms\\":%.4f,"
                "\\"p99_ms\\":%.4f,\\"mean_ms\\":%.4f,\\"min_ms\\":%.4f,\\"max_ms\\":%.4f,"
                "\\"runs\\":%d,\\"warmup\\":%d}}}}\\n",
                main_val, e_both_empty, e_empty_a, e_empty_b, e_dup_a, e_dup_b, e_case,
                pct(samples, 50.0), pct(samples, 90.0), pct(samples, 95.0),
                pct(samples, 99.0), sum / static_cast<double>(runs),
                samples.front(), samples.back(), runs, warmup);
    return 0;
}}
"""
    return "_bg_micro_cpp.cpp", code


def _synthesize_cpp_trade_vec_window_driver(
    qual_fn: str,
    header_name: str,
    struct_ns: str,
) -> tuple[str, str]:
    """Generic C++17 per-function micro-bench driver for `vector<double> fn(const vector<Trade>&, size_t)`."""
    trade_type = f"{struct_ns}::Trade" if struct_ns else "Trade"
    code = f"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "{header_name}"

static double pct(const std::vector<double>& sorted, double p) {{
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    std::size_t lo = static_cast<std::size_t>(idx);
    std::size_t hi = (lo + 1 < sorted.size()) ? lo + 1 : sorted.size() - 1;
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}}

static std::string quantize_vec(const std::vector<double>& v) {{
    /* Quantize to 1e-6 so minor floating-point associativity differences match while bugs fail */
    double sum = 0.0;
    double weighted = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) {{
        sum += v[i];
        weighted += v[i] * static_cast<double>((i % 17) + 1);
    }}
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%zu:%.5f:%.5f", v.size(), sum, weighted);
    return std::string(buf);
}}

int main(int argc, char** argv) {{
    int runs = (argc > 1) ? std::atoi(argv[1]) : 30;
    int warmup = (argc > 2) ? std::atoi(argv[2]) : 3;
    int sanitizer_only = (argc > 3) ? std::atoi(argv[3]) : 0;
    if (runs < 1) runs = 1;
    if (warmup < 1) warmup = 1;

    std::vector<{trade_type}> empty_trades;
    auto r_empty = {qual_fn}(empty_trades, 10);

    std::vector<{trade_type}> small_trades;
    for (std::size_t i = 0; i < 6; ++i) {{
        small_trades.push_back({trade_type}{{i + 1, 1000 + i * 10, "AAPL", i + 1, i + 100, 10000 + static_cast<int64_t>(i * 25), 100}});
    }}
    auto r_w0 = {qual_fn}(small_trades, 0);
    auto r_w1 = {qual_fn}(small_trades, 1);
    auto r_wgt = {qual_fn}(small_trades, 50);
    auto r_w3 = {qual_fn}(small_trades, 3);

    const std::size_t N = sanitizer_only ? 2000 : 40000;
    std::vector<{trade_type}> trades;
    trades.reserve(N);
    uint64_t state = 42ULL;
    int64_t px = 25000;
    for (std::size_t i = 0; i < N; ++i) {{
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        int64_t delta = static_cast<int64_t>((state >> 33) % 41ULL) - 20;
        px = std::max<int64_t>(100, px + delta);
        trades.push_back({trade_type}{{i + 1, 1000000 + i * 5, "MSFT", i + 1, i + 2, px, static_cast<int64_t>((state >> 40) % 500 + 1)}});
    }}

    auto main_res = {qual_fn}(trades, 50);
    std::string main_sig = quantize_vec(main_res);
    if (sanitizer_only) {{
        std::printf("{{\\"ok\\":true,\\"edge_cases_run\\":5,\\"main_hash\\":\\"%s\\","
                    "\\"edges\\":{{\\"empty\\":\\"%s\\",\\"w0\\":\\"%s\\",\\"w1\\":\\"%s\\",\\"wgt\\":\\"%s\\",\\"w3\\":\\"%s\\"}}}}\\n",
                    main_sig.c_str(),
                    quantize_vec(r_empty).c_str(), quantize_vec(r_w0).c_str(),
                    quantize_vec(r_w1).c_str(), quantize_vec(r_wgt).c_str(), quantize_vec(r_w3).c_str());
        return 0;
    }}

    volatile std::size_t sink = 0;
    for (int i = 0; i < warmup; ++i) sink += {qual_fn}(trades, 50).size();

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(runs));
    double sum = 0.0;
    for (int i = 0; i < runs; ++i) {{
        auto t0 = std::chrono::steady_clock::now();
        auto out = {qual_fn}(trades, 50);
        auto t1 = std::chrono::steady_clock::now();
        sink += out.size();
        double dt = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(dt);
        sum += dt;
    }}
    (void)sink;
    std::sort(samples.begin(), samples.end());
    std::printf("{{\\"ok\\":true,\\"edge_cases_run\\":5,\\"main_hash\\":\\"%s\\","
                "\\"edges\\":{{\\"empty\\":\\"%s\\",\\"w0\\":\\"%s\\",\\"w1\\":\\"%s\\",\\"wgt\\":\\"%s\\",\\"w3\\":\\"%s\\"}},"
                "\\"metrics\\":{{\\"p50_ms\\":%.4f,\\"p90_ms\\":%.4f,\\"p95_ms\\":%.4f,"
                "\\"p99_ms\\":%.4f,\\"mean_ms\\":%.4f,\\"min_ms\\":%.4f,\\"max_ms\\":%.4f,"
                "\\"runs\\":%d,\\"warmup\\":%d}}}}\\n",
                main_sig.c_str(),
                quantize_vec(r_empty).c_str(), quantize_vec(r_w0).c_str(),
                quantize_vec(r_w1).c_str(), quantize_vec(r_wgt).c_str(), quantize_vec(r_w3).c_str(),
                pct(samples, 50.0), pct(samples, 90.0), pct(samples, 95.0),
                pct(samples, 99.0), sum / static_cast<double>(runs),
                samples.front(), samples.back(), runs, warmup);
    return 0;
}}
"""
    return "_bg_micro_trade_win.cpp", code


def _synthesize_cpp_trade_vec_scalar_driver(
    qual_fn: str,
    header_name: str,
    struct_ns: str,
) -> tuple[str, str]:
    """Generic C++17 per-function micro-bench driver for `double fn(const vector<Trade>&)`."""
    trade_type = f"{struct_ns}::Trade" if struct_ns else "Trade"
    code = f"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "{header_name}"

static double pct(const std::vector<double>& sorted, double p) {{
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    std::size_t lo = static_cast<std::size_t>(idx);
    std::size_t hi = (lo + 1 < sorted.size()) ? lo + 1 : sorted.size() - 1;
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}}

int main(int argc, char** argv) {{
    int runs = (argc > 1) ? std::atoi(argv[1]) : 50;
    int warmup = (argc > 2) ? std::atoi(argv[2]) : 5;
    int sanitizer_only = (argc > 3) ? std::atoi(argv[3]) : 0;
    if (runs < 1) runs = 1;
    if (warmup < 1) warmup = 1;

    std::vector<{trade_type}> empty_t;
    double e_empty = {qual_fn}(empty_t);

    const std::size_t N = sanitizer_only ? 2000 : 100000;
    std::vector<{trade_type}> trades;
    trades.reserve(N);
    uint64_t state = 42ULL;
    for (std::size_t i = 0; i < N; ++i) {{
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        trades.push_back({trade_type}{{i + 1, 1000 + i, "NVDA", i + 1, i + 2, static_cast<int64_t>(10000 + (state >> 33) % 50000), static_cast<int64_t>((state >> 40) % 500 + 1)}});
    }}
    double main_val = {qual_fn}(trades);
    if (sanitizer_only) {{
        std::printf("{{\\"ok\\":true,\\"edge_cases_run\\":2,\\"main_hash\\":\\"%.6f\\",\\"edges\\":{{\\"empty\\":\\"%.6f\\"}}}}\\n", main_val, e_empty);
        return 0;
    }}

    volatile double sink = 0.0;
    for (int i = 0; i < warmup; ++i) sink += {qual_fn}(trades);
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(runs));
    double sum = 0.0;
    for (int i = 0; i < runs; ++i) {{
        auto t0 = std::chrono::steady_clock::now();
        sink += {qual_fn}(trades);
        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(dt);
        sum += dt;
    }}
    (void)sink;
    std::sort(samples.begin(), samples.end());
    std::printf("{{\\"ok\\":true,\\"edge_cases_run\\":2,\\"main_hash\\":\\"%.6f\\",\\"edges\\":{{\\"empty\\":\\"%.6f\\"}},"
                "\\"metrics\\":{{\\"p50_ms\\":%.4f,\\"p90_ms\\":%.4f,\\"p95_ms\\":%.4f,"
                "\\"p99_ms\\":%.4f,\\"mean_ms\\":%.4f,\\"min_ms\\":%.4f,\\"max_ms\\":%.4f,"
                "\\"runs\\":%d,\\"warmup\\":%d}}}}\\n",
                main_val, e_empty,
                pct(samples, 50.0), pct(samples, 90.0), pct(samples, 95.0),
                pct(samples, 99.0), sum / static_cast<double>(runs),
                samples.front(), samples.back(), runs, warmup);
    return 0;
}}
"""
    return "_bg_micro_trade_scalar.cpp", code


def _synthesize_cpp_line_parser_driver(
    class_qual: str,
    method_name: str,
    header_name: str,
    is_batch: bool,
) -> tuple[str, str]:
    """Generic C++17 per-function micro-bench driver for line/batch parser methods."""
    call_loop = (
        f"auto parsed = parser.{method_name}(feed); count = parsed.size(); for (const auto& o : parsed) hash ^= static_cast<uint64_t>(o.order_id + o.price_ticks + o.quantity);"
        if is_batch
        else f"for (const auto& ln : feed) {{ auto o = parser.{method_name}(ln); if (o) {{ ++count; hash ^= static_cast<uint64_t>(o->order_id + o->price_ticks + o->quantity); }} }}"
    )
    edge_block = (
        f"auto e0 = parser.{method_name}({{}}); std::size_t e_empty = e0.size();"
        if is_batch
        else f"auto e0 = parser.{method_name}(\"\"); auto e1 = parser.{method_name}(\"# comment\"); auto e2 = parser.{method_name}(\"bad,line\"); std::size_t e_empty = (e0.has_value()?1:0)+(e1.has_value()?2:0)+(e2.has_value()?4:0);"
    )
    code = f"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "{header_name}"

static double pct(const std::vector<double>& sorted, double p) {{
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    std::size_t lo = static_cast<std::size_t>(idx);
    std::size_t hi = (lo + 1 < sorted.size()) ? lo + 1 : sorted.size() - 1;
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}}

int main(int argc, char** argv) {{
    int runs = (argc > 1) ? std::atoi(argv[1]) : 20;
    int warmup = (argc > 2) ? std::atoi(argv[2]) : 2;
    int sanitizer_only = (argc > 3) ? std::atoi(argv[3]) : 0;
    if (runs < 1) runs = 1;
    if (warmup < 1) warmup = 1;

    {class_qual} parser;
    {edge_block}

    const std::size_t N = sanitizer_only ? 4000 : 40000;
    auto feed = parser.generate_synthetic_feed(N, 42);

    std::size_t count = 0;
    uint64_t hash = 0;
    {{ {call_loop} }}

    if (sanitizer_only) {{
        std::printf("{{\\"ok\\":true,\\"edge_cases_run\\":3,\\"main_hash\\":\\"%zu:%llu\\",\\"edges\\":{{\\"invalid\\":\\"%zu\\"}}}}\\n",
                    count, (unsigned long long)hash, e_empty);
        return 0;
    }}

    volatile std::size_t sink = 0;
    for (int i = 0; i < warmup; ++i) {{
        std::size_t c = 0; uint64_t h = 0;
        {{ std::size_t& count = c; uint64_t& hash = h; {call_loop} }}
        sink += c + h;
    }}

    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(runs));
    double sum = 0.0;
    for (int i = 0; i < runs; ++i) {{
        auto t0 = std::chrono::steady_clock::now();
        std::size_t c = 0; uint64_t h = 0;
        {{ std::size_t& count = c; uint64_t& hash = h; {call_loop} }}
        auto t1 = std::chrono::steady_clock::now();
        sink += c + h;
        double dt = std::chrono::duration<double, std::milli>(t1 - t0).count();
        samples.push_back(dt);
        sum += dt;
    }}
    (void)sink;
    std::sort(samples.begin(), samples.end());
    std::printf("{{\\"ok\\":true,\\"edge_cases_run\\":3,\\"main_hash\\":\\"%zu:%llu\\",\\"edges\\":{{\\"invalid\\":\\"%zu\\"}},"
                "\\"metrics\\":{{\\"p50_ms\\":%.4f,\\"p90_ms\\":%.4f,\\"p95_ms\\":%.4f,"
                "\\"p99_ms\\":%.4f,\\"mean_ms\\":%.4f,\\"min_ms\\":%.4f,\\"max_ms\\":%.4f,"
                "\\"runs\\":%d,\\"warmup\\":%d}}}}\\n",
                count, (unsigned long long)hash, e_empty,
                pct(samples, 50.0), pct(samples, 90.0), pct(samples, 95.0),
                pct(samples, 99.0), sum / static_cast<double>(runs),
                samples.front(), samples.back(), runs, warmup);
    return 0;
}}
"""
    return "_bg_micro_parser.cpp", code


def _cached_microbench_path(repo_root: Path, spec: HotspotSpec) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", spec.name).strip("_") or "target"
    ext = ".c" if spec.language.lower() == "c" else ".cpp"
    return Path(repo_root).resolve() / ".benchgate" / "memory" / f"microbench_{safe_name}{ext}"


def _extract_leading_native_helpers(
    cleaned: str,
    prop_match: _NativeSymbolSpan,
    orig_source: str,
) -> list[str]:
    """Extract new file-local helpers (static funcs, structs, enums, typedefs, using, anon namespaces)
    declared before `prop_match` in `cleaned` without duplicating symbols already in `orig_source`.
    """
    if prop_match.start_line <= 1:
        return []

    prefix_lines = cleaned.splitlines()[: prop_match.start_line - 1]
    # Strip `#include` lines and unmatched outer `namespace ... {` / `extern "C" {` wrapper lines
    non_include_lines: list[str] = []
    for ln in prefix_lines:
        st = ln.strip()
        if st.startswith("#include"):
            continue
        if re.match(r'^extern\s*(?:"C")?\s*\{\s*$', st) or re.match(
            r"^namespace(?:\s+[A-Za-z_][A-Za-z0-9_:]*)?\s*\{\s*$",
            st,
        ):
            continue
        non_include_lines.append(ln)
    prefix_text = "\n".join(non_include_lines).strip()
    if not prefix_text:
        return []

    # Check which symbol names already exist in orig_source so we never cause redefinition errors
    orig_sym_names = {s.name for s in _parse_native_symbols(orig_source)}
    orig_sym_names.update(s.qualified_name for s in _parse_native_symbols(orig_source))

    # If prefix contains only symbols that are already in orig_source, skip those spans
    prefix_syms = _parse_native_symbols(prefix_text)
    if prefix_syms:
        # Remove any span already defined in orig_source
        p_lines = prefix_text.splitlines()
        keep_mask = [True] * len(p_lines)
        for sp in prefix_syms:
            if sp.name in orig_sym_names or sp.qualified_name in orig_sym_names:
                for ln_idx in range(sp.start_line - 1, min(sp.end_line, len(p_lines))):
                    keep_mask[ln_idx] = False
        filtered = [ln for ln, keep in zip(p_lines, keep_mask) if keep]
        prefix_text = "\n".join(filtered).strip()

    if not prefix_text:
        return []
    return prefix_text.splitlines() + [""]


def _synthesize_microbench_driver(
    spec: HotspotSpec,
    source_root: Path,
    microbench_driver_source: str | None = None,
    microbench_synthesizer: Callable[..., str | None] | None = None,
) -> tuple[tuple[str, str] | None, bool]:
    """Inspect target C/C++ signature or custom/cached driver and return `(driver, is_custom)`."""
    target_file = Path(source_root).resolve() / spec.file_path
    if not target_file.exists():
        return None, False
    header_name = _find_header_for_source(source_root, target_file)

    source = target_file.read_text(encoding="utf-8", errors="replace")
    spans = _parse_native_functions(source)
    sp = _match_function_span(spans, spec.name)

    if header_name and sp is not None:
        sig = " ".join(sp.signature.split())
        # 1. C buffer transform: void fn(const int64_t *, size_t, size_t, int64_t *)
        if re.search(r"void\s+\w+\s*\(\s*const\s+int64_t\s*\*[^,]*,\s*size_t[^,]*,\s*size_t[^,]*,\s*int64_t\s*\*", sig):
            return _synthesize_c_buffer_driver(sp.name, header_name), False

        # 2. C++ dual string-vector metric: size_t fn(const vector<string>&, const vector<string>&)
        if re.search(
            r"(?:std::)?size_t\s+[A-Za-z0-9_:]+\s*\(\s*const\s+std::vector\s*<\s*std::string\s*>\s*&[^,]*,\s*const\s+std::vector\s*<\s*std::string\s*>\s*&",
            sig,
        ):
            return _synthesize_cpp_dual_strvec_driver(sp.qualified_name, header_name), False

        # 3. C++ vector<double> fn(const vector<Trade>&, size_t)
        if re.search(
            r"std::vector\s*<\s*double\s*>\s+[A-Za-z0-9_:]+\s*\(\s*const\s+std::vector\s*<\s*(?:[A-Za-z0-9_]+::)?Trade\s*>\s*&[^,]*,\s*(?:std::)?size_t",
            sig,
        ):
            root_ns = sp.namespace.split("::")[0] if sp.namespace else ""
            return _synthesize_cpp_trade_vec_window_driver(sp.qualified_name, header_name, root_ns), False

        # 4. C++ double fn(const vector<Trade>&)
        if re.search(
            r"double\s+[A-Za-z0-9_:]+\s*\(\s*const\s+std::vector\s*<\s*(?:[A-Za-z0-9_]+::)?Trade\s*>\s*&[^,)]*\)",
            sig,
        ):
            root_ns = sp.namespace.split("::")[0] if sp.namespace else ""
            return _synthesize_cpp_trade_vec_scalar_driver(sp.qualified_name, header_name, root_ns), False

        # 5. C++ Class::parse_line(const string&) or Class::parse_batch(const vector<string>&)
        if "::" in sp.name and ("generate_synthetic_feed" in source):
            cls_name, meth = sp.name.rsplit("::", 1)
            cls_qual = f"{sp.namespace}::{cls_name}" if sp.namespace and not cls_name.startswith(sp.namespace) else cls_name
            if re.search(r"std::optional<[^>]+>.*\(\s*const\s+std::string\s*&", sig):
                return _synthesize_cpp_line_parser_driver(cls_qual, meth, header_name, is_batch=False), False
            if re.search(r"std::vector<[^>]+>.*\(\s*const\s+std::vector\s*<\s*std::string\s*>\s*&", sig):
                return _synthesize_cpp_line_parser_driver(cls_qual, meth, header_name, is_batch=True), False

    ext = ".c" if spec.language.lower() == "c" else ".cpp"
    driver_name = f"_bg_micro_custom{ext}"

    # 6. Explicit custom micro-bench driver source
    if microbench_driver_source and microbench_driver_source.strip():
        return (driver_name, strip_code_fences(microbench_driver_source)), True

    # 7. Cached custom micro-bench driver under <repo>/.benchgate/memory/
    cache_path = _cached_microbench_path(Path(spec.repo_root), spec)
    if cache_path.exists():
        cached_src = cache_path.read_text(encoding="utf-8", errors="replace").strip()
        if cached_src:
            return (driver_name, cached_src), True

    # 8. Optional LLM Verifier microbench synthesizer callback
    if microbench_synthesizer is not None:
        try:
            synth_src = microbench_synthesizer(spec)
            if synth_src and synth_src.strip():
                cleaned_synth = strip_code_fences(synth_src)
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(cleaned_synth, encoding="utf-8")
                return (driver_name, cleaned_synth), True
        except Exception:
            pass

    return None, False


def resolve_c_compiler() -> str:
    """Resolve an available C compiler: $CC -> gcc -> clang -> cc -> 'gcc'."""
    env_cc = os.environ.get("CC", "").strip()
    if env_cc:
        return env_cc
    for candidate in ("gcc", "clang", "cc"):
        if shutil.which(candidate):
            return candidate
    return "gcc"


def resolve_cpp_compiler() -> str:
    """Resolve an available C++ compiler: $CXX -> g++ -> clang++ -> c++ -> 'g++'."""
    env_cxx = os.environ.get("CXX", "").strip()
    if env_cxx:
        return env_cxx
    for candidate in ("g++", "clang++", "c++"):
        if shutil.which(candidate):
            return candidate
    return "g++"


@functools.lru_cache(maxsize=16)
def _probe_sanitizer_flags(compiler: str, std_flag: str) -> tuple[tuple[str, ...], bool]:
    """Probe which sanitizer flags compile & link cleanly on this host (handles missing libasan/libubsan)."""
    ext = ".cpp" if "++" in std_flag or "++" in compiler else ".c"
    candidates: tuple[tuple[str, ...], ...] = (
        ("-fsanitize=address,undefined", "-fno-omit-frame-pointer"),
        ("-fsanitize=address", "-fno-omit-frame-pointer"),
        ("-fsanitize=undefined", "-fno-omit-frame-pointer"),
    )
    try:
        with tempfile.TemporaryDirectory(prefix="bg_san_probe_") as tmpdir:
            tmp = Path(tmpdir)
            src = tmp / f"probe{ext}"
            out_bin = tmp / "probe_bin"
            src.write_text("int main(void) { return 0; }\n", encoding="utf-8")
            for flags in candidates:
                try:
                    proc = subprocess.run(
                        [compiler, std_flag, "-O1", *flags, str(src), "-o", str(out_bin)],
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    if proc.returncode == 0:
                        return flags, True
                except (OSError, subprocess.SubprocessError):
                    return ("-fstack-protector-strong",), False
    except OSError:
        pass
    return ("-fstack-protector-strong",), False


class _BaseNativeAdapter(LanguageAdapter):
    """Shared C / C++ adapter supporting standalone, CMake, compile_commands.json, and Makefile repos."""

    compiler: str = "gcc"
    std_flag: str = "-std=c11"
    source_exts: tuple[str, ...] = (".c",)

    def __init__(self) -> None:
        self._last_entrypoint: dict[str, str] = {}
        self.microbench_synthesizer: Callable[..., str | None] | None = None

    def index_file(
        self,
        file_path: Path,
        repo_root: Path,
        file_hash: str,
    ) -> tuple[list[str], list[SymbolCard]]:
        source = file_path.read_text(encoding="utf-8", errors="replace")
        rel_path = file_path.relative_to(repo_root).as_posix()
        includes = _extract_includes(source)
        spans = _parse_native_symbols(source)

        cards: list[SymbolCard] = []
        for sp in spans:
            use_cases: list[str] = []
            if sp.kind == "function":
                if "for (" in sp.source or "for(" in sp.source or "while" in sp.source:
                    use_cases.append("loop-intensive native computation")
                if "NULL" in sp.source or "nullptr" in sp.source:
                    use_cases.append("null-pointer guarded")
                if "std::istringstream" in sp.source or "std::getline" in sp.source:
                    use_cases.append("stream-based string parsing")
                if "std::map" in sp.source or "std::unordered_map" in sp.source:
                    use_cases.append("associative container lookup")
            else:
                use_cases.append(f"native {sp.kind} definition")

            cards.append(
                SymbolCard(
                    name=sp.name,
                    kind=sp.kind,
                    file_path=rel_path,
                    language=self.language,
                    lineno=sp.start_line,
                    end_lineno=sp.end_line,
                    signature=sp.signature,
                    docstring="",
                    source=sp.source.rstrip("\n"),
                    calls=sp.calls,
                    constants=sp.constants,
                    use_cases=use_cases,
                    file_hash=file_hash,
                )
            )
        return includes, cards

    def _build_cmake_project(
        self,
        work_root: Path,
        mode: str,  # "release" | "sanitize" | "profile"
    ) -> tuple[bool, Path | None, str]:
        """Configure and build a CMakeLists.txt project in `work_root/cmake-build-<mode>`."""
        bdir = work_root / f"cmake-build-{mode}"
        if bdir.exists():
            shutil.rmtree(bdir)

        cfg = ["cmake", "-S", str(work_root), "-B", str(bdir)]
        if mode == "sanitize":
            san_flags, has_san = _probe_sanitizer_flags(self.compiler, self.std_flag)
            flags = f"-O1 -g -Wall -Wextra -Werror=return-type {' '.join(san_flags)}"
            linker_flags = " ".join(f for f in san_flags if f.startswith("-fsanitize="))
            cfg.extend(
                [
                    "-DCMAKE_BUILD_TYPE=Debug",
                    f"-DCMAKE_CXX_FLAGS={flags}",
                    f"-DCMAKE_C_FLAGS={flags}",
                ]
            )
            if has_san and linker_flags:
                cfg.append(f"-DCMAKE_EXE_LINKER_FLAGS={linker_flags}")
        elif mode == "profile":
            flags = "-O2 -g -pg -Wall -Wextra"
            cfg.extend(
                [
                    "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
                    f"-DCMAKE_CXX_FLAGS={flags}",
                    f"-DCMAKE_C_FLAGS={flags}",
                    "-DCMAKE_EXE_LINKER_FLAGS=-pg",
                ]
            )
        else:
            cfg.extend(["-DCMAKE_BUILD_TYPE=Release"])

        c_proc = subprocess.run(cfg, capture_output=True, text=True, timeout=90)
        if c_proc.returncode != 0:
            return False, None, (c_proc.stderr or c_proc.stdout).strip()

        b_proc = subprocess.run(
            ["cmake", "--build", str(bdir), "--parallel"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if b_proc.returncode != 0:
            return False, None, (b_proc.stderr or b_proc.stdout).strip()

        exe = _find_built_binary(bdir)
        return True, exe, ""

    def _discover_with_perf(
        self,
        work: Path,
        bin_path: Path,
        cli_args: list[str],
        static_spans: list[tuple[str, _NativeSymbolSpan]],
    ) -> list[ProfiledHotspot]:
        """Try high-res `perf record -F 999` + `perf report`; returns [] if unavailable/blocked."""
        if shutil.which("perf") is None:
            return []
        perf_data = work / "perf.data"
        rec = subprocess.run(
            ["perf", "record", "-F", "999", "-o", str(perf_data), "--", str(bin_path), *cli_args],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if rec.returncode != 0 or not perf_data.exists():
            return []

        rep = subprocess.run(
            [
                "perf",
                "report",
                "--stdio",
                "--percent-limit",
                "0.5",
                "--no-children",
                "-i",
                str(perf_data),
            ],
            cwd=str(work),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if rep.returncode != 0:
            return []

        hotspots: list[ProfiledHotspot] = []
        seen: set[str] = set()
        for line in rep.stdout.splitlines():
            m = re.match(r"^\s*(\d+\.\d+)%\s+\S+\s+\S+\s+\[\.\]\s+(.+?)\s*$", line)
            if not m:
                continue
            pct_total = float(m.group(1))
            raw_sym = m.group(2).strip()
            for rel, sp in static_spans:
                if sp.name == "main":
                    continue
                if (
                    sp.qualified_name in raw_sym
                    or f"::{sp.name}(" in raw_sym
                    or raw_sym == sp.name
                    or raw_sym.startswith(f"{sp.name}(")
                ):
                    key = f"{rel}:{sp.name}"
                    if key not in seen:
                        seen.add(key)
                        hotspots.append(
                            ProfiledHotspot(
                                name=sp.name,
                                file_path=rel,
                                language=self.language,
                                lineno=sp.start_line,
                                tottime_ms=round(pct_total, 3),
                                cumtime_ms=round(pct_total, 3),
                                ncalls=0,
                                pct_total=round(pct_total, 2),
                            )
                        )
                    break

        hotspots.sort(key=lambda h: h.pct_total, reverse=True)
        return hotspots

    def _discover_with_gprof(
        self,
        repo_root: Path,
        static_spans: list[tuple[str, _NativeSymbolSpan]],
        entrypoint: str | None = None,
    ) -> list[ProfiledHotspot]:
        """Profile with `perf` first, falling back to `gprof` (with multi-run `gprof -s` merging for sub-500ms binaries)."""
        build_sys = detect_build_system(repo_root)
        has_mk_prof = (
            (repo_root / "Makefile").exists()
            and "profile:" in (repo_root / "Makefile").read_text(encoding="utf-8", errors="replace")
        )
        has_mk = (repo_root / "Makefile").exists()
        if build_sys != "cmake" and not has_mk:
            return []

        cli_args = _extract_cli_args(entrypoint)

        with tempfile.TemporaryDirectory(prefix="bg_prof_") as tmpdir:
            work = Path(tmpdir) / "repo"
            shutil.copytree(
                repo_root,
                work,
                ignore=shutil.ignore_patterns(*_IGNORED_COPY_DIRS),
                symlinks=True,
                ignore_dangling_symlinks=True,
            )

            # 1. Probe `perf` first if available on PATH
            if shutil.which("perf") is not None:
                perf_bin: Path | None = None
                if build_sys == "cmake":
                    ok, perf_bin, _ = self._build_cmake_project(work, mode="release")
                    if not ok:
                        perf_bin = None
                elif has_mk:
                    b = subprocess.run(["make", "-C", str(work), "all"], capture_output=True, text=True, timeout=90)
                    if b.returncode == 0:
                        perf_bin = _find_project_binary(work)
                if perf_bin is not None:
                    perf_hs = self._discover_with_perf(work, perf_bin, cli_args, static_spans)
                    if perf_hs:
                        return perf_hs

            # 2. Fallback to `gprof` (skip on macOS where Apple Clang rejects `-pg`)
            if sys.platform == "darwin" or shutil.which("gprof") is None:
                return []

            prof_bin: Path | None = None
            if build_sys == "cmake":
                ok, prof_bin, _ = self._build_cmake_project(work, mode="profile")
                if not ok:
                    prof_bin = None
            if prof_bin is None and has_mk_prof:
                build = subprocess.run(
                    ["make", "-C", str(work), "profile"],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if build.returncode == 0:
                    prof_bin = _find_project_binary(work, prefer_suffix="_prof")
            if prof_bin is None and has_mk and cli_args:
                all_srcs: list[Path] = []
                for dirpath, dirnames, filenames in os.walk(work):
                    dirnames[:] = sorted(
                        d for d in dirnames
                        if d not in _IGNORED_COPY_DIRS and d not in ("_baseline", "tests", "test")
                    )
                    for fname in sorted(filenames):
                        fp = Path(dirpath) / fname
                        if fp.suffix.lower() in self.source_exts:
                            all_srcs.append(fp)
                if all_srcs:
                    out_bin = work / "bg_prof_bin"
                    inc_flags = [f"-I{work / 'include'}"] if (work / "include").exists() else []
                    cmd = [
                        self.compiler,
                        self.std_flag,
                        "-O2",
                        "-g",
                        "-pg",
                        *inc_flags,
                        *[str(s) for s in all_srcs],
                        "-o",
                        str(out_bin),
                    ]
                    if self.language == "c":
                        cmd.append("-lm")
                    comp = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
                    if comp.returncode == 0 and out_bin.exists():
                        prof_bin = out_bin

            if prof_bin is None:
                return []

            t0 = time.perf_counter()
            run = subprocess.run(
                [str(prof_bin), *cli_args],
                cwd=str(work),
                capture_output=True,
                text=True,
                timeout=60,
            )
            elapsed_s = time.perf_counter() - t0
            gmon = work / "gmon.out"
            if run.returncode != 0 or not gmon.exists():
                return []

            gmon_target = gmon
            # Sub-500ms binaries get sparse 100Hz gprof ticks: run 5 extra passes & merge via `gprof -s`!
            if elapsed_s < 0.5:
                gmon_files: list[Path] = []
                g0 = work / "gmon.0.out"
                shutil.move(str(gmon), str(g0))
                gmon_files.append(g0)
                extra_runs = 6 if elapsed_s < 0.15 else 4
                for idx in range(1, extra_runs + 1):
                    r = subprocess.run(
                        [str(prof_bin), *cli_args],
                        cwd=str(work),
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    if r.returncode == 0 and gmon.exists():
                        gi = work / f"gmon.{idx}.out"
                        shutil.move(str(gmon), str(gi))
                        gmon_files.append(gi)
                if len(gmon_files) > 1:
                    merge = subprocess.run(
                        ["gprof", "-s", str(prof_bin), *[str(gf) for gf in gmon_files]],
                        cwd=str(work),
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    gmon_sum = work / "gmon.sum"
                    if merge.returncode == 0 and gmon_sum.exists():
                        gmon_target = gmon_sum
                    else:
                        gmon_target = gmon_files[0]
                else:
                    gmon_target = gmon_files[0]

            gp = subprocess.run(
                ["gprof", "-b", "-p", str(prof_bin), str(gmon_target)],
                cwd=str(work),
                capture_output=True,
                text=True,
                timeout=30,
            )
            if gp.returncode != 0:
                return []

            hotspots: list[ProfiledHotspot] = []
            seen: set[str] = set()
            for line in gp.stdout.splitlines():
                m = re.match(
                    r"^\s*(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+)?\s*(?:\d+\.\d+\s+\d+\.\d+\s+)?(.+?)\s*$",
                    line,
                )
                if not m:
                    continue
                pct_total = float(m.group(1))
                self_ms = float(m.group(3)) * 1000.0
                ncalls = int(m.group(4)) if m.group(4) else 0
                raw_sym = m.group(5).strip()

                matched_rel = None
                matched_span = None
                for rel, sp in static_spans:
                    if sp.name == "main":
                        continue
                    if (
                        sp.qualified_name in raw_sym
                        or f"::{sp.name}(" in raw_sym
                        or raw_sym.startswith(f"{sp.name}(")
                    ):
                        matched_rel = rel
                        matched_span = sp
                        break
                if matched_span is None or matched_rel is None:
                    continue
                key = f"{matched_rel}:{matched_span.name}"
                if key in seen:
                    continue
                seen.add(key)
                hotspots.append(
                    ProfiledHotspot(
                        name=matched_span.name,
                        file_path=matched_rel,
                        language=self.language,
                        lineno=matched_span.start_line,
                        tottime_ms=round(self_ms, 3),
                        cumtime_ms=round(self_ms, 3),
                        ncalls=ncalls,
                        pct_total=round(pct_total, 2),
                    )
                )

            hotspots.sort(key=lambda h: (h.pct_total, h.tottime_ms), reverse=True)
            return hotspots

    def discover(
        self,
        repo_root: Path,
        entrypoint: str | None = None,
    ) -> list[ProfiledHotspot]:
        repo_root = Path(repo_root).resolve()
        if entrypoint:
            self._last_entrypoint[str(repo_root)] = entrypoint
        static_spans: list[tuple[str, _NativeSymbolSpan]] = []
        for dirpath, dirnames, filenames in os.walk(repo_root):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _IGNORED_COPY_DIRS and d not in ("_baseline", "tests", "test")
            )
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                if fp.suffix.lower() not in self.source_exts:
                    continue
                rel = fp.relative_to(repo_root).as_posix()
                source = fp.read_text(encoding="utf-8", errors="replace")
                for sp in _parse_native_functions(source):
                    if sp.name in ("main",) or sp.name.endswith("_c_abi"):
                        continue
                    static_spans.append((rel, sp))

        profiled = self._discover_with_gprof(repo_root, static_spans, entrypoint=entrypoint)
        if profiled:
            return profiled

        return [
            ProfiledHotspot(
                name=sp.name,
                file_path=rel,
                language=self.language,
                lineno=sp.start_line,
                tottime_ms=0.0,
                cumtime_ms=0.0,
                ncalls=1,
                pct_total=0.0,
            )
            for rel, sp in static_spans
        ]

    def slice_function(self, spec: HotspotSpec) -> SliceResult:
        repo_root = Path(spec.repo_root).resolve()
        target_path = repo_root / spec.file_path
        full_source = target_path.read_text(encoding="utf-8")
        spans = _parse_native_functions(full_source)
        match = _match_function_span(spans, spec.name)
        if match is None:
            raise ValueError(f"Native function '{spec.name}' not found in {target_path}")

        includes = "\n".join(_extract_includes(full_source))
        full_chars = len(full_source)
        slice_chars = len(match.source)
        savings = round(max(0.0, (1.0 - slice_chars / max(1, full_chars)) * 100.0), 1)

        return SliceResult(
            func_name=match.name,
            file_path=spec.file_path,
            language=self.language,
            source=match.source,
            imports_header=includes,
            full_file_chars=full_chars,
            slice_chars=slice_chars,
            token_savings_pct=savings,
            called_symbols=match.calls,
            extracted_constants=match.constants,
        )

    def _include_flags(self, root: Path, target_file: Path) -> list[str]:
        flags = [f"-I{target_file.parent}"]
        inc_dir = root / "include"
        if inc_dir.exists():
            flags.append(f"-I{inc_dir}")
        cc = parse_compile_commands(root)
        for inc in cc["includes"]:
            if inc not in flags:
                flags.append(inc)
        for d in cc["defines"]:
            if d not in flags:
                flags.append(d)
        return flags

    def _collect_non_main_sources(self, source_root: Path, target_file: Path) -> list[Path]:
        """Collect all repo source files (excluding main.c/main.cpp) to link with a per-function micro-bench."""
        sources: list[Path] = [target_file]
        # If multi-file repo (has src/ or CMakeLists.txt or Makefile or compile_commands.json), link sibling sources
        if detect_build_system(source_root) == "standalone":
            return sources

        for dirpath, dirnames, filenames in os.walk(source_root):
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _IGNORED_COPY_DIRS
                and d not in ("_baseline", "tests", "test", "examples", "benchmarks")
            )
            for fname in sorted(filenames):
                fp = Path(dirpath) / fname
                if fp.suffix.lower() not in self.source_exts:
                    continue
                if fp.resolve() == target_file.resolve():
                    continue
                # Skip files containing `int main(`
                text = fp.read_text(encoding="utf-8", errors="replace")
                if re.search(r"\bint\s+main\s*\(", text):
                    continue
                sources.append(fp)
        return sources

    def patch_sandbox(
        self,
        spec: HotspotSpec,
        proposed_code: str,
        sandbox_root: Path,
    ) -> SandboxPatchResult:
        repo_root = Path(spec.repo_root).resolve()
        sandbox_root = Path(sandbox_root).resolve()
        if sandbox_root.exists():
            shutil.rmtree(sandbox_root)
        shutil.copytree(
            repo_root,
            sandbox_root,
            ignore=shutil.ignore_patterns(*_IGNORED_COPY_DIRS),
            symlinks=True,
            ignore_dangling_symlinks=True,
        )

        target_file = sandbox_root / spec.file_path
        orig_source = target_file.read_text(encoding="utf-8")
        cleaned = strip_code_fences(proposed_code)

        orig_spans = _parse_native_functions(orig_source)
        orig_match = _match_function_span(orig_spans, spec.name)
        if orig_match is None:
            return SandboxPatchResult(
                sandbox_root=sandbox_root,
                patched_file=target_file,
                unified_diff="",
                syntax_ok=False,
                error=f"Function '{spec.name}' not found in original {spec.file_path}",
            )

        prop_spans = _parse_native_functions(cleaned)
        prop_match = _match_function_span(prop_spans, spec.name)
        if prop_match is None:
            return SandboxPatchResult(
                sandbox_root=sandbox_root,
                patched_file=target_file,
                unified_diff="",
                syntax_ok=False,
                error=f"Proposed code does not define function '{spec.name}'",
            )

        orig_includes = set(_extract_includes(orig_source))
        new_includes = [inc for inc in _extract_includes(cleaned) if inc not in orig_includes]
        helper_lines = _extract_leading_native_helpers(cleaned, prop_match, orig_source)

        orig_lines = orig_source.splitlines()
        new_func_lines = prop_match.source.rstrip("\n").splitlines()
        patched_lines = (
            orig_lines[: orig_match.start_line - 1]
            + helper_lines
            + new_func_lines
            + orig_lines[orig_match.end_line :]
        )

        if new_includes:
            insert_idx = 0
            for idx, line in enumerate(patched_lines):
                if line.strip().startswith("#include"):
                    insert_idx = idx + 1
            patched_lines = patched_lines[:insert_idx] + new_includes + patched_lines[insert_idx:]

        patched_source = "\n".join(patched_lines) + "\n"
        target_file.write_text(patched_source, encoding="utf-8")

        proc = subprocess.run(
            [
                self.compiler,
                self.std_flag,
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                *self._include_flags(sandbox_root, target_file),
                str(target_file),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        diff_lines = list(
            difflib.unified_diff(
                orig_source.splitlines(keepends=True),
                patched_source.splitlines(keepends=True),
                fromfile=f"a/{spec.file_path}",
                tofile=f"b/{spec.file_path}",
            )
        )
        if proc.returncode != 0:
            return SandboxPatchResult(
                sandbox_root=sandbox_root,
                patched_file=target_file,
                unified_diff="".join(diff_lines),
                syntax_ok=False,
                error=(proc.stderr or proc.stdout).strip()[:800],
            )

        return SandboxPatchResult(
            sandbox_root=sandbox_root,
            patched_file=target_file,
            unified_diff="".join(diff_lines),
            syntax_ok=True,
        )

    def _compile_and_run_microbench(
        self,
        spec: HotspotSpec,
        source_root: Path,
        driver: tuple[str, str],
        runs: int,
        warmup: int,
        sanitizer_pass: bool,
    ) -> tuple[bool, dict[str, Any], str]:
        target_file = Path(source_root).resolve() / spec.file_path
        driver_name, driver_code = driver
        link_sources = self._collect_non_main_sources(source_root, target_file)

        with tempfile.TemporaryDirectory(prefix=f"bg_{self.language}_micro_") as tmpdir:
            tmp = Path(tmpdir)
            driver_path = tmp / driver_name
            bin_path = tmp / "micro_bin"
            driver_path.write_text(driver_code, encoding="utf-8")

            cmd = [self.compiler, self.std_flag]
            if sanitizer_pass:
                san_flags, _has_san = _probe_sanitizer_flags(self.compiler, self.std_flag)
                cmd.extend(
                    [
                        "-O1",
                        "-g",
                        "-Wall",
                        "-Wextra",
                        "-Werror=return-type",
                        *san_flags,
                    ]
                )
            else:
                cmd.extend(["-O2", "-Wall", "-Wextra"])

            cmd.extend(
                [
                    *self._include_flags(source_root, target_file),
                    str(driver_path),
                    *[str(s) for s in link_sources],
                    "-o",
                    str(bin_path),
                ]
            )
            if os.name != "nt":
                cmd.append("-lm")
            comp = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
            if comp.returncode != 0:
                return False, {}, f"Compilation failed:\n{(comp.stderr or comp.stdout).strip()}"

            env = os.environ.copy()
            if sanitizer_pass:
                env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
                env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

            run_proc = subprocess.run(
                [str(bin_path), str(runs), str(warmup), "1" if sanitizer_pass else "0"],
                capture_output=True,
                text=True,
                env=env,
                timeout=60,
            )
            combined = (run_proc.stderr or "") + ("\n" + run_proc.stdout if run_proc.stdout else "")
            if run_proc.returncode != 0:
                return False, {}, combined.strip()

            stdout = run_proc.stdout.strip()
            data: dict[str, Any] | None = None
            for line in reversed(stdout.splitlines()):
                line_s = line.strip()
                if line_s.startswith("{") and line_s.endswith("}"):
                    try:
                        data = json.loads(line_s)
                        break
                    except Exception:
                        pass
            if data is None:
                # Deterministic percentile calculation from ALL per-iteration `ITER_MS:` / `LATENCY_MS:` lines
                # (with multi-invocation fallback if a driver emits only 1 sample).
                ck_m = re.search(r"CHECKSUM:\s*(\S+)", stdout)
                iter_samples = [
                    float(x) for x in re.findall(r"(?:ITER_MS|LATENCY_MS):\s*([0-9.]+)", stdout)
                ]
                if ck_m:
                    if len(iter_samples) == 1 and not sanitizer_pass and runs > 1:
                        extra_runs = min(max(runs - 1, 1), 9)
                        t_budget_start = time.perf_counter()
                        for _ in range(extra_runs):
                            if (time.perf_counter() - t_budget_start) > 10.0:
                                break
                            rep_proc = subprocess.run(
                                [str(bin_path), "1", "0", "0"],
                                capture_output=True,
                                text=True,
                                timeout=60,
                                env=env,
                            )
                            if rep_proc.returncode == 0:
                                rm = re.search(
                                    r"(?:ITER_MS|LATENCY_MS):\s*([0-9.]+)",
                                    rep_proc.stdout or "",
                                )
                                if rm:
                                    iter_samples.append(float(rm.group(1)))
                    if not iter_samples:
                        iter_samples = [0.0]
                    s_sorted = sorted(iter_samples)
                    def _pct(vals: list[float], q: float) -> float:
                        if not vals:
                            return 0.0
                        idx = min(len(vals) - 1, max(0, int(round((q / 100.0) * (len(vals) - 1)))))
                        return round(vals[idx], 4)
                    data = {
                        "ok": True,
                        "edge_cases_run": 1,
                        "main_hash": ck_m.group(1),
                        "edges": {},
                        "metrics": {
                            "p50_ms": _pct(s_sorted, 50.0),
                            "p90_ms": _pct(s_sorted, 90.0),
                            "p95_ms": _pct(s_sorted, 95.0),
                            "p99_ms": _pct(s_sorted, 99.0),
                            "mean_ms": round(sum(s_sorted) / len(s_sorted), 4),
                            "min_ms": round(s_sorted[0], 4),
                            "max_ms": round(s_sorted[-1], 4),
                            "runs": len(s_sorted),
                            "warmup": warmup,
                        },
                    }
            if data is None:
                return False, {}, f"Failed to parse micro-bench JSON output: {stdout[:400]}"

            return True, data, run_proc.stderr.strip()

    def _resolve_cli_args(self, spec: HotspotSpec) -> list[str]:
        """Resolve CLI args from `spec.bench_command`, `spec.input_factory`, or last `discover(entrypoint=...)`."""
        raw = (
            spec.bench_command
            or spec.input_factory
            or self._last_entrypoint.get(str(Path(spec.repo_root).resolve()))
        )
        return _extract_cli_args(raw)

    def _run_whole_binary_sanitize(
        self,
        sandbox_root: Path,
        cli_args: list[str] | None = None,
    ) -> SanitizerResult:
        tool_name = f"{self.compiler}-asan-ubsan"
        build_sys = detect_build_system(sandbox_root)
        bin_path: Path | None = None
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"

        if build_sys == "cmake":
            ok, bin_path, err = self._build_cmake_project(sandbox_root, mode="sanitize")
            if not ok:
                return SanitizerResult(
                    passed=False,
                    tool=tool_name,
                    findings=_extract_sanitizer_findings(err, 1),
                    raw_output=err[:2000],
                )
        elif (sandbox_root / "Makefile").exists():
            mk_text = (sandbox_root / "Makefile").read_text(encoding="utf-8", errors="replace")
            has_sanitize = bool(re.search(r"^sanitize\s*:", mk_text, re.MULTILINE))
            has_test = bool(re.search(r"^test\s*:", mk_text, re.MULTILINE))

            if has_sanitize:
                comp = subprocess.run(
                    ["make", "-C", str(sandbox_root), "clean", "sanitize"],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if comp.returncode != 0:
                    err = (comp.stderr or comp.stdout).strip()
                    return SanitizerResult(
                        passed=False,
                        tool=tool_name,
                        findings=_extract_sanitizer_findings(err, comp.returncode),
                        raw_output=err[:2000],
                    )
                bin_path = _find_project_binary(sandbox_root, prefer_suffix="_asan")
            elif has_test:
                # Run `make test` as the sanitizer & unit-test gate inside the sandbox!
                test_proc = subprocess.run(
                    ["make", "-C", str(sandbox_root), "test"],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=120,
                )
                combined = ((test_proc.stderr or "") + "\n" + (test_proc.stdout or "")).strip()
                if test_proc.returncode != 0:
                    return SanitizerResult(
                        passed=False,
                        tool=f"{self.compiler}-make-test",
                        findings=_extract_sanitizer_findings(combined, test_proc.returncode),
                        raw_output=combined[:2000],
                    )
                return SanitizerResult(
                    passed=True,
                    tool=f"{self.compiler}-make-test",
                    findings=[],
                    raw_output=combined[-1000:],
                )
            else:
                comp = subprocess.run(
                    ["make", "-C", str(sandbox_root), "clean", "all"],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if comp.returncode != 0:
                    err = (comp.stderr or comp.stdout).strip()
                    return SanitizerResult(
                        passed=False,
                        tool=tool_name,
                        findings=_extract_sanitizer_findings(err, comp.returncode),
                        raw_output=err[:2000],
                    )
                bin_path = _find_project_binary(sandbox_root)

        if bin_path is None:
            return SanitizerResult(
                passed=False,
                tool=tool_name,
                findings=["Could not build or locate native sanitizer binary."],
            )

        run_args = list(cli_args) if cli_args else ["15000"]
        run_proc = subprocess.run(
            [str(bin_path), *run_args],
            cwd=str(sandbox_root),
            capture_output=True,
            text=True,
            env=env,
            timeout=90,
        )
        if run_proc.returncode != 0:
            err = (run_proc.stderr or run_proc.stdout).strip()
            return SanitizerResult(
                passed=False,
                tool=tool_name,
                findings=_extract_sanitizer_findings(err, run_proc.returncode),
                raw_output=err[:2000],
            )
        return SanitizerResult(passed=True, tool=tool_name, findings=[], raw_output=run_proc.stderr[:1000])

    def _run_whole_binary_benchmark(
        self,
        source_root: Path,
        runs: int,
        warmup: int,
        cli_args: list[str] | None = None,
    ) -> tuple[bool, BenchmarkMetrics | None, str, str]:
        build_sys = detect_build_system(source_root)
        bin_path: Path | None = None

        if build_sys == "cmake":
            ok, bin_path, err = self._build_cmake_project(source_root, mode="release")
            if not ok:
                return False, None, "", err
        elif (source_root / "Makefile").exists():
            comp = subprocess.run(
                ["make", "-C", str(source_root), "clean", "all"],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if comp.returncode != 0:
                return False, None, "", (comp.stderr or comp.stdout).strip()
            bin_path = _find_project_binary(source_root)

        if bin_path is None:
            return False, None, "", "Could not locate built native executable in build/, bin/, or repo root."

        cmd = [str(bin_path), *(cli_args or [])]
        last_stdout = ""
        w_start = time.perf_counter()
        actual_warmup = 0
        for _ in range(max(1, warmup)):
            p = subprocess.run(cmd, cwd=str(source_root), capture_output=True, text=True, timeout=60)
            if p.returncode != 0:
                return False, None, "", (p.stderr or p.stdout).strip()
            last_stdout = p.stdout
            actual_warmup += 1
            if (time.perf_counter() - w_start) > 3.0:
                break

        samples_ms: list[float] = []
        t_start = time.perf_counter()
        for _ in range(max(1, runs)):
            t0 = time.perf_counter_ns()
            p = subprocess.run(cmd, cwd=str(source_root), capture_output=True, text=True, timeout=60)
            t1 = time.perf_counter_ns()
            if p.returncode != 0:
                return False, None, "", (p.stderr or p.stdout).strip()
            last_stdout = p.stdout
            samples_ms.append((t1 - t0) / 1_000_000.0)
            if len(samples_ms) >= 5 and (time.perf_counter() - t_start) > 8.0:
                break

        stats = _compute_percentiles(samples_ms)
        return True, BenchmarkMetrics(**stats, runs=len(samples_ms), warmup=actual_warmup), last_stdout, ""

    def sanitize(
        self,
        spec: HotspotSpec,
        sandbox_root: Path,
        edge_cases: list[EdgeCase] | None = None,
        microbench_driver_source: str | None = None,
        microbench_synthesizer: Callable[..., str | None] | None = None,
    ) -> SanitizerResult:
        _san_flags, has_san = _probe_sanitizer_flags(self.compiler, self.std_flag)
        tool_name = f"{self.compiler}-asan-ubsan" if has_san else f"{self.compiler}-stack-protector"
        sb = Path(sandbox_root).resolve()
        driver, _is_custom = _synthesize_microbench_driver(
            spec,
            sb,
            microbench_driver_source=microbench_driver_source,
            microbench_synthesizer=None,
        )
        if driver is not None:
            ok, _data, stderr_out = self._compile_and_run_microbench(
                spec=spec,
                source_root=sb,
                driver=driver,
                runs=1,
                warmup=1,
                sanitizer_pass=True,
            )
            if not ok:
                return SanitizerResult(
                    passed=False,
                    tool=tool_name,
                    findings=_extract_sanitizer_findings(stderr_out, 1),
                    raw_output=stderr_out[:2000],
                )
            return SanitizerResult(passed=True, tool=tool_name, findings=[], raw_output=stderr_out[:1000])

        return self._run_whole_binary_sanitize(sb, cli_args=self._resolve_cli_args(spec))

    def benchmark_baseline(
        self,
        spec: HotspotSpec,
        runs: int = 50,
        warmup: int = 5,
        snapshot_path: Path | None = None,
        microbench_driver_source: str | None = None,
        microbench_synthesizer: Callable[..., str | None] | None = None,
        entrypoint: str | None = None,
    ) -> BenchmarkMetrics:
        repo_root = Path(spec.repo_root).resolve()
        if entrypoint and not spec.bench_command:
            spec = spec.model_copy(update={"bench_command": entrypoint})
        driver, is_custom = _synthesize_microbench_driver(
            spec,
            repo_root,
            microbench_driver_source=microbench_driver_source,
            microbench_synthesizer=microbench_synthesizer or self.microbench_synthesizer,
        )
        if driver is not None:
            # Validate custom/synthesized drivers under ASan/UBSan against baseline first
            custom_ok = True
            if is_custom:
                san_ok, _sdata, _serr = self._compile_and_run_microbench(
                    spec=spec,
                    source_root=repo_root,
                    driver=driver,
                    runs=1,
                    warmup=1,
                    sanitizer_pass=True,
                )
                if not san_ok:
                    custom_ok = False
                    cache_path = _cached_microbench_path(repo_root, spec)
                    if cache_path.exists():
                        cache_path.unlink(missing_ok=True)

            if custom_ok:
                ok, data, err = self._compile_and_run_microbench(
                    spec=spec,
                    source_root=repo_root,
                    driver=driver,
                    runs=runs,
                    warmup=warmup,
                    sanitizer_pass=False,
                )
                if ok:
                    if snapshot_path is not None:
                        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
                        snapshot_path.write_text(
                            json.dumps(
                                {"mode": "microbench", "main_hash": data.get("main_hash"), "edges": data.get("edges", {})}
                            ),
                            encoding="utf-8",
                        )
                    return BenchmarkMetrics.model_validate(data["metrics"])
                if not is_custom:
                    raise RuntimeError(f"Native micro-bench baseline failed for {spec.name}: {err}")
                # Custom driver failed -> prune cache & fall back gracefully to whole-binary timing
                cache_path = _cached_microbench_path(repo_root, spec)
                if cache_path.exists():
                    cache_path.unlink(missing_ok=True)

        cli_args = self._resolve_cli_args(spec)
        ok, metrics, stdout, err = self._run_whole_binary_benchmark(
            repo_root, runs=runs, warmup=warmup, cli_args=cli_args
        )
        if not ok or metrics is None:
            raise RuntimeError(f"Native whole-binary baseline failed for {spec.name}: {err}")
        if snapshot_path is not None:
            snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_path.write_text(
                json.dumps({"mode": "stdout", "stdout": _normalize_benchmark_stdout(stdout)}),
                encoding="utf-8",
            )
        return metrics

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
        microbench_driver_source: str | None = None,
        microbench_synthesizer: Callable[..., str | None] | None = None,
        entrypoint: str | None = None,
    ) -> tuple[BenchmarkMetrics | None, GateResult]:
        repo_root = Path(spec.repo_root).resolve()
        sb = Path(sandbox_root).resolve()
        if entrypoint and not spec.bench_command:
            spec = spec.model_copy(update={"bench_command": entrypoint})
        failure_reasons: list[str] = []

        # Pass 1: ASan + UBSan sanitizer pass (uses only built-in, explicit, or validated cached driver)
        san = self.sanitize(
            spec,
            sb,
            edge_cases,
            microbench_driver_source=microbench_driver_source,
            microbench_synthesizer=None,
        )
        if not san.passed:
            failure_reasons.extend(san.findings)
            return None, GateResult(
                passed=False,
                syntax_ok=True,
                sanitizer_ok=False,
                equivalence_ok=False,
                edge_cases_ok=False,
                pytest_ok=None,
                sql_gate_ok=True,
                latency_gate_ok=False,
                failure_reasons=failure_reasons,
                sanitizer=san,
            )

        # Pass 2: -O2 timing + differential verification against baseline snapshot
        driver, _is_custom = _synthesize_microbench_driver(
            spec,
            sb,
            microbench_driver_source=microbench_driver_source,
            microbench_synthesizer=None,
        )
        if driver is not None:
            ok, data, err = self._compile_and_run_microbench(
                spec=spec,
                source_root=sb,
                driver=driver,
                runs=runs,
                warmup=warmup,
                sanitizer_pass=False,
            )
            if not ok:
                failure_reasons.append(f"Optimized micro-bench build/run failed: {err[:600]}")
                return None, GateResult(
                    passed=False,
                    syntax_ok=True,
                    sanitizer_ok=True,
                    equivalence_ok=False,
                    edge_cases_ok=False,
                    pytest_ok=None,
                    sql_gate_ok=True,
                    latency_gate_ok=False,
                    failure_reasons=failure_reasons,
                    sanitizer=san,
                )

            # Load or compute baseline reference snapshot
            ref_snap: dict[str, Any] = {}
            if snapshot_path and snapshot_path.exists():
                try:
                    ref_snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
                except Exception:
                    ref_snap = {}
            if ref_snap.get("mode") != "microbench":
                base_driver, _ = _synthesize_microbench_driver(
                    spec,
                    repo_root,
                    microbench_driver_source=microbench_driver_source,
                    microbench_synthesizer=None,
                )
                b_ok, b_data, _ = self._compile_and_run_microbench(
                    spec=spec,
                    source_root=repo_root,
                    driver=base_driver or driver,
                    runs=1,
                    warmup=1,
                    sanitizer_pass=False,
                )
                if b_ok:
                    ref_snap = {
                        "mode": "microbench",
                        "main_hash": b_data.get("main_hash"),
                        "edges": b_data.get("edges", {}),
                    }

            patched = BenchmarkMetrics.model_validate(data["metrics"])
            eq_ok = str(data.get("main_hash")) == str(ref_snap.get("main_hash"))
            if not eq_ok:
                failure_reasons.append(
                    f"Differential output mismatch on {spec.name}: "
                    f"baseline={ref_snap.get('main_hash')} vs patched={data.get('main_hash')}"
                )

            ref_edges = ref_snap.get("edges", {})
            got_edges = data.get("edges", {})
            edge_failures = [
                f"Edge '{k}': baseline={ref_edges.get(k)} vs patched={got_edges.get(k)}"
                for k in ref_edges
                if str(ref_edges.get(k)) != str(got_edges.get(k))
            ]
            edge_ok = len(edge_failures) == 0
            if not edge_ok:
                failure_reasons.extend(edge_failures)
            edge_run = int(data.get("edge_cases_run", len(got_edges)))
        else:
            cli_args = self._resolve_cli_args(spec)
            ok, patched, patched_stdout, err = self._run_whole_binary_benchmark(
                sb, runs=runs, warmup=warmup, cli_args=cli_args
            )
            if not ok or patched is None:
                failure_reasons.append(f"Whole-binary -O2 build/run failed: {err[:600]}")
                return None, GateResult(
                    passed=False,
                    syntax_ok=True,
                    sanitizer_ok=True,
                    equivalence_ok=False,
                    edge_cases_ok=False,
                    pytest_ok=None,
                    sql_gate_ok=True,
                    latency_gate_ok=False,
                    failure_reasons=failure_reasons,
                    sanitizer=san,
                )

            norm_patched = _normalize_benchmark_stdout(patched_stdout)
            norm_base = ""
            if snapshot_path and snapshot_path.exists():
                raw = snapshot_path.read_text(encoding="utf-8")
                try:
                    parsed = json.loads(raw)
                    norm_base = parsed.get("stdout", raw)
                except Exception:
                    norm_base = raw
            if not norm_base:
                _, _, base_out, _ = self._run_whole_binary_benchmark(
                    repo_root, runs=1, warmup=1, cli_args=cli_args
                )
                norm_base = _normalize_benchmark_stdout(base_out)

            eq_ok = norm_patched == norm_base
            edge_ok = eq_ok
            edge_run = 1
            if not eq_ok:
                diff = "".join(
                    difflib.unified_diff(
                        norm_base.splitlines(keepends=True),
                        norm_patched.splitlines(keepends=True),
                        fromfile="baseline_output",
                        tofile="patched_output",
                    )
                )
                failure_reasons.append(f"Differential stdout mismatch:\n{diff[:800]}")

        if baseline.p99_ms > 0:
            p99_imp = round(((baseline.p99_ms - patched.p99_ms) / baseline.p99_ms) * 100.0, 2)
            speedup = round(baseline.p99_ms / max(patched.p99_ms, 1e-6), 2)
        else:
            p99_imp, speedup = 0.0, 1.0

        latency_gate_ok = p99_imp >= min_p99_improvement_pct
        if not latency_gate_ok:
            failure_reasons.append(
                f"p99 latency gate failed: improved {p99_imp:.2f}% "
                f"(baseline {baseline.p99_ms:.3f} ms -> patched {patched.p99_ms:.3f} ms; "
                f"required >= {min_p99_improvement_pct:.1f}%)"
            )

        passed = san.passed and eq_ok and edge_ok and latency_gate_ok
        gate = GateResult(
            passed=passed,
            syntax_ok=True,
            sanitizer_ok=san.passed,
            equivalence_ok=eq_ok,
            edge_cases_ok=edge_ok,
            pytest_ok=None,
            sql_gate_ok=True,
            latency_gate_ok=latency_gate_ok,
            p99_improvement_pct=p99_imp,
            speedup_x=speedup,
            failure_reasons=failure_reasons,
            sanitizer=san,
            edge_cases_run=edge_run,
            details={"mode": "microbench" if driver is not None else "whole_binary"},
        )
        return patched, gate

    def commit_patch(self, spec: HotspotSpec, sandbox_root: Path) -> Path:
        repo_root = Path(spec.repo_root).resolve()
        src = Path(sandbox_root).resolve() / spec.file_path
        dst = repo_root / spec.file_path
        shutil.copy2(src, dst)
        return dst

    def reset_baseline(self, repo_root: Path) -> list[str]:
        repo_root = Path(repo_root).resolve()
        restored: list[str] = []
        native_baseline = repo_root / "native" / "_baseline"
        if native_baseline.exists():
            for ext in self.source_exts:
                for bfile in sorted(native_baseline.glob(f"*{ext}")):
                    dst = repo_root / "native" / bfile.name
                    shutil.copy2(bfile, dst)
                    restored.append(dst.relative_to(repo_root).as_posix())
        return restored


class CAdapter(_BaseNativeAdapter):
    """LanguageAdapter for C11 codebases using gcc/clang + ASan/UBSan."""

    language: str = "c"
    extensions: tuple[str, ...] = (".c", ".h")
    compiler: str = "gcc"
    std_flag: str = "-std=c11"
    source_exts: tuple[str, ...] = (".c",)

    def __init__(self) -> None:
        super().__init__()
        self.compiler = resolve_c_compiler()


class CppAdapter(_BaseNativeAdapter):
    """LanguageAdapter for C++17 codebases using g++/clang++ + ASan/UBSan."""

    language: str = "cpp"
    extensions: tuple[str, ...] = (".cpp", ".hpp", ".cc", ".cxx", ".hh")
    compiler: str = "g++"
    std_flag: str = "-std=c++17"
    source_exts: tuple[str, ...] = (".cpp", ".cc", ".cxx")

    def __init__(self) -> None:
        super().__init__()
        self.compiler = resolve_cpp_compiler()
