"""Context-driven edge-test synthesis using declarative manifests, CodebaseMemory, and optional LLM Verifier."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any, Callable

from benchgate.memory import CodebaseMemory
from benchgate.models import EdgeCase, HotspotSpec, SliceResult

VerifierCallback = Callable[[HotspotSpec, dict[str, Any]], list[EdgeCase]]


def load_manifest_edge_cases(spec: HotspotSpec) -> list[EdgeCase]:
    """Load declaratively configured `[[targets.edge_cases]]` from `<repo_root>/benchgate.toml`."""
    toml_path = Path(spec.repo_root).resolve() / "benchgate.toml"
    if not toml_path.exists():
        return []
    try:
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    for item in data.get("targets", []):
        t_name = item.get("symbol") or item.get("name")
        t_file = item.get("file") or item.get("file_path")
        if t_name == spec.name or (t_file == spec.file_path and t_name == spec.name):
            raw_cases = item.get("edge_cases") or []
            cases: list[EdgeCase] = []
            for rc in raw_cases:
                if not isinstance(rc, dict) or "name" not in rc:
                    continue
                cases.append(
                    EdgeCase(
                        name=str(rc["name"]),
                        inputs=rc.get("inputs", {}),
                        rationale=str(rc.get("rationale", "")),
                        source=str(rc.get("source", "manifest")),
                    )
                )
            return cases
    return []


def builtin_edge_cases(spec: HotspotSpec) -> list[EdgeCase]:
    """Backwards-compatible alias loading declarative edge cases from `<repo_root>/benchgate.toml`."""
    return load_manifest_edge_cases(spec)


def extract_synthesis_context(
    spec: HotspotSpec,
    memory: CodebaseMemory,
    slice_info: SliceResult | None = None,
) -> dict[str, Any]:
    """Build rich static context from CodebaseMemory for Verifier edge-test synthesis."""
    card = memory.get_symbol_card(spec.target_key) or memory.get_symbol_card(spec.name)
    called_cards: list[dict[str, Any]] = []
    if card:
        for callee in card.calls[:8]:
            c_card = memory.get_symbol_card(callee)
            if c_card and c_card.symbol_key != card.symbol_key:
                called_cards.append(
                    {
                        "name": c_card.name,
                        "file_path": c_card.file_path,
                        "signature": c_card.signature,
                        "constants": c_card.constants,
                        "source": c_card.source[:800],
                    }
                )

    return {
        "target_name": spec.name,
        "file_path": spec.file_path,
        "language": spec.language,
        "signature": card.signature if card else "",
        "docstring": card.docstring if card else "",
        "source": (slice_info.source if slice_info else (card.source if card else "")),
        "constants": (slice_info.extracted_constants if slice_info else (card.constants if card else [])),
        "called_symbols": called_cards,
        "use_cases": card.use_cases if card else [],
    }


def _deterministic_generic_cases(context: dict[str, Any]) -> list[EdgeCase]:
    """Offline deterministic edge-case generator for arbitrary functions without manifest cases."""
    sig = context.get("signature", "")
    constants = context.get("constants", [])

    nums: list[float] = []
    for c in constants:
        try:
            v = float(c)
            if v not in nums:
                nums.append(v)
        except ValueError:
            pass

    m = re.search(r"\((.*)\)", sig)
    raw_params = m.group(1).strip() if m else ""
    params = [
        p.split(":")[0].split("=")[0].strip()
        for p in raw_params.split(",")
        if p.strip() and not p.strip().startswith("*")
    ]

    if not params:
        return [
            EdgeCase(
                name="no_arg_call",
                inputs={"args": [], "kwargs": {}},
                rationale="Zero-argument baseline invocation.",
                source="synthesized_deterministic",
            )
        ]

    if len(params) == 1:
        p0 = params[0].lower()
        if any(
            k in p0
            for k in ("items", "values", "nums", "numbers", "data", "arr", "list", "rows", "records", "prices", "amounts")
        ):
            probe = [0, 1, -1, 10, 100]
            for v in nums[:4]:
                probe.extend([v - 1, v, v + 1])
            stress = [float((i * 37) % 250) - 25.0 for i in range(2000)]
            return [
                EdgeCase(
                    name="synthetic_workload_2000",
                    inputs={"args": [stress], "kwargs": {}},
                    rationale="Deterministic 2,000-element stress payload for timing & differential check.",
                    source="synthesized_deterministic",
                ),
                EdgeCase(
                    name="empty_sequence",
                    inputs={"args": [[]], "kwargs": {}},
                    rationale="Empty sequence boundary.",
                    source="synthesized_deterministic",
                ),
                EdgeCase(
                    name="constant_boundaries",
                    inputs={"args": [probe], "kwargs": {}},
                    rationale=f"Probes extracted AST branch constants: {nums[:4]}.",
                    source="synthesized_deterministic",
                ),
            ]
        if any(k in p0 for k in ("text", "str", "s", "name", "line", "msg")):
            return [
                EdgeCase(
                    name="synthetic_text",
                    inputs={"args": ["alpha beta gamma " * 200], "kwargs": {}},
                    rationale="Deterministic text stress payload.",
                    source="synthesized_deterministic",
                ),
                EdgeCase(
                    name="empty_text",
                    inputs={"args": [""], "kwargs": {}},
                    rationale="Empty string boundary.",
                    source="synthesized_deterministic",
                ),
            ]
        val = int(nums[0]) if nums else 100
        return [
            EdgeCase(
                name="scalar_stress",
                inputs={"args": [max(100, val)], "kwargs": {}},
                rationale="Deterministic scalar workload.",
                source="synthesized_deterministic",
            ),
            EdgeCase(
                name="scalar_zero",
                inputs={"args": [0], "kwargs": {}},
                rationale="Zero boundary.",
                source="synthesized_deterministic",
            ),
        ]

    default_args: list[Any] = []
    for p in params:
        pl = p.lower()
        if any(k in pl for k in ("list", "items", "arr", "values", "nums", "data")):
            default_args.append([float((i * 17) % 100) for i in range(500)])
        elif any(k in pl for k in ("flag", "is_", "enable")):
            default_args.append(True)
        elif any(k in pl for k in ("str", "name", "text", "key")):
            default_args.append("sample")
        else:
            default_args.append(10)
    return [
        EdgeCase(
            name="multi_arg_default",
            inputs={"args": default_args, "kwargs": {}},
            rationale="Deterministic multi-argument differential payload.",
            source="synthesized_deterministic",
        )
    ]


def synthesize_edge_cases(
    spec: HotspotSpec,
    memory: CodebaseMemory,
    slice_info: SliceResult | None = None,
    mode: str = "auto",
    verifier_callback: VerifierCallback | None = None,
) -> list[EdgeCase]:
    """Produce & persist edge cases for `spec` from manifest, CodebaseMemory, and optional LLM Verifier.

    `mode`:
      - ``"off"``: return only manifest/cached edge cases.
      - ``"auto"``: use manifest/cached cases; synthesize if none exist.
      - ``"always"``: always run synthesis (via `verifier_callback` or deterministic fallback) and merge.
    """
    existing = memory.get_edge_cases(spec.target_key)
    manifest_cases = load_manifest_edge_cases(spec)

    if mode == "off":
        return _dedupe_cases(manifest_cases + existing)

    if mode == "auto" and (manifest_cases or existing):
        merged = _dedupe_cases(manifest_cases + existing)
        memory.save_edge_cases(spec.target_key, merged)
        return merged

    context = extract_synthesis_context(spec, memory, slice_info)
    synthesized: list[EdgeCase] = []
    if verifier_callback is not None:
        try:
            synthesized = verifier_callback(spec, context)
        except Exception:
            synthesized = []

    if not synthesized:
        synthesized = _deterministic_generic_cases(context)

    merged = _dedupe_cases(manifest_cases + existing + synthesized)
    memory.save_edge_cases(spec.target_key, merged)
    return merged


def _dedupe_cases(cases: list[EdgeCase]) -> list[EdgeCase]:
    seen: set[str] = set()
    out: list[EdgeCase] = []
    for c in cases:
        if c.name not in seen:
            seen.add(c.name)
            out.append(c)
    return out
