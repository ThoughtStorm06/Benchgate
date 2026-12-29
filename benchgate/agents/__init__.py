"""Modular BenchGate agents, model routing, and dry-run showcase."""

from benchgate.agents.analyzer_agent import AnalyzerAgent
from benchgate.agents.dry_run import DryRunAgents
from benchgate.agents.factory import (
    AgentInvocationResult,
    build_agent_bundle,
    get_role_config,
    make_get_symbol_tool,
    resolve_prompt_name,
    run_adk_agent_async,
    run_adk_agent_sync,
)
from benchgate.agents.optimizer_agent import OptimizerAgent, extract_code_block
from benchgate.agents.profiler_agent import ProfilerAgent
from benchgate.agents.reporter_agent import ReporterAgent
from benchgate.agents.routing import (
    AGENTS_TOML_PATH,
    HARDCODED_ROLE_DEFAULTS,
    ROLES,
    build_adk_model,
    describe_routing,
    detect_provider,
    is_gemini_model,
    load_agents_toml,
    resolve_all_models,
    resolve_role_model,
)
from benchgate.agents.verifier_agent import VerifierAgent, parse_edge_cases_json

__all__ = [
    "AGENTS_TOML_PATH",
    "AgentInvocationResult",
    "AnalyzerAgent",
    "DryRunAgents",
    "HARDCODED_ROLE_DEFAULTS",
    "OptimizerAgent",
    "ProfilerAgent",
    "ROLES",
    "ReporterAgent",
    "VerifierAgent",
    "build_adk_model",
    "build_agent_bundle",
    "describe_routing",
    "detect_provider",
    "extract_code_block",
    "get_role_config",
    "is_gemini_model",
    "load_agents_toml",
    "make_get_symbol_tool",
    "parse_edge_cases_json",
    "resolve_all_models",
    "resolve_prompt_name",
    "resolve_role_model",
    "run_adk_agent_async",
    "run_adk_agent_sync",
]
