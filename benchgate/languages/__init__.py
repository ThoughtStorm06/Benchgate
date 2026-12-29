"""Pluggable language adapters for BenchGate."""

from benchgate.languages.base import (
    LanguageAdapter,
    LanguageRegistry,
    SandboxPatchResult,
    default_registry,
)
from benchgate.languages.c_cpp_adapter import CAdapter, CppAdapter
from benchgate.languages.python_adapter import PythonAdapter

__all__ = [
    "LanguageAdapter",
    "LanguageRegistry",
    "SandboxPatchResult",
    "default_registry",
    "PythonAdapter",
    "CAdapter",
    "CppAdapter",
]
