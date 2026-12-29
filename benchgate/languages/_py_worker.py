"""Isolated subprocess worker for Python discovery, profiling, and differential verification."""

from __future__ import annotations

import ast
import contextlib
import cProfile
import copy
import functools
import importlib
import importlib.util
import inspect
import json
import math
import os
import pickle
import pstats
import re
import sqlite3
import sys
import time
import traceback
import tracemalloc
from pathlib import Path
from typing import Any


def _load_module_from_path(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _derive_package_import(
    file_path: Path,
    base_root: Path,
) -> tuple[str | None, Path | None]:
    """Walk up __init__.py parents inside base_root to derive (dotted_module, import_root)."""
    fp = file_path.resolve()
    root = base_root.resolve()
    parts = [fp.stem]
    cur = fp.parent
    found_pkg = False
    while (cur / "__init__.py").exists():
        found_pkg = True
        parts.append(cur.name)
        if cur == root or cur.parent == cur:
            cur = cur.parent
            break
        cur = cur.parent
    if not found_pkg:
        return None, None
    parts.reverse()
    return ".".join(parts), cur


def _evict_modules_under(root: Path) -> None:
    """Evict any loaded sys.modules whose source file lives under `root` or dynamic `_bg_` loader names."""
    prefix = str(root.resolve())
    to_remove: list[str] = []
    for name, mod in list(sys.modules.items()):
        if name.startswith("_bg_mod_") or name.startswith("_bg_verify_") or name.startswith("_bg_baseline_"):
            to_remove.append(name)
            continue
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file:
            try:
                if str(Path(mod_file).resolve()).startswith(prefix):
                    to_remove.append(name)
                    continue
            except Exception:
                pass
        mod_path = getattr(mod, "__path__", None)
        if mod_path:
            for p in mod_path:
                try:
                    if str(Path(p).resolve()).startswith(prefix):
                        to_remove.append(name)
                        break
                except Exception:
                    pass
    for name in to_remove:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _configure_sys_path(
    primary_root: Path,
    extra_pythonpath: list[str] | None = None,
    remove_root: Path | None = None,
) -> None:
    if remove_root is not None:
        rem_prefix = str(remove_root.resolve())
        sys.path[:] = [
            p for p in sys.path
            if not (p and str(Path(p).resolve()).startswith(rem_prefix))
        ]
    paths_to_add = [str(primary_root.resolve())]
    for entry in extra_pythonpath or []:
        ep = Path(entry)
        resolved = str(ep.resolve() if ep.is_absolute() else (primary_root / ep).resolve())
        if resolved not in paths_to_add:
            paths_to_add.append(resolved)
    for p in reversed(paths_to_add):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    importlib.invalidate_caches()


def _load_target_module(
    file_path: Path,
    base_root: Path,
    fallback_name: str,
) -> Any:
    """Import `file_path` as a proper package module when inside a package (supporting relative imports)."""
    dotted, import_root = _derive_package_import(file_path, base_root)
    if dotted and import_root is not None:
        imp_str = str(import_root.resolve())
        if imp_str in sys.path:
            sys.path.remove(imp_str)
        sys.path.insert(0, imp_str)
        importlib.invalidate_caches()
        return importlib.import_module(dotted)
    return _load_module_from_path(fallback_name, file_path)


def _resolve_callable(repo_root: Path, spec_str: str) -> Any:
    """Resolve 'rel/path.py:func_name' or 'module.path:func_name'."""
    if ":" not in spec_str:
        raise ValueError(f"Expected 'file_or_module:func', got '{spec_str}'")
    mod_part, func_name = spec_str.rsplit(":", 1)
    candidate = repo_root / mod_part
    if candidate.exists():
        mod = _load_module_from_path(f"_bg_mod_{candidate.stem}_{abs(hash(str(candidate)))}", candidate)
    else:
        mod = __import__(mod_part, fromlist=[func_name])
    obj = mod
    for attr in func_name.split("."):
        obj = getattr(obj, attr)
    return obj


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


_INTERNAL_SAVEPOINT_PREFIXES = (
    "SAVEPOINT _BG_SP",
    "ROLLBACK TO SAVEPOINT _BG_SP",
    "RELEASE SAVEPOINT _BG_SP",
)
_MUTATING_SQL_RE = re.compile(
    r"^\s*(?:--[^\n]*\n\s*|/\*.*?\*/\s*)*(?:INSERT|UPDATE|DELETE|MERGE|REPLACE|DROP|TRUNCATE|ALTER|CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|MATERIALIZED\s+VIEW|INDEX|DATABASE|SCHEMA))\b",
    re.IGNORECASE | re.DOTALL,
)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _is_internal_savepoint_sql(sql: str) -> bool:
    return sql.lstrip().upper().startswith(_INTERNAL_SAVEPOINT_PREFIXES)


def _enforce_sql_write_guard(
    sql: str,
    *,
    default_block_writes: bool = False,
    backend: str = "database",
) -> None:
    if _env_truthy("BENCHGATE_ALLOW_DB_WRITES"):
        return
    if (default_block_writes or _env_truthy("BENCHGATE_DB_READONLY")) and _MUTATING_SQL_RE.match(
        str(sql or "")
    ):
        raise PermissionError(
            f"BenchGate blocked mutating {backend} statement during benchmark: {str(sql).strip()[:120]!r} "
            "(set BENCHGATE_ALLOW_DB_WRITES=1 only on disposable test datasets)."
        )


def _is_bigquery_client(obj: Any) -> bool:
    return (
        obj is not None
        and callable(getattr(obj, "query", None))
        and (
            "bigquery" in type(obj).__module__.lower()
            or (hasattr(obj, "dataset") and hasattr(obj, "project"))
        )
    )


def _is_sqlalchemy_session(obj: Any) -> bool:
    return (
        obj is not None
        and callable(getattr(obj, "get_bind", None))
        and callable(getattr(obj, "rollback", None))
        and callable(getattr(obj, "flush", None))
    )


def _is_sqlalchemy_conn_or_engine(obj: Any) -> bool:
    return (
        obj is not None
        and hasattr(obj, "dialect")
        and (callable(getattr(obj, "connect", None)) or hasattr(obj, "engine"))
    )


def _is_pep249_conn(obj: Any) -> bool:
    return (
        obj is not None
        and not isinstance(obj, sqlite3.Connection)
        and not _is_sqlalchemy_session(obj)
        and not _is_sqlalchemy_conn_or_engine(obj)
        and callable(getattr(obj, "cursor", None))
        and callable(getattr(obj, "rollback", None))
    )


def _is_db_resource(obj: Any) -> bool:
    return (
        isinstance(obj, sqlite3.Connection)
        or isinstance(obj, (_DBAPIConnectionProxy, _BigQueryClientProxy))
        or _is_bigquery_client(obj)
        or _is_sqlalchemy_session(obj)
        or _is_sqlalchemy_conn_or_engine(obj)
        or _is_pep249_conn(obj)
    )


def _has_any_db_arg(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    return any(_is_db_resource(a) for a in args) or any(
        _is_db_resource(v) for v in kwargs.values()
    )


class _DBAPICursorProxy:
    """Transparent PEP 249 cursor proxy that counts queries and enforces write guards."""

    def __init__(self, raw_cursor: Any, counter_cb: Any = None) -> None:
        self._raw_cursor = raw_cursor
        self._counter_cb = counter_cb

    def execute(self, sql: Any, *args: Any, **kwargs: Any) -> Any:
        sql_text = str(sql)
        if not _is_internal_savepoint_sql(sql_text):
            _enforce_sql_write_guard(sql_text, backend="DB-API")
            if self._counter_cb is not None:
                self._counter_cb(sql_text)
        return self._raw_cursor.execute(sql, *args, **kwargs)

    def executemany(self, sql: Any, *args: Any, **kwargs: Any) -> Any:
        sql_text = str(sql)
        if not _is_internal_savepoint_sql(sql_text):
            _enforce_sql_write_guard(sql_text, backend="DB-API")
            if self._counter_cb is not None:
                self._counter_cb(sql_text)
        return self._raw_cursor.executemany(sql, *args, **kwargs)

    def __iter__(self) -> Any:
        return iter(self._raw_cursor)

    def __enter__(self) -> "_DBAPICursorProxy":
        enter = getattr(self._raw_cursor, "__enter__", None)
        if callable(enter):
            enter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        exit_fn = getattr(self._raw_cursor, "__exit__", None)
        if callable(exit_fn):
            return exit_fn(exc_type, exc, tb)
        close_fn = getattr(self._raw_cursor, "close", None)
        if callable(close_fn):
            close_fn()
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw_cursor, name)


class _DBAPIConnectionProxy:
    """Transparent PEP 249 connection proxy for Cloud SQL/AlloyDB/Postgres/MySQL/Spanner."""

    def __init__(self, raw_conn: Any, counter_cb: Any = None) -> None:
        self._raw_conn = raw_conn
        self._counter_cb = counter_cb

    def cursor(self, *args: Any, **kwargs: Any) -> _DBAPICursorProxy:
        return _DBAPICursorProxy(self._raw_conn.cursor(*args, **kwargs), self._counter_cb)

    def execute(self, sql: Any, *args: Any, **kwargs: Any) -> Any:
        sql_text = str(sql)
        if not _is_internal_savepoint_sql(sql_text):
            _enforce_sql_write_guard(sql_text, backend="DB-API")
            if self._counter_cb is not None:
                self._counter_cb(sql_text)
        res = self._raw_conn.execute(sql, *args, **kwargs)
        if hasattr(res, "fetchall"):
            return _DBAPICursorProxy(res, self._counter_cb)
        return res

    def commit(self) -> Any:
        if _env_truthy("BENCHGATE_ALLOW_DB_COMMIT"):
            return self._raw_conn.commit()
        return None

    def rollback(self) -> Any:
        return self._raw_conn.rollback()

    def __enter__(self) -> "_DBAPIConnectionProxy":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            self._raw_conn.rollback()
        except Exception:
            pass
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw_conn, name)


class _BigQueryClientProxy:
    """Transparent BigQuery client proxy that counts queries and blocks mutating DML by default."""

    def __init__(self, raw_client: Any, counter_cb: Any = None) -> None:
        self._raw_client = raw_client
        self._counter_cb = counter_cb

    def query(self, query: Any, *args: Any, **kwargs: Any) -> Any:
        sql_text = str(query)
        _enforce_sql_write_guard(sql_text, default_block_writes=True, backend="BigQuery")
        if self._counter_cb is not None:
            self._counter_cb(sql_text)
        return self._raw_client.query(query, *args, **kwargs)

    def query_and_wait(self, query: Any, *args: Any, **kwargs: Any) -> Any:
        sql_text = str(query)
        _enforce_sql_write_guard(sql_text, default_block_writes=True, backend="BigQuery")
        if self._counter_cb is not None:
            self._counter_cb(sql_text)
        return self._raw_client.query_and_wait(query, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw_client, name)


@contextlib.contextmanager
def _isolated_db_call(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    counter_cb: Any = None,
):
    """Wrap DB args with per-iteration savepoint/rollback isolation, write guards, and query counting."""
    cleanups: list[Any] = []
    seen_ids: set[int] = set()

    def _wrap_obj(obj: Any) -> Any:
        if isinstance(obj, _DBAPIConnectionProxy):
            obj = obj._raw_conn
        elif isinstance(obj, _BigQueryClientProxy):
            obj = obj._raw_client

        if isinstance(obj, sqlite3.Connection):
            oid = id(obj)
            if oid not in seen_ids:
                seen_ids.add(oid)
                readonly = _env_truthy("BENCHGATE_DB_READONLY")
                if readonly:
                    try:
                        obj.execute("PRAGMA query_only = ON")

                        def _restore_ro(c: sqlite3.Connection = obj) -> None:
                            try:
                                c.execute("PRAGMA query_only = OFF")
                            except sqlite3.Error:
                                pass

                        cleanups.append(_restore_ro)
                    except sqlite3.Error:
                        pass

                savepoint_active = False
                was_in_tx = bool(getattr(obj, "in_transaction", False))
                # In Python 3.12+, `conn.autocommit` defaults to LEGACY_TRANSACTION_CONTROL (-1), which is truthy!
                if getattr(obj, "autocommit", False) is not True:
                    try:
                        obj.execute("SAVEPOINT _bg_sp")
                        savepoint_active = True
                    except sqlite3.Error:
                        savepoint_active = False

                if savepoint_active:
                    def _rollback_sp(c: sqlite3.Connection = obj, outer_tx: bool = was_in_tx) -> None:
                        try:
                            c.execute("ROLLBACK TO SAVEPOINT _bg_sp")
                        except sqlite3.Error:
                            pass
                        try:
                            c.execute("RELEASE SAVEPOINT _bg_sp")
                        except sqlite3.Error:
                            pass
                        if not outer_tx and getattr(c, "in_transaction", False):
                            try:
                                c.rollback()
                            except sqlite3.Error:
                                pass

                    cleanups.append(_rollback_sp)

                if counter_cb is not None or readonly:
                    def _sqlite_trace(stmt: str) -> None:
                        if _is_internal_savepoint_sql(stmt):
                            return
                        if readonly:
                            _enforce_sql_write_guard(stmt, backend="SQLite")
                        if counter_cb is not None:
                            counter_cb(stmt)

                    obj.set_trace_callback(_sqlite_trace)

                    def _clear_trace(c: sqlite3.Connection = obj) -> None:
                        try:
                            c.set_trace_callback(None)
                        except sqlite3.Error:
                            pass

                    cleanups.append(_clear_trace)
            return obj

        if _is_bigquery_client(obj):
            return _BigQueryClientProxy(obj, counter_cb)

        if _is_sqlalchemy_session(obj):
            oid = id(obj)
            if oid not in seen_ids:
                seen_ids.add(oid)
                try:
                    from sqlalchemy import event as sa_event

                    bind = obj.get_bind()
                    engine = getattr(bind, "engine", bind)
                    if engine is not None:
                        def _sa_listener(_conn: Any, _cursor: Any, statement: str, _params: Any, _ctx: Any, _execmany: Any) -> None:
                            if _is_internal_savepoint_sql(statement):
                                return
                            _enforce_sql_write_guard(statement, backend="SQLAlchemy")
                            if counter_cb is not None:
                                counter_cb(statement)

                        sa_event.listen(engine, "before_cursor_execute", _sa_listener)

                        def _rm_sa(eng: Any = engine, fn: Any = _sa_listener) -> None:
                            try:
                                sa_event.remove(eng, "before_cursor_execute", fn)
                            except Exception:
                                pass

                        cleanups.append(_rm_sa)
                except Exception:
                    pass

                orig_commit = getattr(obj, "commit", None)
                if not _env_truthy("BENCHGATE_ALLOW_DB_COMMIT") and callable(orig_commit):
                    orig_flush = obj.flush
                    obj.commit = orig_flush

                    def _restore_commit(s: Any = obj, oc: Any = orig_commit) -> None:
                        try:
                            s.commit = oc
                        except Exception:
                            pass

                    cleanups.append(_restore_commit)

                def _rb_session(s: Any = obj) -> None:
                    try:
                        s.rollback()
                    except Exception:
                        pass

                cleanups.append(_rb_session)
            return obj

        if _is_sqlalchemy_conn_or_engine(obj):
            oid = id(obj)
            if oid not in seen_ids:
                seen_ids.add(oid)
                try:
                    from sqlalchemy import event as sa_event

                    engine = getattr(obj, "engine", obj)
                    if engine is not None:
                        def _sa_listener(_conn: Any, _cursor: Any, statement: str, _params: Any, _ctx: Any, _execmany: Any) -> None:
                            if _is_internal_savepoint_sql(statement):
                                return
                            _enforce_sql_write_guard(statement, backend="SQLAlchemy")
                            if counter_cb is not None:
                                counter_cb(statement)

                        sa_event.listen(engine, "before_cursor_execute", _sa_listener)

                        def _rm_sa(eng: Any = engine, fn: Any = _sa_listener) -> None:
                            try:
                                sa_event.remove(eng, "before_cursor_execute", fn)
                            except Exception:
                                pass

                        cleanups.append(_rm_sa)
                except Exception:
                    pass

                orig_commit = getattr(obj, "commit", None)
                if not _env_truthy("BENCHGATE_ALLOW_DB_COMMIT") and callable(orig_commit):
                    obj.commit = lambda: None

                    def _restore_conn_commit(c: Any = obj, oc: Any = orig_commit) -> None:
                        try:
                            c.commit = oc
                        except Exception:
                            pass

                    cleanups.append(_restore_conn_commit)

                rb = getattr(obj, "rollback", None)
                if callable(rb):
                    def _rb_conn(c: Any = obj) -> None:
                        try:
                            c.rollback()
                        except Exception:
                            pass

                    cleanups.append(_rb_conn)
            return obj

        if _is_pep249_conn(obj):
            oid = id(obj)
            if oid not in seen_ids:
                seen_ids.add(oid)

                def _rb_pep249(c: Any = obj) -> None:
                    try:
                        c.rollback()
                    except Exception:
                        pass

                cleanups.append(_rb_pep249)
            return _DBAPIConnectionProxy(obj, counter_cb)

        return obj

    try:
        wrapped_args = tuple(_wrap_obj(a) for a in args)
        wrapped_kwargs = {k: _wrap_obj(v) for k, v in kwargs.items()}
        yield wrapped_args, wrapped_kwargs
    finally:
        for fn_cleanup in reversed(cleanups):
            fn_cleanup()


def _normalize_factory_output(raw: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Normalize input_factory return value into (args, kwargs)."""
    if isinstance(raw, dict) and ("args" in raw or "kwargs" in raw):
        return tuple(raw.get("args", ())), dict(raw.get("kwargs", {}))
    if isinstance(raw, tuple):
        return raw, {}
    return (raw,), {}


def _build_edge_case_call(
    fn: Any,
    ec_inputs: Any,
    repo_root: Path,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Convert serialized EdgeCase.inputs into (args, kwargs) for `fn`."""
    if isinstance(ec_inputs, dict):
        if "args" in ec_inputs or "kwargs" in ec_inputs:
            return tuple(ec_inputs.get("args", ())), dict(ec_inputs.get("kwargs", {}))
        if "sql_user_ids" in ec_inputs:
            db_path = repo_root / "db.py"
            db_mod = _load_module_from_path("_bg_edge_db", db_path)
            conn = db_mod.seed_db(":memory:")
            return (conn, list(ec_inputs["sql_user_ids"])), {}
        if "numpy_array" in ec_inputs:
            import numpy as np

            return (np.array(ec_inputs["numpy_array"], dtype=np.float64),), {}
        if "dataframe" in ec_inputs:
            import pandas as pd

            return (pd.DataFrame(ec_inputs["dataframe"]),), {}
        if "records" in ec_inputs:
            return (copy.deepcopy(ec_inputs["records"]),), {}

        # Match kwargs to function parameters if possible
        sig = inspect.signature(fn)
        param_names = set(sig.parameters.keys())
        if ec_inputs and set(ec_inputs.keys()).issubset(param_names):
            return (), copy.deepcopy(ec_inputs)
        return (copy.deepcopy(ec_inputs),), {}

    sig = inspect.signature(fn)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if isinstance(ec_inputs, (list, tuple)) and len(params) > 1 and len(ec_inputs) == len(params):
        return tuple(copy.deepcopy(ec_inputs)), {}
    return (copy.deepcopy(ec_inputs),), {}


def _clone_call_args(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Clone mutable non-connection arguments so repeated runs never see mutated state."""
    cloned_args = []
    for a in args:
        if _is_db_resource(a):
            cloned_args.append(a)
        elif hasattr(a, "copy") and callable(a.copy):
            try:
                cloned_args.append(a.copy())
            except Exception:
                cloned_args.append(a)
        else:
            cloned_args.append(a)
    cloned_kwargs = {}
    for k, v in kwargs.items():
        if _is_db_resource(v):
            cloned_kwargs[k] = v
        elif hasattr(v, "copy") and callable(v.copy):
            try:
                cloned_kwargs[k] = v.copy()
            except Exception:
                cloned_kwargs[k] = v
        else:
            cloned_kwargs[k] = v
    return tuple(cloned_args), cloned_kwargs


def _compare_outputs(baseline: Any, patched: Any, mode: str) -> tuple[bool, str]:
    """Compare baseline and patched outputs with detailed, actionable diagnostics."""
    if mode == "exact_records" or (
        mode == "exact"
        and isinstance(baseline, list)
        and baseline
        and isinstance(baseline[0], dict)
        and "user_id" in baseline[0]
    ):
        if not isinstance(patched, list):
            return False, f"Expected list[dict], got {type(patched).__name__}"
        if not isinstance(baseline, list):
            return (patched == baseline), "" if patched == baseline else "Output mismatch"

        b_by_id = {r.get("user_id"): r for r in baseline if isinstance(r, dict) and "user_id" in r}
        p_by_id = {r.get("user_id"): r for r in patched if isinstance(r, dict) and "user_id" in r}

        if b_by_id and len(b_by_id) == len(baseline):
            missing = sorted(set(b_by_id) - set(p_by_id))
            extra = sorted(set(p_by_id) - set(b_by_id))
            if missing:
                if len(missing) > 4:
                    span = f"{missing[0]}..{missing[-1]}"
                else:
                    span = ", ".join(str(x) for x in missing)
                hint = ""
                if all(b_by_id[uid].get("order_count") == 0 for uid in missing):
                    hint = (
                        " — likely INNER JOIN dropped zero-order users; "
                        "use LEFT JOIN + COALESCE + COUNT(DISTINCT o.id)"
                    )
                return (
                    False,
                    f"Missing {len(missing)} users in output (user_ids {span}; "
                    f"expected {len(baseline)} records, got {len(patched)}){hint}",
                )
            if extra:
                return False, f"Unexpected extra user_ids in output: {extra[:10]}"

            # Check per-record values
            for uid, b_rec in b_by_id.items():
                p_rec = p_by_id[uid]
                if p_rec != b_rec:
                    if (
                        "order_count" in b_rec
                        and "order_count" in p_rec
                        and p_rec["order_count"] > b_rec["order_count"]
                    ):
                        return (
                            False,
                            f"Inflated order_count for user_id={uid}: expected {b_rec['order_count']}, "
                            f"got {p_rec['order_count']} (likely COUNT(o.id) instead of COUNT(DISTINCT o.id) across joined order_items)",
                        )
                    return (
                        False,
                        f"Record mismatch for user_id={uid}: expected {b_rec}, got {p_rec}",
                    )

        if len(patched) != len(baseline):
            return False, f"Length mismatch: expected {len(baseline)}, got {len(patched)}"
        if patched != baseline:
            for idx, (b_item, p_item) in enumerate(zip(baseline, patched)):
                if b_item != p_item:
                    return (
                        False,
                        f"Order/value mismatch at index {idx}: expected {b_item}, got {p_item}",
                    )
        return True, ""

    if mode == "allclose":
        import numpy as np

        b_arr = np.asarray(baseline, dtype=np.float64)
        p_arr = np.asarray(patched, dtype=np.float64)
        if b_arr.shape != p_arr.shape:
            return False, f"Shape mismatch: expected {b_arr.shape}, got {p_arr.shape}"
        if b_arr.size == 0 and p_arr.size == 0:
            return True, ""
        if not np.allclose(p_arr, b_arr, rtol=1e-6, atol=1e-8, equal_nan=True):
            diff = np.abs(p_arr - b_arr)
            worst_idx = int(np.argmax(diff))
            return (
                False,
                f"Numerical mismatch (allclose rtol=1e-6, atol=1e-8 failed): "
                f"max_abs_diff={float(diff.flat[worst_idx]):.6g} at index {worst_idx} "
                f"(expected {float(b_arr.flat[worst_idx]):.6g}, got {float(p_arr.flat[worst_idx]):.6g})",
            )
        return True, ""

    if mode in ("json", "json_equal"):
        if not isinstance(patched, str):
            return False, f"Expected JSON str, got {type(patched).__name__}"
        try:
            b_obj = json.loads(baseline)
            p_obj = json.loads(patched)
        except Exception as exc:
            return False, f"Invalid JSON output: {exc}"
        if b_obj != p_obj:
            if isinstance(b_obj, list) and isinstance(p_obj, list):
                if len(b_obj) != len(p_obj):
                    return False, f"JSON list length mismatch: expected {len(b_obj)}, got {len(p_obj)}"
                for idx, (bi, pi) in enumerate(zip(b_obj, p_obj)):
                    if bi != pi:
                        return False, f"JSON mismatch at index {idx}: expected {bi}, got {pi}"
            return False, "Parsed JSON payload does not match baseline"
        return True, ""

    # Default: exact equality
    try:
        if patched == baseline:
            return True, ""
    except Exception:
        pass
    return False, f"Output mismatch: expected {repr(baseline)[:200]}, got {repr(patched)[:200]}"


def _run_benchmark(
    fn: Any,
    input_factory: Any | None,
    fallback_edge_inputs: Any | None,
    repo_root: Path,
    runs: int,
    warmup: int,
) -> tuple[dict[str, Any], Any]:
    """Run warmup + timed iterations, SQL trace count, and peak memory measurement."""
    if input_factory is not None:
        args, kwargs = _normalize_factory_output(input_factory())
    elif fallback_edge_inputs is not None:
        args, kwargs = _build_edge_case_call(fn, fallback_edge_inputs, repo_root)
    else:
        args, kwargs = (), {}

    # Measure SQL query count on a fresh or rollback-isolated DB resource (if applicable)
    sql_query_count: int | None = None
    if _has_any_db_arg(args, kwargs):
        if input_factory is not None:
            sql_args, sql_kwargs = _normalize_factory_output(input_factory())
        else:
            sql_args, sql_kwargs = args, kwargs
        q_count = 0

        def _inc_query(_stmt: str) -> None:
            nonlocal q_count
            q_count += 1

        with _isolated_db_call(sql_args, sql_kwargs, counter_cb=_inc_query) as (w_args, w_kwargs):
            fn(*w_args, **w_kwargs)
        sql_query_count = q_count
        if sql_args is not args or sql_kwargs is not kwargs:
            for item in (*sql_args, *sql_kwargs.values()):
                if _is_db_resource(item) and not _is_bigquery_client(item):
                    close_fn = getattr(item, "close", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass

    # Warmup (adaptive cap for very slow baselines)
    last_output: Any = None
    warmup_start = time.perf_counter()
    actual_warmup = 0
    for i in range(max(1, warmup)):
        c_args, c_kwargs = _clone_call_args(args, kwargs)
        with _isolated_db_call(c_args, c_kwargs) as (w_args, w_kwargs):
            last_output = fn(*w_args, **w_kwargs)
        actual_warmup += 1
        if i >= 0 and (time.perf_counter() - warmup_start) > 4.0:
            break

    # Timed runs (adaptive wall-clock cap after >= 3 samples; DB savepoint/rollback outside timer!)
    samples_ms: list[float] = []
    timed_start = time.perf_counter()
    for _ in range(max(1, runs)):
        c_args, c_kwargs = _clone_call_args(args, kwargs)
        with _isolated_db_call(c_args, c_kwargs) as (w_args, w_kwargs):
            t0 = time.perf_counter_ns()
            last_output = fn(*w_args, **w_kwargs)
            t1 = time.perf_counter_ns()
        samples_ms.append((t1 - t0) / 1_000_000.0)
        if len(samples_ms) >= 3 and (time.perf_counter() - timed_start) > 10.0:
            break

    # Peak memory on a single dedicated run
    peak_kb: float | None = None
    try:
        tracemalloc.start()
        c_args, c_kwargs = _clone_call_args(args, kwargs)
        with _isolated_db_call(c_args, c_kwargs) as (w_args, w_kwargs):
            fn(*w_args, **w_kwargs)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_kb = round(peak_bytes / 1024.0, 2)
    except Exception:
        try:
            tracemalloc.stop()
        except Exception:
            pass

    stats = _compute_percentiles(samples_ms)
    metrics = {
        **stats,
        "runs": len(samples_ms),
        "warmup": actual_warmup,
        "sql_query_count": sql_query_count,
        "peak_memory_kb": peak_kb,
    }
    return metrics, last_output


def _mode_discover(payload: dict[str, Any]) -> dict[str, Any]:
    repo_root = Path(payload["repo_root"]).resolve()
    entrypoint = payload["entrypoint"]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    entry_fn = _resolve_callable(repo_root, entrypoint)
    profiler = cProfile.Profile()
    profiler.enable()
    entry_fn()
    profiler.disable()

    ps = pstats.Stats(profiler)
    total_tt = max(ps.total_tt, 1e-9)
    repo_prefix = str(repo_root)

    top_level_cache: dict[str, dict[str, tuple[int, int]]] = {}

    def _get_top_level_funcs(abs_path: str) -> dict[str, tuple[int, int]]:
        cached = top_level_cache.get(abs_path)
        if cached is not None:
            return cached
        mapping: dict[str, tuple[int, int]] = {}
        try:
            tree = ast.parse(Path(abs_path).read_text(encoding="utf-8", errors="replace"))
            for stmt in tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not stmt.name.startswith("_"):
                    start = stmt.decorator_list[0].lineno if stmt.decorator_list else stmt.lineno
                    end = stmt.end_lineno or stmt.lineno
                    mapping[stmt.name] = (start, end)
        except Exception:
            pass
        top_level_cache[abs_path] = mapping
        return mapping

    hotspots: list[dict[str, Any]] = []
    for (filename, lineno, func_name), (cc, nc, tt, ct, _callers) in ps.stats.items():
        if func_name.startswith("<") or func_name.startswith("_"):
            continue
        try:
            resolved = str(Path(filename).resolve())
        except Exception:
            continue
        if not resolved.startswith(repo_prefix):
            continue
        rel = Path(resolved).relative_to(repo_root).as_posix()
        # Skip workload harness / test / db seed helpers in discovery ranking
        if rel.startswith("tests/") or rel.endswith("workload.py") or func_name in ("seed_db", "run_full_workload"):
            continue
        if rel.startswith("_baseline/") or "/_baseline/" in rel:
            continue
        # Only emit genuine module-level functions whose AST span contains `lineno`
        top_funcs = _get_top_level_funcs(resolved)
        span = top_funcs.get(func_name)
        if span is None or not (span[0] - 2 <= int(lineno) <= span[1]):
            continue
        hotspots.append(
            {
                "name": func_name,
                "file_path": rel,
                "language": "python",
                "lineno": int(lineno),
                "tottime_ms": round(tt * 1000.0, 3),
                "cumtime_ms": round(ct * 1000.0, 3),
                "ncalls": int(nc),
                "pct_total": round((ct / total_tt) * 100.0, 2),
            }
        )

    hotspots.sort(key=lambda h: (h["tottime_ms"], h["cumtime_ms"]), reverse=True)
    return {"ok": True, "hotspots": hotspots[:20]}


def _compare_recursive(baseline: Any, patched: Any, path: str = "root") -> tuple[bool, str]:
    """Recursively compare arbitrary Python return values (dicts of floats, lists, tuples, sets, ndarrays, primitives)."""
    # NumPy ndarray duck-typing
    if hasattr(baseline, "shape") and hasattr(baseline, "dtype") and hasattr(patched, "shape"):
        import numpy as np

        b_arr = np.asarray(baseline)
        p_arr = np.asarray(patched)
        if b_arr.shape != p_arr.shape:
            return False, f"Shape mismatch at {path}: expected {b_arr.shape}, got {p_arr.shape}"
        if np.issubdtype(b_arr.dtype, np.number) and np.issubdtype(p_arr.dtype, np.number):
            if b_arr.size == 0 and p_arr.size == 0:
                return True, ""
            if not np.allclose(p_arr, b_arr, rtol=1e-6, atol=1e-8, equal_nan=True):
                return False, f"Array mismatch at {path} (allclose failed)"
            return True, ""
        if np.array_equal(b_arr, p_arr):
            return True, ""
        return False, f"Array equality mismatch at {path}"

    if isinstance(baseline, bool) or isinstance(patched, bool):
        if type(baseline) is type(patched) and baseline == patched:
            return True, ""
        return False, f"Bool mismatch at {path}: expected {baseline!r}, got {patched!r}"

    if isinstance(baseline, (int, float)) and isinstance(patched, (int, float)):
        bf, pf = float(baseline), float(patched)
        if math.isnan(bf) and math.isnan(pf):
            return True, ""
        if math.isclose(pf, bf, rel_tol=1e-6, abs_tol=1e-8):
            return True, ""
        return False, f"Numeric mismatch at {path}: expected {baseline!r}, got {patched!r}"

    if isinstance(baseline, dict) and isinstance(patched, dict):
        if len(baseline) != len(patched) or set(baseline.keys()) != set(patched.keys()):
            missing = list(set(baseline.keys()) - set(patched.keys()))[:5]
            extra = list(set(patched.keys()) - set(baseline.keys()))[:5]
            return False, f"Dict key mismatch at {path}: missing={missing}, extra={extra}"
        for k, bv in baseline.items():
            ok, msg = _compare_recursive(bv, patched[k], f"{path}[{k!r}]")
            if not ok:
                return False, msg
        return True, ""

    if isinstance(baseline, (list, tuple)) and isinstance(patched, (list, tuple)):
        if type(baseline) is not type(patched):
            return False, f"Sequence type mismatch at {path}: expected {type(baseline).__name__}, got {type(patched).__name__}"
        if len(baseline) != len(patched):
            return False, f"Length mismatch at {path}: expected {len(baseline)}, got {len(patched)}"
        for idx, (bv, pv) in enumerate(zip(baseline, patched)):
            ok, msg = _compare_recursive(bv, pv, f"{path}[{idx}]")
            if not ok:
                return False, msg
        return True, ""

    if isinstance(baseline, (set, frozenset)) and isinstance(patched, (set, frozenset)):
        if baseline == patched:
            return True, ""
        return False, f"Set mismatch at {path}: expected len={len(baseline)}, got len={len(patched)}"

    try:
        if patched == baseline:
            return True, ""
    except Exception:
        pass

    # Handle custom-class instances reloaded across repo_root vs sandbox_root
    if (
        type(baseline).__module__ == type(patched).__module__
        and type(baseline).__qualname__ == type(patched).__qualname__
        and hasattr(baseline, "__dict__")
        and hasattr(patched, "__dict__")
    ):
        return _compare_recursive(vars(baseline), vars(patched), f"{path}.__dict__")

    return False, f"Value mismatch at {path}: expected {repr(baseline)[:160]}, got {repr(patched)[:160]}"


def _run_workload_interception(
    target_mod: Any,
    func_name: str,
    ep_fn: Any,
    entrypoint_label: str,
    runs: int,
    warmup: int,
) -> tuple[dict[str, Any], list[Any]]:
    """Intercept all live references to `orig_fn` across `sys.modules` and time ONLY `orig_fn` during `ep_fn()`."""
    orig_fn = getattr(target_mod, func_name)

    samples_ms: list[float] = []
    captured_outputs: list[Any] = []
    record_timing = False
    record_outputs = False
    record_sql = False
    traced_sql_count = 0
    saw_db = False
    active_depth = 0

    def _inc_wl_sql(_stmt: str) -> None:
        nonlocal traced_sql_count
        traced_sql_count += 1

    @functools.wraps(orig_fn)
    def _intercepted(*args: Any, **kwargs: Any) -> Any:
        nonlocal active_depth, saw_db
        if active_depth > 0:
            return orig_fn(*args, **kwargs)
        active_depth += 1
        try:
            use_db_iso = _has_any_db_arg(args, kwargs)
            if use_db_iso and record_sql:
                saw_db = True
            sql_cb = _inc_wl_sql if record_sql else None
            with _isolated_db_call(args, kwargs, counter_cb=sql_cb) as (w_args, w_kwargs):
                if record_timing:
                    t0 = time.perf_counter_ns()
                    res = orig_fn(*w_args, **w_kwargs)
                    if inspect.isgenerator(res):
                        items = list(res)
                        t1 = time.perf_counter_ns()
                        samples_ms.append((t1 - t0) / 1_000_000.0)
                        if record_outputs:
                            try:
                                captured_outputs.append(copy.deepcopy(items))
                            except Exception:
                                captured_outputs.append(items)
                        return iter(items)
                    t1 = time.perf_counter_ns()
                    samples_ms.append((t1 - t0) / 1_000_000.0)
                else:
                    res = orig_fn(*w_args, **w_kwargs)
                    if inspect.isgenerator(res):
                        items = list(res)
                        if record_outputs:
                            try:
                                captured_outputs.append(copy.deepcopy(items))
                            except Exception:
                                captured_outputs.append(items)
                        return iter(items)
            if record_outputs:
                try:
                    captured_outputs.append(copy.deepcopy(res))
                except Exception:
                    captured_outputs.append(res)
            return res
        finally:
            active_depth -= 1

    # Rebind every module attribute pointing to orig_fn (handles `from pkg import fn` & re-exports)
    rebound: list[tuple[Any, str, Any]] = []
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        try:
            mod_dict = vars(mod)
        except TypeError:
            continue
        for attr_name, attr_val in list(mod_dict.items()):
            if attr_val is orig_fn:
                try:
                    setattr(mod, attr_name, _intercepted)
                    rebound.append((mod, attr_name, orig_fn))
                except Exception:
                    continue

    # Ensure target_mod itself is definitely rebound
    if getattr(target_mod, func_name, None) is not _intercepted:
        setattr(target_mod, func_name, _intercepted)
        rebound.append((target_mod, func_name, orig_fn))

    try:
        # Warmup iterations
        w_start = time.perf_counter()
        actual_warmup = 0
        for _ in range(max(1, warmup)):
            ep_fn()
            actual_warmup += 1
            if (time.perf_counter() - w_start) > 4.0:
                break

        # Timed iterations (adaptive 12s wall-clock cap after >= 3 workload runs)
        record_timing = True
        t_start = time.perf_counter()
        target_iters = max(1, runs)
        for idx in range(target_iters):
            ep_fn()
            elapsed = time.perf_counter() - t_start
            if idx + 1 >= 3 and elapsed > 12.0:
                break
            if len(samples_ms) >= target_iters and idx + 1 >= 3 and elapsed > 4.0:
                break

        # Final capture pass (captures return values & DB query count without timing overhead)
        record_timing = False
        record_outputs = True
        record_sql = True
        sa_global_cleanup = None
        if "sqlalchemy" in sys.modules:
            try:
                from sqlalchemy import event as sa_event
                from sqlalchemy.engine import Engine as sa_Engine

                def _global_sa_listener(_conn: Any, _cursor: Any, statement: str, _params: Any, _ctx: Any, _execmany: Any) -> None:
                    nonlocal saw_db
                    if active_depth <= 0 or _is_internal_savepoint_sql(statement):
                        return
                    saw_db = True
                    _enforce_sql_write_guard(statement, backend="SQLAlchemy")
                    _inc_wl_sql(statement)

                sa_event.listen(sa_Engine, "before_cursor_execute", _global_sa_listener)

                def _cleanup_global_sa() -> None:
                    try:
                        sa_event.remove(sa_Engine, "before_cursor_execute", _global_sa_listener)
                    except Exception:
                        pass

                sa_global_cleanup = _cleanup_global_sa
            except Exception:
                sa_global_cleanup = None
        try:
            ep_fn()
        finally:
            if sa_global_cleanup is not None:
                sa_global_cleanup()
            record_outputs = False
            record_sql = False

        if not samples_ms:
            raise RuntimeError(
                f"Target function '{func_name}' was not invoked during entrypoint '{entrypoint_label}'."
            )

        # Peak memory on single pass if fast enough
        peak_kb: float | None = None
        if (time.perf_counter() - t_start) < 6.0:
            try:
                tracemalloc.start()
                ep_fn()
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_kb = round(peak_bytes / 1024.0, 2)
            except Exception:
                try:
                    tracemalloc.stop()
                except Exception:
                    pass

        stats = _compute_percentiles(samples_ms)
        metrics = {
            **stats,
            "runs": len(samples_ms),
            "warmup": actual_warmup,
            "sql_query_count": traced_sql_count if saw_db else None,
            "peak_memory_kb": peak_kb,
        }
        return metrics, captured_outputs
    finally:
        for mod, attr_name, orig_val in rebound:
            try:
                setattr(mod, attr_name, orig_val)
            except Exception:
                pass


def _mode_baseline(payload: dict[str, Any]) -> dict[str, Any]:
    repo_root = Path(payload["repo_root"]).resolve()
    extra_pypath = payload.get("pythonpath") or []
    _configure_sys_path(repo_root, extra_pypath)

    file_path = repo_root / payload["file_path"]
    func_name = payload["func_name"]
    input_factory_str = payload.get("input_factory")
    entrypoint_str = payload.get("entrypoint")
    edge_cases = payload.get("edge_cases") or []
    runs = int(payload.get("runs", 50))
    warmup = int(payload.get("warmup", 5))
    snapshot_path = payload.get("snapshot_path")

    mod = _load_target_module(file_path, repo_root, "_bg_baseline_target")
    fn = getattr(mod, func_name)

    if input_factory_str is None and entrypoint_str:
        ep_fn = _resolve_callable(repo_root, entrypoint_str)
        metrics, output = _run_workload_interception(
            mod, func_name, ep_fn, entrypoint_str, runs=runs, warmup=warmup
        )
    else:
        factory = _resolve_callable(repo_root, input_factory_str) if input_factory_str else None
        fallback_inputs = edge_cases[0]["inputs"] if (factory is None and edge_cases) else None
        metrics, output = _run_benchmark(fn, factory, fallback_inputs, repo_root, runs, warmup)

    if snapshot_path:
        sp = Path(snapshot_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        with sp.open("wb") as fh:
            pickle.dump(output, fh)

    return {"ok": True, "metrics": metrics}


def _mode_verify(payload: dict[str, Any]) -> dict[str, Any]:
    repo_root = Path(payload["repo_root"]).resolve()
    sandbox_root = Path(payload["sandbox_root"]).resolve()
    extra_pypath = payload.get("pythonpath") or []
    file_rel = payload["file_path"]
    func_name = payload["func_name"]
    input_factory_str = payload.get("input_factory")
    entrypoint_str = payload.get("entrypoint")
    comparison_mode = payload.get("comparison_mode", "exact")
    edge_cases = payload.get("edge_cases") or []
    runs = int(payload.get("runs", 50))
    warmup = int(payload.get("warmup", 5))
    snapshot_path = payload.get("snapshot_path")

    # Mode A: Generic Workload-Interception Mode (real-world repos passing domain objects)
    if input_factory_str is None and entrypoint_str:
        _configure_sys_path(repo_root, extra_pypath)
        if snapshot_path and Path(snapshot_path).exists():
            with Path(snapshot_path).open("rb") as fh:
                baseline_outputs = pickle.load(fh)
        else:
            base_mod = _load_target_module(repo_root / file_rel, repo_root, "_bg_verify_base")
            base_ep = _resolve_callable(repo_root, entrypoint_str)
            _, baseline_outputs = _run_workload_interception(
                base_mod, func_name, base_ep, entrypoint_str, runs=1, warmup=1
            )

        _evict_modules_under(repo_root)
        _configure_sys_path(sandbox_root, extra_pypath, remove_root=repo_root)
        patched_mod = _load_target_module(sandbox_root / file_rel, sandbox_root, "_bg_verify_patched")
        patched_ep = _resolve_callable(sandbox_root, entrypoint_str)
        metrics, patched_outputs = _run_workload_interception(
            patched_mod, func_name, patched_ep, entrypoint_str, runs=runs, warmup=warmup
        )
        eq_ok, eq_err = _compare_recursive(baseline_outputs, patched_outputs, path="workload_outputs")
        return {
            "ok": True,
            "metrics": metrics,
            "equivalence_ok": eq_ok,
            "equivalence_error": eq_err,
            "edge_cases_ok": True,
            "edge_cases_run": 0,
            "edge_case_failures": [],
        }

    # Mode B: Input-factory or primitive edge-case differential mode
    _configure_sys_path(repo_root, extra_pypath)
    base_mod = _load_target_module(repo_root / file_rel, repo_root, "_bg_verify_base")
    base_fn = getattr(base_mod, func_name)
    base_factory = _resolve_callable(repo_root, input_factory_str) if input_factory_str else None
    fallback_inputs = edge_cases[0]["inputs"] if (base_factory is None and edge_cases) else None

    if snapshot_path and Path(snapshot_path).exists():
        with Path(snapshot_path).open("rb") as fh:
            baseline_output = pickle.load(fh)
    else:
        if base_factory is not None:
            b_args, b_kwargs = _normalize_factory_output(base_factory())
        elif fallback_inputs is not None:
            b_args, b_kwargs = _build_edge_case_call(base_fn, fallback_inputs, repo_root)
        else:
            b_args, b_kwargs = (), {}
        with _isolated_db_call(b_args, b_kwargs) as (wb_args, wb_kwargs):
            baseline_output = base_fn(*wb_args, **wb_kwargs)

    # Pre-compute baseline edge-case results before evicting repo_root modules
    baseline_edge_results: list[tuple[str, Any, Any]] = []
    for idx, ec in enumerate(edge_cases):
        ec_name = ec.get("name", f"edge_{idx}")
        ec_inputs = ec.get("inputs")
        try:
            b_args, b_kwargs = _build_edge_case_call(base_fn, ec_inputs, repo_root)
            with _isolated_db_call(b_args, b_kwargs) as (wb_args, wb_kwargs):
                b_res = base_fn(*wb_args, **wb_kwargs)
            baseline_edge_results.append((ec_name, ec_inputs, b_res))
        except Exception:
            continue

    _evict_modules_under(repo_root)
    _configure_sys_path(sandbox_root, extra_pypath, remove_root=repo_root)
    patched_mod = _load_target_module(sandbox_root / file_rel, sandbox_root, "_bg_verify_patched")
    patched_fn = getattr(patched_mod, func_name)
    patched_factory = _resolve_callable(sandbox_root, input_factory_str) if input_factory_str else None

    metrics, patched_output = _run_benchmark(
        patched_fn, patched_factory, fallback_inputs, sandbox_root, runs, warmup
    )
    eq_ok, eq_err = _compare_outputs(baseline_output, patched_output, comparison_mode)

    edge_failures: list[str] = []
    edge_cases_run = 0
    for ec_name, ec_inputs, b_res in baseline_edge_results:
        edge_cases_run += 1
        try:
            p_args, p_kwargs = _build_edge_case_call(patched_fn, ec_inputs, sandbox_root)
            with _isolated_db_call(p_args, p_kwargs) as (wp_args, wp_kwargs):
                p_res = patched_fn(*wp_args, **wp_kwargs)
        except Exception as exc:
            edge_failures.append(f"Edge case '{ec_name}' raised {type(exc).__name__}: {exc}")
            continue

        ok, msg = _compare_outputs(b_res, p_res, comparison_mode)
        if not ok:
            edge_failures.append(f"Edge case '{ec_name}': {msg}")

    return {
        "ok": True,
        "metrics": metrics,
        "equivalence_ok": eq_ok,
        "equivalence_error": eq_err,
        "edge_cases_ok": len(edge_failures) == 0,
        "edge_cases_run": edge_cases_run,
        "edge_case_failures": edge_failures,
    }


def main() -> None:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: _py_worker.py <args_json> <out_json>\n")
        sys.exit(2)

    args_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    payload = json.loads(args_path.read_text(encoding="utf-8"))
    mode = payload.get("mode")

    try:
        if mode == "discover":
            result = _mode_discover(payload)
        elif mode == "baseline":
            result = _mode_baseline(payload)
        elif mode == "verify":
            result = _mode_verify(payload)
        else:
            result = {"ok": False, "error": f"Unknown mode: {mode}"}
    except Exception as exc:
        result = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    out_path.write_text(json.dumps(result, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
