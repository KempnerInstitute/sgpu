from __future__ import annotations

import dataclasses
import importlib
import inspect
import os
import sys

from sgpu import _cliutil

REQUIRED: tuple[tuple[str, str], ...] = (
    ("sgpu.scope.config", "load_config"),
    ("sgpu.scope.select", "Request"),
    ("sgpu.scope.select", "emit_timeseries"),
    ("sgpu.scope.plot", "parse_csv"),
    ("sgpu.scope.report", "RenderOptions"),
    ("sgpu.scope.report", "classify_units"),
    ("sgpu.scope.plot", "grade"),
)

KEYWORDS: tuple[tuple[str, str, str], ...] = (
    ("sgpu.scope.select", "emit_timeseries", "out"),
    ("sgpu.scope.select", "emit_timeseries", "options"),
    ("sgpu.scope.select", "emit_timeseries", "specs"),
    ("sgpu.scope.select", "emit_timeseries", "failed"),
    ("sgpu.scope.report", "classify_units", "level"),
    ("sgpu.scope.report", "classify_units", "failed"),
)

OPTION_FIELDS: tuple[str, ...] = ("combined", "window", "cgroup_specs", "csv", "header")

CONFIG_FIELDS: tuple[tuple[str, ...], ...] = (
    ("metrics", "timeseries"),
    ("metrics", "extended"),
    ("metrics", "host_timeseries"),
    ("metrics", "host_extended"),
)


def missing_surfaces() -> list[str]:
    problems: list[str] = []

    for module_name, attribute in REQUIRED:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            problems.append("cannot import %s (%s: %s)"
                            % (module_name, type(exc).__name__, exc))
            continue
        if not hasattr(module, attribute):
            problems.append("%s has no %s" % (module_name, attribute))

    for module_name, function_name, keyword in KEYWORDS:
        try:
            module = importlib.import_module(module_name)
            function = getattr(module, function_name)
            params = inspect.signature(function).parameters
        except Exception as exc:
            problems.append("cannot inspect %s.%s (%s)" % (module_name, function_name, exc))
            continue
        if keyword not in params:
            problems.append("%s.%s does not take %s="
                            % (module_name, function_name, keyword))

    try:
        from sgpu.scope.report import RenderOptions
        fields = {f.name for f in dataclasses.fields(RenderOptions)}
        for name in OPTION_FIELDS:
            if name not in fields:
                problems.append("sgpu.scope.report.RenderOptions has no %s field" % name)
    except Exception as exc:
        problems.append("cannot read RenderOptions fields (%s)" % exc)

    try:
        from sgpu.scope import config as jconfig
        cfg = jconfig.load_config()
        for path in CONFIG_FIELDS:
            holder, attribute = cfg, None
            for attribute in path:
                if not hasattr(holder, attribute):
                    problems.append("sgpu scope config has no %s" % ".".join(path))
                    break
                holder = getattr(holder, attribute)
    except Exception as exc:
        problems.append("cannot load sgpu scope config (%s: %s)" % (type(exc).__name__, exc))

    return problems


def scrub(text: str) -> str:
    return _cliutil.redact_credentials(text)


def describe() -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    try:
        from sgpu import scope as jobscope
        rows.append(("sgpu scope path", getattr(jobscope, "__file__", "?") or "?"))
        rows.append(("sgpu scope version", str(getattr(jobscope, "__version__", "?"))))
    except Exception as exc:
        rows.append(("sgpu scope", "NOT IMPORTABLE (%s: %s)" % (type(exc).__name__, exc)))
        return rows

    try:
        from sgpu.scope import config as jconfig
        resolved = jconfig.resolve_config_path() if hasattr(
            jconfig, "resolve_config_path") else None
        if resolved and not os.path.isfile(str(resolved)):
            rows.append(("sgpu scope config", "%s (absent; built-in defaults)" % resolved))
        else:
            rows.append(("sgpu scope config", str(resolved or "(built-in defaults)")))
        cfg = jconfig.load_config()

        try:
            url, _period = jconfig.resolve_prometheus(cfg)
            source = jconfig.endpoint_source(cfg) if hasattr(
                jconfig, "endpoint_source") else ""
            rows.append(("prometheus", scrub(url) + (" (from %s)" % source if source else "")))
        except Exception as exc:
            rows.append(("prometheus", "UNRESOLVED; a live fetch will fail (%s)"
                         % str(exc).splitlines()[0]))

        rate = getattr(cfg, "max_queries_per_second", None)
        if rate is not None:
            rows.append(("max queries/sec", str(rate)))

        metrics = getattr(cfg, "metrics", None)
        if metrics is not None:
            rows.append(("[metrics] timeseries",
                         "%d specs" % len(getattr(metrics, "timeseries", ()))))

    except Exception as exc:
        rows.append(("sgpu scope config", "UNRESOLVED (%s: %s)" % (type(exc).__name__, exc)))

    return rows


def run(view_config: str | None = None) -> int:
    """``view_config`` names view.toml alone; the measurement layer finds scope.toml itself."""
    from sgpu.view import settings
    print("%-20s %s" % ("sgpu view config", _cliutil.redact_value(
        settings.find_config(view_config) or "(none; built-in defaults)")))
    for label, value in describe():
        print("%-20s %s" % (label, _cliutil.redact_path(value)))

    problems = missing_surfaces()
    if problems:
        print("", file=sys.stderr)
        print("sgpu view cannot run against this measurement layer:", file=sys.stderr)
        for problem in problems:
            print("  - %s" % problem, file=sys.stderr)
        print("", file=sys.stderr)
        return 1

    print("%-20s %s" % ("surfaces", "all %d present"
                          % (len(REQUIRED) + len(KEYWORDS) + len(OPTION_FIELDS)
                             + len(CONFIG_FIELDS))))
    return 0


def main(argv: list[str] | None = None) -> int:
    from sgpu.view import cli
    return cli.invoke(argv, command="preflight")
