"""Refuse to sweep from a node that cannot see the GPU-join series.

    sgpu sweep preflight

Exits 0 if a sweep would see anything, 1 if it would not.
"""

import importlib.metadata
import json
import os
import sys
import time

from sgpu import _cliutil
from sgpu.scope import config, dcgm
from sgpu.scope.prometheus import client_from_config

from . import operator_gate

_PIPE_CLOSED = False


def _say(text: str) -> None:
    """Flushed per line, so a closed pipe is caught here rather than at shutdown."""
    global _PIPE_CLOSED
    if _PIPE_CLOSED:
        return
    try:
        print(text, flush=True)
    except BrokenPipeError:
        _PIPE_CLOSED = True


def resolve() -> config.Config:
    """Load the measurement configuration and install it for the rest of the process."""
    cfg = config.load_config()
    config.set_config(cfg)
    return cfg


def installed() -> tuple[str, str]:
    """``(import path, version and commit)`` of the running copy of sgpu."""
    from sgpu import scope

    where = os.path.dirname(getattr(scope, "__file__", "") or "") or "?"
    try:
        version = importlib.metadata.version("sgpu-tools")
        raw = importlib.metadata.distribution("sgpu-tools").read_text("direct_url.json")
        commit = (json.loads(raw or "{}").get("vcs_info") or {}).get("commit_id", "")[:12]
        return where, ("%s, commit %s" % (version, commit)) if commit else version
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError, AttributeError):
        return where, "?"


def scrub(text: str, url: str | None = None) -> str:
    """Redacts the known URL, then any userinfo; ``requests`` echoes full URLs in its errors."""
    if url:
        text = text.replace(url, config.redact_url(url))
    return _cliutil.redact_credentials(text)


def describe(cfg: config.Config) -> None:
    _say("its config : %s" % (cfg.source_path or "<none: built-in defaults>"))
    try:
        url, period = config.resolve_prometheus(cfg)
    except Exception as exc:
        _say("endpoint   : not resolved: %s" % scrub(str(exc)))
    else:
        _say("endpoint   : %s" % config.redact_url(url))
        _say("             from %s, scrape %ds" % (config.endpoint_source(cfg), period))
    _say("measuring  : window %s, workers %d, up to %g queries/s"
         % (cfg.defaults.verdict_window, cfg.defaults.workers, cfg.max_queries_per_second))


def probe(cfg: config.Config) -> int:
    """0 when Prometheus answers and some configured source gives cards to jobs, else 1.

    The sources are those collection reads (see :func:`dcgm.ownership_sources`), tried in turn:
    a site whose DCGM series carry the job as a label needs no job join.
    """
    sources = dcgm.ownership_sources()
    url = ""
    try:
        url = config.resolve_prometheus(cfg)[0]
    except Exception:
        url = ""
    found, named = [], ""
    try:
        client = client_from_config(cfg, 30)
        client.limiter = None
        for named, selector in sources:
            found = client.query(selector, time.time(), 30)
            if found:
                break
    except ImportError as exc:
        print("prometheus : sgpu cannot query: %s" % exc, file=sys.stderr)
        print("preflight: a package sgpu needs to query Prometheus is missing from this "
              "environment. Install sgpu with its dependencies. Refusing to run.",
              file=sys.stderr)
        return 1
    except Exception as exc:
        print("prometheus : unreachable: %s" % scrub(str(exc), url), file=sys.stderr)
        print("preflight: a sweep from here would report every job as no-data, which reads"
              " exactly like a healthy cluster. Refusing to run.", file=sys.stderr)
        print("preflight: `sgpu scope probe` diagnoses the endpoint, Slurm and jobstats"
              " together.", file=sys.stderr)
        return 1
    if not found:
        tried = " and ".join(name for name, _selector in sources)
        print("prometheus : reachable, but %s" % ("%s returned no series" % tried if tried else
                                                  "no job join or job label is configured"),
              file=sys.stderr)
        print("preflight: nothing could be joined to a job, so every job would read as"
              " no-data. Refusing to run. Try `sgpu scope probe`.", file=sys.stderr)
        return 1
    _say("prometheus : reachable, %d cards reporting via %s" % (len(found), named))
    return 0


def check(cfg: config.Config | None = None) -> tuple[int, config.Config | None]:
    """Returns ``(exit status, config used)``, so a round measures with the config it reported."""
    where, what = installed()
    _say("sgpu       : %s  (%s)" % (where, what))
    _say(operator_gate.describe())

    try:
        cfg = resolve() if cfg is None else cfg
    except Exception as exc:
        print("its config : not loaded: %s" % scrub(str(exc)), file=sys.stderr)
        print("preflight: the measurement configuration could not be resolved, so nothing here "
              "knows what to measure. `sgpu scope config` shows what it reads. Refusing to run.",
              file=sys.stderr)
        return 1, None
    describe(cfg)
    return probe(cfg), cfg


def main(argv=None) -> int:
    """Answers ``--help`` without running the probe."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    return check()[0]
