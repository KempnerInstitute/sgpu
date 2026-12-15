import re
import sys

import click
import pytest
import typer.main

from sgpu.scope import cli, config, limits, plot
from sgpu.scope import select as select_mod
from sgpu.scope.cli import main
from sgpu.scope.slurm import JobRecord

from .conftest import DEFAULT_CONFIG, GPU_STATS, _reset_catalogs

PAGES = (
    ["running"],
    ["finished"],
    ["-p", "p1"],
    ["-u", "bob"],
    ["-a"],
    ["-j", "1"],
    ["running", "-j", "1"],
    ["finished", "-j", "1"],
    ["finished", "-D", "2"],
    ["finished", "-N", "3"],
    ["finished", "-S", "2026-07-15"],
    ["--runtime-avg"],
    ["--instant"],
    ["--per-node"],
    ["finished", "--per-gpu"],
    ["-j", "1", "--per-gpu"],
    ["finished", "--group"],
    ["--ts"],
    ["running", "--ts"],
    ["finished", "--ts", "--cpu"],
    ["-j", "1", "--ts", "--stats"],
    ["-j", "1", "--ts", "--eff"],
    ["-j", "1", "--plot_ts"],
    ["-j", "1", "--plot_ts_overlay"],
    ["-j", "1", "--verify"],
    ["--cpu"],
    ["--gpu"],
    ["finished", "--csv"],
    ["finished", "--no-dcgm"],
    ["finished", "--no-jobstats"],
)


@pytest.mark.parametrize("page", [
    ["running"], ["finished"], ["-j", "1"], ["--per-gpu"], ["--per-node"],
    ["--ts"], ["-j", "1", "--plot-ts"],
    ["-j", "1", "--ts", "--stats", "job"], ["-j", "1", "--ts", "--stats", "gpu"],
    ["-j", "1", "--verify"],
])
def test_json_follows_csv_in_table_help(page, capsys):
    hidden = _hidden_on(page, capsys)
    assert ("--json" in hidden) == ("--csv" in hidden)


SAMPLE = {
    "jobids_opt": "1", "days": "2", "lastn": "3", "starttime": "2026-07-15",
    "endtime": "2026-07-16", "min_elapsed": "5m", "partition": "p1", "user": "bob",
    "account": "acct", "state": "failed", "category": "wasteful", "nodename": "node01",
    "gpuid": "0",
    "gpu_source": "dcgm", "show": "account", "step": "30", "timeout": "5", "workers": "2",
    "max_time": "10m", "start": "2026-03-04",
}

SERIES = ("JOBID,USER,EPOCH,TIME,NODE,GPU,MODEL,GPU%,GMEM%\n"
          + "".join("1,alice,%d,2020-01-01T00:%02d:00,node01,0,H100,%d,%d\n"
                    % (1000 + 60 * t, t, 90 + t, 50 + t) for t in range(3)))

SERIES_READS = ("view", "combined", "nodename", "gpu_ids", "cgroup_specs", "window",
                "fresh_scrapes", "header", "uuids")

RUNNING_REQUEST_READS = ("mode", "jobids", "partition", "account", "user", "min_elapsed")

SERIES_REQUEST_READS = RUNNING_REQUEST_READS + (
    "days", "lastn", "starttime", "endtime", "state", "all_users", "no_store", "requery_empty",
    "start")


def _read(request, series):
    """What ``select.py`` reads of ``request``: a running selection reads its squeue filters
    (and, for a table, the average), a finished series its sacct filters and the archive
    switches, and a finished table everything."""
    if request.running:
        names = RUNNING_REQUEST_READS + (() if series else ("average",))
    elif series:
        names = SERIES_REQUEST_READS
    else:
        return request
    return {name: getattr(request, name) for name in names}


def _redundant(page, flag):
    """Hidden flags whose request the page already meets, so dropping them needs no note.

    A plain ``--ts`` is CSV already; CSV, a series and a verdict carry no efficiency bars; CSV,
    a plain series and a verdict carry no tint.
    """
    typed = set(page)
    series = bool({"--ts", "--plot_ts", "--plot_ts_overlay"} & typed)
    plain_csv = "--ts" in typed and not {"--stats", "--eff"} & typed
    untinted = plain_csv or bool({"--csv", "--verify"} & typed)
    return ((flag == "--csv" and plain_csv)
            or (flag == "--no-plot" and (series or bool({"--csv", "--verify"} & typed)))
            or (flag == "--no-color" and untinted))


def _names_the_default(page, flag):
    """Listed flags that only say the default out loud, so they change nothing."""
    typed = set(page)
    return ((flag == "--per-job" and not {"--per-node", "--per-gpu"} & typed)
            or flag == "--runtime-avg")


def _report_options():
    """``(flag, spellings, tokens)`` for every visible reporting option, with a valid value."""
    root = typer.main.get_command(cli.app)
    parent = click.Context(root, info_name="sgpu scope")
    command = root.get_command(parent, cli.RUNNING)
    ctx = click.Context(command, info_name=cli.RUNNING, parent=parent)
    out = []
    for param in command.get_params(ctx):
        if (param.param_type_name != "option" or param.hidden or param.is_eager
                or param.name == "config_path"):
            continue
        flag = cli._flag_name_of(param)
        bare = param.is_flag or param.name in cli._REPORT_TRI
        out.append((flag, set(param.opts),
                    [flag] if bare else [flag, SAMPLE[param.name]]))
    return out


def _hidden_on(page, capsys):
    with pytest.raises(SystemExit):
        main(list(page) + ["--help"])
    out = capsys.readouterr().out
    if "hiding " not in out:
        return set()
    footer = out[out.index("hiding "):].split(".\n")[0]
    return {flag.strip() for flag in footer.split(":", 1)[1].split(",")}


@pytest.fixture
def offline(monkeypatch):
    """The select layer and the chart replaced by recorders; what they are handed is the effect."""
    calls = []
    record = JobRecord(jobid="100", state="COMPLETED", name="train", runtime="01:00:00",
                       nodes="1", gpus=2, stats=GPU_STATS, start=1000, end=4600,
                       duration=3600, jobid_raw="100", cluster="odyssey", user="alice")

    def resolve(request, cfg, timeout, workers, specs, **kw):
        calls.append(("resolve", _read(request, False), cfg, timeout, workers, specs, kw,
                      limits.current().seconds))
        return select_mod.Resolved(context=[("User", "alice")],
                                   chunks=iter([(["100"], {"100": record}, {})]))

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        reads = {name: getattr(options, name) for name in SERIES_READS}
        calls.append(("emit", _read(request, True), cfg, timeout, workers, specs, step, reads))
        (out or sys.stdout).write(SERIES)
        return {}

    def chart(args, fobj=None):
        calls.append(("plot", dict(vars(args))))

    monkeypatch.setattr(cli, "resolve", resolve)
    monkeypatch.setattr(cli, "emit_timeseries", emit)
    monkeypatch.setattr(cli, "default_user", lambda: "alice")
    monkeypatch.setattr(plot, "run", chart)
    monkeypatch.setenv("FORCE_COLOR", "1")
    return calls


def _observe(argv, calls, capsys):
    """Exit status, output and what the select layer was handed, from a fresh configuration."""
    _reset_catalogs()
    config.set_config(DEFAULT_CONFIG)
    capsys.readouterr()
    del calls[:]
    try:
        main(list(argv))
        status = 0
    except SystemExit as exc:
        status = exc.code
    out = capsys.readouterr()
    return status, out.out, out.err, list(calls)


def _outcome(base, observed, flag):
    """``refused``, ``ignored`` (the run says so), ``used`` or ``unused``."""
    status, _out, err, _calls = observed
    if status:
        return "refused"
    spelled = re.escape(flag) + r"(?![\w-])"
    if re.search(r"ignoring [^\n]*" + spelled + "|" + spelled + " does not apply", err):
        return "ignored"
    return "used" if observed != base else "unused"


@pytest.mark.parametrize("page", PAGES, ids=" ".join)
def test_the_narrowed_help_hides_exactly_what_the_run_refuses_or_drops(page, offline, capsys):
    base = _observe(page, offline, capsys)
    assert base[0] == 0 and "ignoring" not in base[2], (page, base[2])
    hidden = _hidden_on(page, capsys)
    wrong = []
    for flag, spellings, tokens in _report_options():
        if spellings & set(page):
            continue
        outcome = _outcome(base, _observe(list(page) + tokens, offline, capsys), flag)
        if flag in hidden:
            fine = outcome != "used" and (outcome != "unused" or _redundant(page, flag))
        else:
            fine = outcome == "used" or (outcome == "unused"
                                         and _names_the_default(page, flag))
        if not fine:
            wrong.append("%s is %s but the run %s it"
                         % (flag, "hidden" if flag in hidden else "shown", outcome))
    assert not wrong, wrong


@pytest.mark.parametrize("argv,flag", [
    (["finished", "--step", "30"], "--step"),
    (["-j", "1", "--group"], "--group"),
    (["1", "--group"], "--group"),
    (["-p", "p1", "--group"], "--group"),
    (["finished", "--per-gpu", "--group"], "--group"),
    (["finished", "--csv", "--group"], "--group"),
    (["-j", "1", "--ts", "--explain"], "--explain"),
    (["finished", "--per-node", "--explain"], "--explain"),
    (["finished", "--csv", "--explain"], "--explain"),
    (["-j", "1", "--ts", "--show", "account"], "--show"),
    (["-j", "1", "--verify", "--show", "account"], "--show"),
    (["--cpu", "--gpu-source", "dcgm"], "--gpu-source"),
    (["running", "--no-store"], "--no-store"),
    (["-p", "p1", "--requery-empty"], "--requery-empty"),
    (["running", "1", "--no-store"], "--no-store"),
    (["--no-jobstats"], "--no-jobstats"),
    (["-j", "1", "--ts", "--no-jobstats"], "--no-jobstats"),
    (["-j", "1", "--ts", "--instant"], "--instant"),
    (["-j", "1", "--verify", "--runtime-avg"], "--runtime-avg"),
    (["--plot_ts", "--instant"], "--instant"),
])
def test_the_run_names_what_it_leaves_unused(argv, flag, offline, capsys):
    status, _out, err, _calls = _observe(argv, offline, capsys)
    assert status == 0 and "; ignoring %s\n" % flag in err, err


def test_job_ids_named_with_j_are_not_pooled():
    assert cli._group_by(cli.parse_argv(["-j", "1", "--group"])) == ()
    assert cli._group_by(cli.parse_argv(["finished", "--group"])) == ("partition",)


@pytest.mark.parametrize("page,flag", [
    (["--ts"], "--cpu"),
    (["-j", "1", "--plot_ts"], "--cpu"),
    (["finished"], "--nodename"),
    (["-j", "1"], "--nodename"),
    (["-j", "1", "--verify"], "--nodename"),
    (["-j", "1", "--verify"], "--step"),
    (["-p", "p1"], "--days"),
])
def test_a_flag_the_handler_uses_is_listed(page, flag, capsys):
    assert flag not in _hidden_on(page, capsys)
