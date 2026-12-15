import dataclasses
import functools
import os
import sys

import click
import typer
from typer.core import TyperCommand, TyperGroup

from sgpu import _cliutil
from sgpu.sweep import operator_gate, settings
from sgpu.sweep.settings import DRY, EXECUTE, MAIL_MODES, MODES
from sgpu.sweep.vocabulary import ACTIONS, LABELS, NOTIFY, STATUSES

BLURBS: dict[str, str] = {
    "config": "what this clone's settings resolve to",
    "recipients": "build the address list, and who it is missing",
    "preflight": "whether this node can measure anything",
    "run": "runs three stages: --sweep, --kill, --email",
    "query": "offenders, latest <name>, hist 2-5, ...",
    "replicate": "copy the store to its read-only replicas",
    "sweep": "classify a partition, write artifact + health",
    "load-jobs": "observations into the store",
    "health-gate": "is the measurement believable",
    "round-gate": "one decision for the whole round",
    "kill-jobs": "decide and record; this release cancels nothing",
    "load-actions": "decisions and health into the store",
    "fill-starts": "fill missing job start times from accounting",
    "group-users": "bin a round's kills by user, then partition",
    "email-users": "compose one notice per user, and record it",
}

LAYOUT: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("setting up", ("config", "recipients", "preflight"), ""),
    ("a round", ("run",),
     "a bare `run` only measures, and writes nothing. `--email test` sends every notice "
     "to one address, and `--email execute` to the users. `--kill execute` is refused "
     "with exit status 2: this release cancels no job."),
    ("reading it back", ("query", "replicate", "fill-starts"), ""),
)

STAGES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("--sweep", "measure", ("sweep", "load-jobs", "health-gate", "round-gate")),
    ("--kill", "act", ("kill-jobs", "load-actions")),
    ("--email", "notify", ("group-users", "email-users", "load-actions")),
)

WIDTH = 79

_LEGACY_TABLE = "SWEEP"

_MODE_WORDS = {"--kill": MODES, "--email": MAIL_MODES}

_OPTIONAL_VALUE = {
    "--kill": lambda word: word in _MODE_WORDS["--kill"],
    "--email": lambda word: word in _MODE_WORDS["--email"],
    "--sweep": _cliutil.ANY,
}


def _vocabulary(flag: str):
    return _MODE_WORDS.get(flag, MODES)


def _refuse_stale_env(tool, table, argv):
    """Explicit (old, new) pairs, so a new search tier cannot shift the mapping."""
    from sgpu import _legacy
    return _legacy.refuse_stale(tool, table, argv, settings.legacy_config_pairs)


class SweepGroup(TyperGroup):

    def get_command(self, ctx: click.Context, name: str) -> click.Command | None:
        return self.commands.get(name)

    def format_commands(self, ctx: click.Context, formatter) -> None:
        """rich_help_panel is ignored when rich_markup_mode=None, so grouping is done here."""
        width = max(len(name) for name in BLURBS)
        for title, names, note in LAYOUT:
            with formatter.section(title):
                rows = []
                for name in names:
                    rows.append((name, BLURBS[name]))
                    if name == "run":
                        for flag, stage, steps in STAGES:
                            rows.append(("  %s %s" % (name, flag),
                                         "%-8s %s" % (stage, " > ".join(steps))))
                formatter.write_dl(rows, col_max=width + 12)
                if note:
                    formatter.write_text(note)
        with formatter.section("any step runs alone"):
            formatter.write_text("sgpu sweep health-gate --help")


app = typer.Typer(
    cls=SweepGroup,
    name="sweep",
    help="Find Slurm jobs that hold idle GPUs, decide what to do about them, and record it. "
         "Dry run by default: no mail is sent unless you say so. This release cancels no "
         "job: `--kill execute` is refused with exit status 2 before anything runs.",
    rich_markup_mode=None,
    add_completion=False,
    pretty_exceptions_enable=False,
    no_args_is_help=True,
)


@app.callback()
def _root(
    _version_flag: bool = typer.Option(
        False, "-V", "--version", is_eager=True, expose_value=False, callback=_cliutil.version_callback,
        help="print the sgpu version, which every sgpu tool shares, and exit"),
) -> None:
    """Nothing to do here: the work belongs to the subcommands."""


def guarded(fn):
    """Non-zero codes become typer.Exit. functools.wraps keeps the signature for Typer."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            code = fn(*args, **kwargs) or 0
        except settings.ConfigError as exc:
            print("sweep: %s" % exc, file=sys.stderr)
            code = 2
        except settings.Terminated as exc:
            print("sweep: %s. Every decision and notice made before it is in the record "
                  "files, and the next round loads any that were not loaded." % exc,
                  file=sys.stderr)
            code = 143
        except operator_gate.NotOperator as exc:
            print(exc.message(), file=sys.stderr)
            code = operator_gate.NOT_OPERATOR
        except ImportError as exc:
            ctx = _cliutil.current_context()
            step = ctx.info_name if ctx is not None else fn.__name__
            print("sgpu sweep: %s cannot run here: %s" % (step, exc), file=sys.stderr)
            print("sgpu sweep: `sgpu sweep preflight` says what is missing and how to "
                  "supply it.", file=sys.stderr)
            code = 1
        if code:
            raise typer.Exit(code)

    return wrapper


def operator_only(fn):
    """Applied to the body, so every entry point is covered. --help still answers, as it is eager."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        named = kwargs.get("config")
        if named:
            os.environ[settings.CONFIG_ENV] = named
            settings._CONFIG_CACHE.clear()
        operator_gate.require(_invoked())
        return fn(*args, **kwargs)

    wrapper.__operator_only__ = True
    return wrapper


def cancel_refused(flag: str, asks):
    """Refuse a command that would cancel jobs before anything runs, the operator check included.

    ``asks(kwargs)`` says whether this invocation asks to cancel; whether this release cancels
    at all is kill_jobs.CANCELS_JOBS, which nothing here can turn on.
    """
    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if asks(kwargs):
                from sgpu.sweep import kill_jobs
                refused = kill_jobs.refusal(flag)
                if refused:
                    print("sweep: %s" % refused, file=sys.stderr)
                    return 2
            return fn(*args, **kwargs)

        return wrapper

    return decorate


def _invoked() -> str:
    """Command path as typed, from Click's context and not the function name."""
    ctx = _cliutil.current_context()
    names = []
    while ctx is not None and ctx.parent is not None:
        names.append(ctx.info_name)
        ctx = ctx.parent
    return " ".join(reversed(names)) if names else "this command"


_mode = _cliutil.choice_callback("mode", MODES)

_mail_mode = _cliutil.choice_callback("mode", MAIL_MODES)

def _notify_source(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    if value is not None:
        for word in (part.strip().lower() for part in value.split(",")):
            if word and word not in NOTIFY:
                raise typer.BadParameter(
                    "%r is not a notice source. Choose from: %s" % (word, ", ".join(NOTIFY)),
                    ctx=ctx, param=param)
    return value


def _kill_label(ctx, param, value):
    """Repeatable and comma-separated, so choice_callback cannot serve it."""
    if not value:
        return value
    chosen = [word.strip() for item in value for word in str(item).split(",")
              if word.strip()]
    unknown = [word for word in chosen if word not in LABELS]
    if unknown:
        raise typer.BadParameter(
            "%s is not a kill label. Choose from: %s"
            % (", ".join(repr(w) for w in unknown), ", ".join(LABELS)),
            ctx=ctx, param=param)
    return chosen


@dataclasses.dataclass(frozen=True)
class RunArgs:
    """Field names are what pipeline.resolve reads."""

    sweep: list[str] | None = None
    kill: str | None = None
    email: str | None = None
    config: str | None = None
    base: str = ""
    db: str = ""
    no_write: bool = False
    window: str | None = None
    workers: int | None = None
    since: str | None = None
    load_timeout: int | None = None
    run: tuple[str, ...] = ()
    notify: str | None = None
    resend: bool = False
    stale_ok: bool = False
    skip_health_gate: bool = False
    stray: tuple[str, ...] = ()


class RawEpilogCommand(TyperCommand):
    """Click rewraps epilogs; this keeps the line breaks."""

    def format_epilog(self, ctx: click.Context, formatter) -> None:
        _cliutil.write_raw(formatter, self.epilog)


_CONFIG_ORDER = ("$SGPU_SWEEP_CONFIG, then ./sweep.toml, then <checkout>/configfiles/sweep.toml, "
                 "then <checkout>/sweep.toml, then $XDG_CONFIG_HOME/sgpu/sweep.toml, which is "
                 "~/.config/sgpu/sweep.toml by default; `sgpu sweep config` prints the file "
                 "this order finds")

_WINDOW = ("a whole number and one unit, s, m, h or d, such as 3h, above 0 (default: [sweep] "
           "window, then [defaults] verdict_window of scope.toml, 180m unless set)")

_RUN_EPILOG = (
    "With no --sweep/--kill/--email at all this is a rehearsal: it sweeps every\n"
    "configured partition, prints what it found, and writes nothing; no artifact,\n"
    "no health snapshot, nothing to the store.\n"
    "\n"
    "Naming a stage is what asks for the real thing:\n"
    "  sgpu sweep run --sweep              measure and record\n"
    "  sgpu sweep run --kill               decide and record; cancels nothing\n"
    "  sgpu sweep run --kill execute       cancel; refused in this release\n"
    "  sgpu sweep run --email              compose and record; sends nothing\n"
    "  sgpu sweep run --email test         send, all of it to [mail] test_email\n"
    "  sgpu sweep run --email execute      send, to the users themselves\n"
    "\n"
    "Afterwards:  sgpu sweep query actions --by-user\n"
    "             sgpu sweep query offenders --since 24h\n"
    "\n"
    "Canceling is built and tested against a faked Slurm, but this release does not\n"
    "cancel jobs: `--kill execute` is refused before anything runs. A later release\n"
    "turns it on after a live test."
)


@app.command("run", cls=RawEpilogCommand, epilog=_RUN_EPILOG)
@guarded
@cancel_refused("--kill execute", lambda options: options.get("kill") == EXECUTE)
@operator_only
def run_command(
    sweep: list[str] | None = typer.Option(
        None, "--sweep", metavar="[PARTITION,...]",
        help="stage 1: sweep each partition, load its observations, and judge what could "
             "be measured. Names replace [sweep] partitions; with none, that list is "
             "used. Repeatable, or comma-separated. Default: no sweep stage, except that a "
             "bare `run`, naming no stage, is `run --sweep --no-write`."),
    kill: str | None = typer.Option(
        None, "--kill", metavar="MODE", callback=_mode,
        help="stage 2: decide which confirmed jobs to cancel, recording it either way. "
             "`--kill` cancels nothing. `--kill execute` would run scancel, and this "
             "release refuses it: canceling waits for a live test in a later release. "
             "Default: no kill stage."),
    email: str | None = typer.Option(
        None, "--email", metavar="MODE", callback=_mail_mode,
        help="stage 3: compose one notice per user, recording it either way. `--email` "
             "sends nothing; `--email test` sends every notice to the one address in "
             "[mail] test_email; `--email execute` sends to the users themselves. "
             "Default: no notify stage."),
    config: str | None = typer.Option(
        None, "--config", metavar="FILE",
        help="this tool's sweep.toml (default: %s)" % _CONFIG_ORDER),
    base: str = typer.Option(
        "", "--base", metavar="DIR",
        help="artifacts, actions and notices, and the store unless --db says otherwise "
             "(default: $SGPU_SWEEP_BASE, then [paths] base, then ./out)"),
    db: str = typer.Option(
        "", "--db", metavar="PATH",
        help="the store, when it does not belong under --base (default: $SGPU_SWEEP_DB, "
             "then [paths] db, then idle.sqlite3 under --base)"),
    no_write: bool = typer.Option(
        False, "--no-write",
        help="rehearse: measure everything a real round would and print the verdicts, "
             "writing no artifact, no health snapshot and nothing to the store. Needs "
             "--sweep. With --kill or --email as well, their decisions and notices are made "
             "in memory and printed; none is recorded, filed or sent. Refused with execute "
             "or test. A bare `run` is `run --sweep --no-write`."),
    window: str | None = typer.Option(
        None, "--window", metavar="DUR",
        help="how far back the sweep judges: %s" % _WINDOW),
    workers: int | None = typer.Option(
        None, "--workers", metavar="N",
        help="concurrent query-sets, a whole number, 1 or more (default: [sweep] workers, "
             "then this job's $SLURM_CPUS_PER_TASK, then [defaults] workers of scope.toml, "
             "8 unless set)"),
    since: str | None = typer.Option(
        None, "--since", metavar="DUR",
        help="for --email without --kill: how far back to look for kill decisions with no "
             "notice recorded (default: [mail] since)"),
    run: list[str] | None = typer.Option(
        None, "--run", metavar="RUN",
        help="which stored observations --kill and --email act on, instead of this round's "
             "own sweep. A run_id, an index from `hist` (1 is newest), a range such as 2-5, "
             "a date prefix, or `latest`. Repeat it, or separate with commas. It narrows what "
             "is looked at and never who may be written to twice; only --resend does that. "
             "--kill acts on one run per partition, the newest of those named, because a "
             "health snapshot belongs to one (run, partition). For --email, job_actions "
             "keeps one row per job run and action, so this selects jobs whose decision as it "
             "stands belongs to that run; `latest` (each partition's newest deciding run) "
             "is the reliable one; an older id means `what still points there`, not `what "
             "that run decided`. Default: $SGPU_SWEEP_RUN, then [kill] run with --kill or "
             "[mail] run with --email alone; a round with --sweep ignores both."),
    notify: str | None = typer.Option(
        None, "--notify", metavar="WHAT", callback=_notify_source,
        help="for --email: what the notices are about. `decided` (the default) = a kill was "
             "decided about it, planned or done; `killed` = Slurm confirmed the job "
             "canceled after scancel. Since this release cancels no job and records no new "
             "cancellation, a `killed` notice is only about a confirmed cancellation "
             "already in the store, such as one loaded with load-actions from earlier "
             "history. `wasteful` = the sweep confirmed the job idle and wasteful, and "
             "`gpu-wasteful` = its GPU metrics alone were, both whether or not anything was "
             "decided. `cpu-wasteful` = the CPU metrics of a job with no GPU were wasteful; "
             "needs [sweep] cpu_jobs = true. The warning words can be given as a list "
             "separated by commas. These read job_observations, which keeps a row per run; so they "
             "are where naming an older --run is a real historical answer."),
    resend: bool = typer.Option(
        False, "--resend",
        help="send again even to people already told. Off by default: the store's record of "
             "a delivered notice is what stops a repeating round mailing somebody twice. "
             "Needs --run, because `re-send everything ever decided` is nobody's intent."),
    stale_ok: bool = typer.Option(
        False, "--stale-ok",
        help="with --run: cancel from a sweep older than the window it judged. That bound is "
             "what stops a job being canceled on a measurement whose whole interval has "
             "elapsed, so this says out loud that you looked. Every other health check still "
             "applies; a round nobody could measure stays unactionable however it was "
             "selected."),
    skip_health_gate: bool = typer.Option(
        False, "--skip-health-gate",
        help="with --kill execute, which this release refuses: cancel without consulting "
             "the health gate, for the one round that needs it. Every other check before "
             "scancel still applies. Only this flag can do it; no file or environment "
             "variable can."),
    load_timeout: int | None = typer.Option(
        None, "--load-timeout", metavar="SECONDS",
        help="bound every load and every read of the store, because some network file "
             "systems hang rather than fail (default: [store] load_timeout). 0 disables "
             "it."),
    stray: list[str] | None = typer.Argument(
        None, metavar="", hidden=True,
        help="nowhere to go, and that is the point; see the refusal below"),
) -> int:
    """Run a round: measure, decide and notify, each stage only when it is named."""
    from sgpu.sweep import pipeline

    args = RunArgs(
        sweep=_partitions(sweep),
        kill=_cliutil.value_of(kill, bare=DRY, absent=None),
        email=_cliutil.value_of(email, bare=DRY, absent=None),
        config=config, base=base, db=db, no_write=no_write, window=window,
        workers=workers, since=since, load_timeout=load_timeout,
        run=tuple(run or ()), notify=notify, resend=resend, stale_ok=stale_ok,
        skip_health_gate=skip_health_gate, stray=tuple(stray or ()),
    )
    return pipeline.run_from(args)


def _partitions(raw: list[str] | None) -> list[str] | None:
    """Absent -> None, bare -> [] (every configured partition), else each name given, once."""
    if not raw:
        return None
    named = [name for value in raw if value != _cliutil.BARE
             for name in settings.as_list(value)]
    return list(dict.fromkeys(named))


@app.command("preflight")
@guarded
def preflight_command() -> int:
    """Say whether this node can measure anything, and refuse if it cannot."""
    from sgpu.sweep import preflight
    return preflight.check()[0]


config_app = typer.Typer(
    name="config", rich_markup_mode=None, add_completion=False,
    invoke_without_command=True,
    help="What this clone's settings resolve to, and where each value came from.")
app.add_typer(config_app, name="config")


@config_app.callback(invoke_without_command=True)
def config_root(ctx: typer.Context) -> None:
    """With no sub-question, print the report."""
    if ctx.invoked_subcommand is not None:
        return
    from sgpu.sweep import config_cmd
    raise typer.Exit(config_cmd._resolved([]) or 0)


@config_app.command("show")
@guarded
def config_show() -> int:
    """Every setting, resolved, with the file and the variable behind it."""
    from sgpu.sweep import config_cmd
    return config_cmd._resolved([])


@config_app.command("defaults")
@guarded
def config_defaults() -> int:
    """The built-in values, with nothing applied on top."""
    from sgpu.sweep import config_cmd
    return config_cmd._defaults([])


@config_app.command("path")
@guarded
def config_path(
    name: str = typer.Argument(..., metavar="output|store|replicas|actions|notices",
                               help="which path to print"),
) -> int:
    """One resolved path and nothing else. bin/sweep/submit.sh depends on this."""
    from sgpu.sweep import config_cmd
    if name not in config_cmd.PATHS:
        print("sweep: %r is not a path. Choose from: %s"
              % (name, ", ".join(config_cmd.PATHS)), file=sys.stderr)
        return 2
    return config_cmd._path([name])


_STORE = ("$SGPU_SWEEP_DB, then [paths] db, then idle.sqlite3 in the output directory "
          "($SGPU_SWEEP_BASE, then [paths] base, then ./out)")

recipients_app = typer.Typer(
    name="recipients", rich_markup_mode=None, add_completion=False,
    no_args_is_help=True,
    help="Build the address list, and say who it is missing.")
app.add_typer(recipients_app, name="recipients")


@recipients_app.command("build")
@guarded
@operator_only
def recipients_build(
    csv_path: str = typer.Argument(..., metavar="CSV",
                                   help="roster: username,email,role per line"),
    out: str | None = typer.Option(None, "--out", metavar="PATH",
                                      help="where to write (default: [mail] "
                                           "recipients_file)"),
    force: bool = typer.Option(False, "--force",
                               help="take the roster's address where it differs from the "
                                    "file's (by default the file's is kept); users the "
                                    "roster does not name stay either way"),
    no_write: bool = typer.Option(False, "--no-write",
                                  help="say what would change and write nothing"),
) -> int:
    """Render a roster into [mail] recipients_file, merging rather than overwriting."""
    from sgpu.sweep import recipients_cmd
    return recipients_cmd.build(recipients_cmd.BuildArgs(
        roster=csv_path, out=out, force=force, no_write=no_write))


@recipients_app.command("check")
@guarded
def recipients_check(
    since: str = typer.Option("30d", "--since", metavar="WHEN",
                              help="how far back to look in the store: an age, a whole "
                                   "number with s, m, h or d (e.g. 7d, 12h), or a UTC "
                                   "instant (e.g. 2026-11-01 or 2026-11-01T09:00:00Z)"),
    db: str | None = typer.Option(None, "--db", metavar="PATH",
                                     help="the store to read (default: %s)" % _STORE),
) -> int:
    """Who the store has seen that the recipients file does not name."""
    from sgpu.sweep import recipients_cmd
    return recipients_cmd.check(recipients_cmd.CheckArgs(
        since=since or recipients_cmd.CheckArgs.since, db=db or ""))


_Db = typer.Option("", "--db", metavar="PATH", help="the store (default: %s)" % _STORE)
_Nolock = typer.Option(False, "--nolock",
                       help="disable SQLite locking, for filesystems whose lock daemon "
                            "hangs. Safe only while this is the only writer.")


@app.command("sweep")
@guarded
@operator_only
def sweep_step(
    partition: list[str] | None = typer.Option(
        None, "--partition", metavar="NAME",
        help="a partition to sweep (repeatable). Default: [sweep] partitions."),
    window: str | None = typer.Option(None, "--window", metavar="DUR",
                                         help="how far back to judge: %s" % _WINDOW),
    workers: int | None = typer.Option(None, "--workers", metavar="N",
                                          help="concurrent query-sets, a whole number, 1 or "
                                               "more (default: [sweep] workers, then "
                                               "[defaults] workers of scope.toml, 8 unless "
                                               "set)"),
    config: str | None = typer.Option(None, "--config", metavar="FILE",
                                      help="the sweep.toml to read (default: %s)"
                                           % _CONFIG_ORDER),
    out: str | None = typer.Option(None, "--out", metavar="DIR",
                                      help="where the artifacts go (default: [sweep] out_dir, "
                                           "then ./out)"),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="classify and print, writing no artifact"),
    no_write: bool = typer.Option(False, "--no-write",
                                  help="verify everything a real sweep would and print the "
                                       "verdicts, writing nothing at all"),
) -> int:
    """Classify a partition: write its artifact and health snapshot."""
    from sgpu.sweep import sweep as step
    return step.run_from(step.SweepStepArgs(
        partition=tuple(partition) if partition else None, window=window,
        workers=workers, config=config, out=out, dry_run=dry_run, no_write=no_write))


@app.command("load-jobs")
@guarded
@operator_only
def load_jobs_step(
    files: list[str] = typer.Argument(..., metavar="JSONL...",
                                      help="artifact files or globs"),
    db: str = _Db, nolock: bool = _Nolock,
) -> int:
    """Load observations into the store. Re-loading a file is idempotent."""
    from sgpu.sweep import load_store
    return load_store.run_from(load_store.LoadJobsArgs(
        files=tuple(files), db=db, nolock=nolock))


@app.command("replicate")
@guarded
def replicate_step(
    into: str = typer.Option("", "--into", metavar="DIR",
                             help="copy to this directory instead of the replicas named by "
                                  "$SGPU_SWEEP_DB_REPLICAS, else by [paths] db_replicas"),
    db: str = _Db, nolock: bool = _Nolock,
    timeout: float = typer.Option(
        _cliutil.SNAPSHOT_TIMEOUT, "--timeout", metavar="SECONDS",
        help="how long the snapshot of the store for one replica may take, waiting for its "
             "lock included, before that copy is abandoned and the replica kept as it was"),
) -> int:
    """Copy the store to its read-only replicas, for queries while the writable one stalls."""
    from sgpu.sweep import replicate
    return replicate.run(into=into, db=db, nolock=nolock or None, timeout=timeout)


@app.command("health-gate")
@guarded
@operator_only
def health_gate_step(
    snapshots: list[str] = typer.Argument(..., metavar="FILE...",
                                          help="health snapshots a sweep wrote"),
    db: str = typer.Option("", "--db", metavar="PATH",
                           help="the store, opened read-only for the history check"),
) -> int:
    """Judge whether a sweep's measurement is believable enough to act on."""
    from sgpu.sweep import health_gate
    return health_gate.run_from(health_gate.HealthGateArgs(
        snapshots=tuple(snapshots), db=db))


@app.command("round-gate")
@guarded
@operator_only
def round_gate_step(
    snapshots: list[str] = typer.Argument(None, metavar="[FILE...]",
                                          help="the health snapshots of one round"),
    db: str = typer.Option("", "--db", metavar="PATH",
                           help="the store: the round history, and with --run the snapshots "
                                "(default: %s)" % _STORE),
    out: str = typer.Option(..., "--out", metavar="FILE",
                            help="where the round record goes"),
    run: str = typer.Option("", "--run", metavar="RUN",
                            help="judge the snapshots the store holds for this run, with no "
                                 "FILE"),
) -> int:
    """Decide once for the whole round from its partitions' health snapshots."""
    from sgpu.sweep import round_gate
    if bool(snapshots) == bool(run):
        raise typer.BadParameter("give the snapshot FILEs of the round, or --run RUN, not both "
                                 "and not neither")
    return round_gate.run_from(round_gate.RoundGateArgs(
        snapshots=tuple(snapshots or ()), db=db, out=out, run=run))


@app.command("kill-jobs")
@guarded
@cancel_refused("--execute", lambda options: bool(options.get("execute")))
@operator_only
def kill_jobs_step(
    artifacts: list[str] = typer.Argument(..., metavar="FILE...",
                                          help="loaded artifacts to decide from"),
    out: str = typer.Option(..., "--out", metavar="DIR",
                            help="where the decision file goes"),
    execute: bool = typer.Option(
        False, "--execute",
        help="cancel, which this release refuses: canceling is built and tested against a "
             "faked Slurm and waits for a live test in a later release. Without it, "
             "decisions are recorded and scancel is never called."),
    max_kills: int | None = typer.Option(
        None, "--max-kills", metavar="N",
        help="refuse the whole round above this many (default: [kill] max_kills); only "
             "applies with --execute"),
    labels: list[str] | None = typer.Option(
        None, "--kill-labels", metavar="WORD", callback=_kill_label,
        help="which verdicts to act on: wasteful, gpu-wasteful (default: [kill] labels, "
             "else wasteful). Repeatable or comma-separated."),
    skip_health_gate: bool = typer.Option(
        False, "--skip-health-gate",
        help="with --execute, which this release refuses: cancel without consulting the "
             "health gate. Every other check before scancel still applies."),
) -> int:
    """Decide which confirmed jobs to cancel, and record it; this release cancels nothing."""
    from sgpu.sweep import kill_jobs
    return kill_jobs.run_from(kill_jobs.KillJobsArgs(
        artifacts=tuple(artifacts), out=out, execute=execute, max_kills=max_kills,
        labels=tuple(labels or ()), skip_health=skip_health_gate))


@app.command("load-actions")
@guarded
@operator_only
def load_actions_step(
    files: list[str] = typer.Argument(..., metavar="FILE...",
                                      help="decision files or health snapshots"),
    db: str = _Db, nolock: bool = _Nolock,
) -> int:
    """Load decisions and health into the store."""
    from sgpu.sweep import load_actions
    return load_actions.run_from(load_actions.LoadActionsArgs(
        files=tuple(files), db=db, nolock=nolock))


@app.command("fill-starts")
@guarded
@operator_only
def fill_starts_step(
    db: str = _Db,
    write: bool = typer.Option(False, "--write", help="write the fills; default: print counts only"),
) -> int:
    """Fill missing job start times from Slurm accounting."""
    from sgpu.sweep import fill_starts
    return fill_starts.run_from(db, write)


@app.command("group-users")
@guarded
@operator_only
def group_users_step(
    decisions: list[str] = typer.Argument(..., metavar="FILE...",
                                          help="kill decision files"),
    out: str = typer.Option(..., "--out", metavar="DIR",
                            help="directory for the usergroup_*.json file this writes"),
    batch: str = typer.Option("", "--batch", metavar="ID",
                              help="override the minted batch id (tests, re-runs)"),
) -> int:
    """Bin a round's kills by user, then partition."""
    from sgpu.sweep import user_group
    return user_group.run_from(user_group.GroupUsersArgs(
        decisions=tuple(decisions), out=out, batch=batch))


@app.command("email-users")
@guarded
@operator_only
def email_users_step(
    grouping: str | None = typer.Argument(None, metavar="[FILE]",
                                             help="usergroup_*.json"),
    out: str | None = typer.Option(None, "--out", metavar="DIR",
                                   help="directory for the email_*.jsonl records this writes "
                                        "(no default: needed unless --check-transport)"),
    notices: str | None = typer.Option(None, "--notices", metavar="DIR",
                                       help="directory for the composed .eml messages (no "
                                            "default: needed unless --check-transport)"),
    check_transport: bool = typer.Option(
        False, "--check-transport",
        help="ask the transport whether it could send, and stop"),
    recipients: str | None = typer.Option(
        None, "--recipients", metavar="PATH",
        help="the username = address file (default: [mail] recipients_file)"),
    test: bool = typer.Option(
        False, "--test",
        help="actually send, but every notice to the one address in [mail] test_email. "
             "Refused if that names nothing."),
    execute: bool = typer.Option(
        False, "--execute",
        help="actually send, to the users themselves. Without it (or --test), messages are "
             "composed and filed and nothing leaves the host."),
    db: str = typer.Option("", "--db", metavar="PATH",
                           help="the store that says whether each run was judged (default: %s)"
                                % _STORE),
) -> int:
    """Compose one notice per user, and record it; sending only with --test or --execute."""
    from sgpu.sweep import email_user
    _cliutil.exclusive((("--test", test), ("--execute", execute)),
                       note="; they send to different people, so name the one you meant")
    return email_user.run_from(email_user.EmailUsersArgs(
        grouping=grouping, out=out, notices=notices, check_transport=check_transport,
        recipients=recipients, test=test, execute=execute, db=db))


class RawEpilogGroup(TyperGroup):
    """Click rewraps epilogs; this keeps the line breaks."""

    def format_epilog(self, ctx: click.Context, formatter) -> None:
        _cliutil.write_raw(formatter, self.epilog)


query_app = typer.Typer(
    cls=RawEpilogGroup,
    name="query", rich_markup_mode=None, add_completion=False, no_args_is_help=True,
    context_settings={"max_content_width": WIDTH},
    help="Read the store back: offenders, latest, hist, actions, health.",
    epilog="one vocabulary narrows all of them, in any order; a bare word is a name\n"
           "(partition, user or account), the rest are flags:\n"
           "  latest alice --run 3 --min          actions gpu --run latest\n"
           "  --run 3 | 2-5 | <run_id> | 2026-08-12 | latest      --job <jobid>\n"
           "  --min fewer columns  --metric means per job  --full with name and idle_gpus\n"
           "  --actions killed and emailed per job   --pending only what is unfinished\n"
           "  -S start  -E end (a date includes its day)   --jobids the job IDs alone")
app.add_typer(query_app, name="query")


_Csv = typer.Option(None, "--csv", help="machine-readable output")
_Tz = typer.Option(
    None, "--timezone", "--tz", metavar="ZONE",
    help="show times in this zone instead of [query] timezone (default: this machine's "
         "own). An IANA name such as America/New_York, or UTC. Display only; run_ids and "
         "--csv always carry the stored UTC value.")

_QueryDb = typer.Option(None, "--db", metavar="PATH",
                        help="the store to read; a store named here has no replica behind it "
                             "(default: %s; when that store does not answer, each replica "
                             "named by $SGPU_SWEEP_DB_REPLICAS, else by [paths] db_replicas, "
                             "in turn)" % _STORE)

_Terms = typer.Argument(None, metavar="[NAME]...",
                        help="a partition, a user or an account; whichever the name turns "
                             "out to be. Several are OR'd.")
_Run = typer.Option(None, "--run", metavar="RUN",
                    help="a run_id, an index from `hist` (1 is newest), a range such as 2-5, "
                         "a date prefix, or `latest`. Repeat it, or separate with commas. "
                         "Default: every run the question covers.")
_Job = typer.Option(None, "--job", metavar="JOBID",
                    help="a jobid. Repeat it, or separate with commas. Default: every job.")
_Since = typer.Option("", "-S", "--starttime", "--since", metavar="WHEN",
                      help="window start: an age (24h, 7d) or a UTC date or instant "
                           "(2026-11-12, 2026-11-12T09:00:00Z)")
_Until = typer.Option("", "-E", "--endtime", metavar="WHEN",
                      help="window end, the same forms as -S: a date includes that whole day, "
                           "an instant is the first moment left out (default: now)")
_JobIds = typer.Option(False, "--jobids",
                       help="print only the job IDs, one per line, to pass on, "
                            "e.g. to `xargs -r sgpu scope`")
_Class = typer.Option("", "--class", metavar="LIST",
                      help="only these classes: wasteful, gpu-wasteful, cpu-wasteful, "
                           "separated by commas")
_Partition = typer.Option("", "--partition", metavar="NAME",
                          help="only this partition, where a bare name would match any column")
_User = typer.Option("", "--user", metavar="NAME",
                     help="only this user, where a bare name would match any column")
_Confirmed = typer.Option(False, "--confirmed", help="only jobs both stages agreed on")
_Min = typer.Option(False, "--min", help="run_id, jobid, user, partition, verdict, confirmed")
_Metric = typer.Option(False, "--metric",
                       help="jobid, user, partition and each metric's mean over every run")
_Actions = typer.Option(False, "--actions",
                        help="what happened to each job: killed and emailed, one row per job")
_Full = typer.Option(False, "--full",
                     help="include the job name and idle_gpus in latest, offenders and hist")
_Pending = typer.Option(False, "--pending",
                        help="only what has not been carried out. Implies --actions.")


LIMITS = {"offenders": 40, "latest": 100, "hist": 200, "users": 25, "partitions": 25,
          "actions": 200, "health": 40}

_TABLE_FLAGS = (("--csv", "csv"), ("--min", "min"), ("--metric", "metric"),
                ("--actions", "actions"), ("--full", "full"), ("--by-user", "by_user"),
                ("--classes", "class_counts"))


def _limit(command: str):
    return typer.Option(None, "--limit", metavar="N", min=1,
                        help="show at most N rows, N at least 1 (default: %d%s)"
                             % (LIMITS[command],
                                "" if command == "health" else "; with --jobids, no limit"))


@query_app.callback()
def query_root(
    ctx: typer.Context,
    csv_: bool | None = _Csv,
    db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> None:
    """Nothing to do here; the questions are the subcommands."""
    ctx.obj = (csv_, db, timezone)


def _shared(ctx: typer.Context, csv_: bool | None, db: str | None,
            timezone: str | None = None):
    """Subcommand flags win over group flags; absent means absent."""
    group_csv, group_db, group_tz = ctx.obj if ctx.obj else (None, None, None)
    return (bool(csv_ if csv_ is not None else group_csv),
            db or group_db or "",
            timezone or group_tz or "")


def _columns(min_: bool, metric: bool, actions: bool, full: bool) -> None:
    """Click has no mutually exclusive group, so this checks it."""
    _cliutil.exclusive((("--min", min_), ("--metric", metric),
                        ("--actions", actions), ("--full", full)),
                       note="; these pick the columns, so choose one")


def _one_of(value: str, allowed, flag: str) -> None:
    if value and value not in allowed:
        raise _cliutil.UsageError("%s %r is not one of: %s" % (flag, value, ", ".join(allowed)))


def _ask(**kw) -> int:
    """Refuse --jobids with a flag that shapes a table, and resolve an unset --limit."""
    from sgpu.sweep import query
    if kw.get("jobids"):
        given = [flag for flag, key in _TABLE_FLAGS if kw.get(key)]
        if given:
            raise _cliutil.UsageError("--jobids prints the job IDs alone, so it takes no %s"
                                      % ", ".join(given))
    if "limit" in kw and kw["limit"] is None:
        kw["limit"] = -1 if kw.get("jobids") else LIMITS[kw["command"]]
    return query.run_question(query.QueryArgs(**kw))


@query_app.command("offenders")
@guarded
def q_offenders(
    ctx: typer.Context,
    terms: list[str] | None = _Terms,
    run: list[str] | None = _Run, job: list[str] | None = _Job,
    partition: str = _Partition, user: str = _User,
    min_: bool = _Min, metric: bool = _Metric, actions: bool = _Actions,
    full: bool = _Full, pending: bool = _Pending,
    min_strikes: int = typer.Option(2, "--min-strikes", metavar="N", min=1,
                                    help="how many confirmed sweeps to require, at least 1"),
    since: str = _Since, until: str = _Until, jobids: bool = _JobIds,
    classes: str = _Class, limit: int | None = _limit("offenders"),
    csv_: bool | None = _Csv, db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> int:
    """Confirmed wasteful, most strikes first."""
    _columns(min_, metric, actions, full)
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="offenders", terms=list(terms or []), run=run, job=job,
                partition=partition, user=user, min=min_, metric=metric, actions=actions,
                full=full, pending=pending, min_strikes=min_strikes, since=since, until=until,
                jobids=jobids, classes=classes, limit=limit, csv=csv_on, db=store,
                timezone=zone)


@query_app.command("latest")
@guarded
def q_latest(
    ctx: typer.Context,
    terms: list[str] | None = _Terms,
    run: list[str] | None = _Run, job: list[str] | None = _Job,
    partition: str = _Partition, user: str = _User,
    min_: bool = _Min, metric: bool = _Metric, actions: bool = _Actions,
    full: bool = _Full, pending: bool = _Pending, confirmed: bool = _Confirmed,
    jobids: bool = _JobIds, classes: str = _Class, limit: int | None = _limit("latest"),
    csv_: bool | None = _Csv, db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> int:
    """The newest sweep of each partition; [NAME] to narrow."""
    _columns(min_, metric, actions, full)
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="latest", terms=list(terms or []), run=run, job=job,
                partition=partition, user=user, min=min_, metric=metric, actions=actions,
                full=full, pending=pending, confirmed=confirmed, jobids=jobids, classes=classes,
                limit=limit, csv=csv_on, db=store, timezone=zone)


@query_app.command("job")
@guarded
def q_job(ctx: typer.Context, jobid: str = typer.Argument(..., metavar="JOBID",
                                         help="a Slurm job ID as the store records it"),
          start: str = typer.Option(
              "", "--start", metavar="WHEN",
              help="the job of this ID started at or before WHEN: 0 (start unknown), "
                   "a UTC instant or a date (its whole day); default: the newest"),
          csv_: bool | None = _Csv, db: str | None = _QueryDb,
          timezone: str | None = _Tz) -> int:
    """One job's history across runs."""
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="job", jobid=jobid, start=start, csv=csv_on, db=store, timezone=zone)


@query_app.command("users", help="Worst users and accounts.")
@guarded
def q_users(
    ctx: typer.Context,
    terms: list[str] | None = _Terms,
    run: list[str] | None = _Run, job: list[str] | None = _Job,
    partition: str = _Partition, user: str = _User,
    since: str = _Since, until: str = _Until, jobids: bool = _JobIds,
    classes: str = _Class, limit: int | None = _limit("users"),
    csv_: bool | None = _Csv, db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> int:
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="users", terms=list(terms or []), run=run, job=job,
                partition=partition, user=user, since=since, until=until, jobids=jobids,
                classes=classes, limit=limit, csv=csv_on, db=store, timezone=zone)


@query_app.command("partitions", help="Totals by partition.")
@guarded
def q_partitions(
    ctx: typer.Context,
    terms: list[str] | None = _Terms,
    run: list[str] | None = _Run, job: list[str] | None = _Job,
    partition: str = _Partition, user: str = _User,
    since: str = _Since, until: str = _Until, jobids: bool = _JobIds,
    classes: str = _Class,
    class_counts: bool = typer.Option(
        False, "--classes",
        help="the count of each class in the newest round of each partition"),
    limit: int | None = _limit("partitions"),
    csv_: bool | None = _Csv, db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> int:
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="partitions", terms=list(terms or []), run=run, job=job,
                partition=partition, user=user, since=since, until=until, jobids=jobids,
                classes=classes, class_counts=class_counts, limit=limit, csv=csv_on, db=store,
                timezone=zone)


RUNS_WAS = "runs"


@query_app.command("hist")
@guarded
def q_hist(
    ctx: typer.Context,
    runs: list[str] | None = typer.Argument(
        None, metavar="[RUN]...",
        help="a run_id, an index from the # column (1 is newest), or a range such as 2-5. "
             "Naming any lists their jobs."),
    min_: bool = _Min, metric: bool = _Metric, actions: bool = _Actions,
    full: bool = _Full, pending: bool = _Pending, confirmed: bool = _Confirmed,
    jobids: bool = _JobIds, limit: int | None = _limit("hist"),
    csv_: bool | None = _Csv, db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> int:
    """Sweep history; [RUN] lists that run's jobs."""
    if ctx.info_name == RUNS_WAS:
        print("query: `runs` is now `hist`, to keep it clear of `sweep run`. The old name"
              " still answers.", file=sys.stderr)
    _columns(min_, metric, actions, full)
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="hist", runs=list(runs or []), min=min_, metric=metric,
                actions=actions, full=full, pending=pending, confirmed=confirmed, jobids=jobids,
                limit=limit, csv=csv_on, db=store, timezone=zone)


query_app.command(RUNS_WAS, hidden=True)(q_hist)


@query_app.command("actions")
@guarded
def q_actions(
    ctx: typer.Context,
    terms: list[str] | None = typer.Argument(
        None, metavar="[NAME]...", help="a partition or a user. Several are OR'd."),
    run: list[str] | None = _Run, job: list[str] | None = _Job,
    partition: str = _Partition, user: str = _User,
    start: str = typer.Option(
        "", "--start", metavar="WHEN",
        help="with one --job: the job of that ID started at or before WHEN, "
             "as in `job --start`; not the window, which is -S"),
    status: str = typer.Option(
        "", "--status", metavar="STATUS",
        help="only rows with this status: %s. A kill's finer outcome, such as confirmed, "
             "is not a status" % ", ".join(STATUSES)),
    action: str = typer.Option("", "--action", metavar="ACTION",
                               help="only this action: %s" % " or ".join(ACTIONS)),
    since: str = _Since, until: str = _Until, jobids: bool = _JobIds,
    by_user: bool = typer.Option(False, "--by-user",
                                 help="one block per user, their jobs under them"),
    limit: int | None = _limit("actions"),
    csv_: bool | None = _Csv, db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> int:
    """What was decided about jobs, and its outcome."""
    _one_of(status, STATUSES, "--status")
    _one_of(action, ACTIONS, "--action")
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="actions", terms=list(terms or []), run=run, job=job,
                partition=partition, user=user, status=status, action=action, since=since,
                until=until, jobids=jobids, by_user=by_user, limit=limit, csv=csv_on, db=store,
                timezone=zone, start=start)


@query_app.command("pending-notices")
@guarded
def q_pending_notices(
    ctx: typer.Context,
    since: str = typer.Option("24h", "--since", metavar="WHEN",
                              help="an age (24h) or an instant. Defaults to 24h rather than "
                                   "all of history, because a store holds every dry round's "
                                   "decisions."),
    csv_: bool | None = _Csv, db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> int:
    """Who is owed a notice: a kill nobody was told about."""
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="pending-notices", since=since, csv=csv_on, db=store, timezone=zone)


@query_app.command("health")
@guarded
def q_health(
    ctx: typer.Context,
    terms: list[str] | None = typer.Argument(None, metavar="[NAME]...",
                                                help="a partition. Several are OR'd."),
    run: list[str] | None = _Run,
    partition: str = _Partition,
    since: str = _Since, until: str = _Until,
    unhealthy: bool = typer.Option(False, "--unhealthy", help="only the refused rounds"),
    round_: bool = typer.Option(False, "--round",
                                help="one row for each round decision, newest first"),
    checks: bool = typer.Option(False, "--checks", help="one row for each stored check"),
    limit: int | None = _limit("health"),
    csv_: bool | None = _Csv, db: str | None = _QueryDb,
    timezone: str | None = _Tz,
) -> int:
    """What each sweep could measure, and the gate's verdict."""
    _cliutil.exclusive((("--round", round_), ("--checks", checks)))
    named = [flag for flag, given in (("search terms", terms), ("--partition", partition))
             if round_ and given]
    if named:
        raise _cliutil.UsageError("--round lists whole rounds, so it takes no %s"
                                  % ", ".join(named))
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="health", terms=list(terms or []), run=run, partition=partition,
                since=since, until=until, unhealthy=unhealthy, round=round_, checks=checks,
                limit=limit, csv=csv_on, db=store, timezone=zone)


@query_app.command("sql")
@guarded
def q_sql(ctx: typer.Context, statement: str = typer.Argument(
              ..., metavar="STATEMENT",
              help="one SQL statement, run against a read-only connection to the store"),
          csv_: bool | None = _Csv, db: str | None = _QueryDb,
          timezone: str | None = _Tz) -> int:
    """Run a statement against the store."""
    csv_on, store, zone = _shared(ctx, csv_, db, timezone)
    return _ask(command="sql", statement=statement, csv=csv_on, db=store, timezone=zone)


def invoke(argv: list[str] | None = None, command: str | None = None) -> int:
    """``argv`` -> exit code, for tests, ``python -m`` and the root app."""
    args = list(sys.argv[1:] if argv is None else argv)
    if command is not None:
        args = [command] + args
    mistyped = []
    args = _cliutil.insert_bare_values(
        args, _OPTIONAL_VALUE,
        on_reclaim=lambda flag, word: mistyped.append((flag, word))
        if flag in ("--kill", "--email") else None)
    if mistyped:
        for flag, word in mistyped:
            print("sweep: %s %s; %r is not a mode. Choose from: %s"
                  % (flag, word, word, ", ".join(_vocabulary(flag))), file=sys.stderr)
        print("sweep: nothing was run.", file=sys.stderr)
        return 2
    group = typer.main.get_command(app)
    try:
        return group.main(args=args, prog_name="sgpu sweep", standalone_mode=False) or 0
    except _cliutil.EXITS as exit_:
        return int(exit_.exit_code)
    except SystemExit as exit_:
        return _cliutil.exit_status(exit_)
    except _cliutil.USAGE_ERRORS as exc:
        exc.show()
        return exc.exit_code
    except settings.ConfigError as exc:
        print("sweep: %s" % exc, file=sys.stderr)
        return 2
    except operator_gate.NotOperator as exc:
        print(exc.message(), file=sys.stderr)
        return operator_gate.NOT_OPERATOR
    except KeyboardInterrupt:
        return 130
    except BrokenPipeError:
        return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    status = _refuse_stale_env("sgpu sweep", _LEGACY_TABLE, args)
    if status:
        return status
    return invoke(args)
