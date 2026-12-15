import importlib.util
import io
import os
import pathlib
import re
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
import tokenize

import pytest

from sgpu.store import cli
from tests import child_env, sgpu_command
from tests.digits import spelled, year_spelled

BIN = pathlib.Path(__file__).resolve().parents[2] / "bin" / "store"
SCRIPTS = sorted(BIN.glob("*.sh"))
GUIDE = BIN.parents[1] / "docs" / "deployment.md"

HEREDOC = re.compile(r"(?<!<)<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
TIMEOUT_CALL = re.compile(r"(?:^|[\s;&|(])(timeout\s+(?:-s\s+\S+|\S+))", re.M)


def _code(path: pathlib.Path) -> str:
    """What the script runs: comments and here-document bodies (usage text) left out."""
    lines = []
    delimiter = None
    for line in path.read_text().splitlines():
        if delimiter is not None:
            if line.strip() == delimiter:
                delimiter = None
            continue
        stripped = re.sub(r"(^|\s)#.*$", "", line)
        if stripped.strip():
            lines.append(stripped)
        opened = HEREDOC.search(line)
        if opened:
            delimiter = opened.group(2)
    return "\n".join(lines)


def _comment_lines(path: pathlib.Path) -> list:
    """Lines holding a shell or awk comment. The shebang and here-document bodies are not."""
    found = []
    delimiter = None
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if delimiter is not None:
            if line.strip() == delimiter:
                delimiter = None
            continue
        if not (number == 1 and line.startswith("#!")) and re.search(r"(^|\s)#", line):
            found.append("%d: %s" % (number, line))
        opened = HEREDOC.search(line)
        if opened:
            delimiter = opened.group(2)
    return found


def _scrontab_entries(text: str) -> list:
    """(#SCRON options, command line) for each scrontab entry in a document's code blocks."""
    entries = []
    for block in re.findall(r"```[^\n]*\n(.*?)```", text, re.S):
        options = []
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("#SCRON"):
                options.append(line)
            elif line and options:
                entries.append((" ".join(options), line))
                options = []
    return entries


def test_there_are_scripts_to_check():
    assert {p.name for p in SCRIPTS} == {"backfill.sh", "backup.sh", "cron_store.sh",
                                         "env.sh", "fslatency.sh", "merge.sh",
                                         "refresh.sh", "submit.sh"}


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_the_script_carries_no_comments(path):
    """Usage text lives in usage(), and the reasoning in docs/deployment.md."""
    assert not _comment_lines(path), "\n".join(_comment_lines(path))


@pytest.mark.parametrize("path", SCRIPTS + [BIN / "fs_probe.py"], ids=lambda p: p.name)
def test_the_script_names_no_person_or_site_directory(path):
    text = path.read_text()
    assert not re.search(r"/n/[A-Za-z]", text), "a site directory is written into %s" % path.name
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text), "an address is written into %s" % (
        path.name)


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_every_timeout_kills_a_command_that_outlives_its_signal(path):
    """timeout alone waits for a command that ignores SIGTERM or is stuck in a filesystem call."""
    calls = TIMEOUT_CALL.findall(_code(path))
    assert all(call.split()[1] == "-k" or call.split()[1:] == ["-s", "KILL"]
               for call in calls), calls


def test_the_probe_carries_no_comments():
    """fs_probe.py documents itself in docstrings; the shebang is its only comment."""
    source = (BIN / "fs_probe.py").read_text()
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    comments = ["%d: %s" % (tok.start[0], tok.string) for tok in tokens
                if tok.type == tokenize.COMMENT and tok.start[0] > 1]
    assert not comments, comments


def test_the_backup_does_not_take_the_collectors_lock():
    code = _code(BIN / "backup.sh")
    assert "backup" in code
    for wrong in ("merge --parts", "collect --since", "refresh-identity"):
        assert wrong not in code, "backup.sh runs %s as well" % wrong


def test_the_guide_says_what_the_backup_does_not_protect_against():
    """This was a comment in backup.sh; the deployment guide carries it now."""
    text = GUIDE.read_text()
    assert re.search(r"does not protect against losing that filesystem", text)
    assert "different filesystem" in text, "and it says what to do about it"


def test_the_guide_and_the_script_say_a_copy_that_did_not_verify_replaces_nothing():
    """A copy is verified in its staging file, so neither a failed nor a bad copy loses one."""
    guide = " ".join(GUIDE.read_text().split())
    assert "has already lost its previous copy" not in guide
    assert ("a shard that fails to copy, or whose copy does not verify, keeps its previous "
            "copy" in guide)
    assert "read from the snapshot that was copied" in guide
    script = " ".join((BIN / "backup.sh").read_text().split())
    assert "has replaced the previous one" not in script
    assert "keeps its previous copy, and a re-run copies it again" in script


def test_the_merge_refuses_to_refresh_after_a_failed_fold():
    code = _code(BIN / "merge.sh")
    assert 'if [ "$status" -ne 0 ]' in code, "the fold's exit status is no longer checked"
    assert "exit" in code


def test_the_merge_and_the_refresh_are_one_job():
    code = _code(BIN / "merge.sh")
    assert "merge --parts" in code
    assert "refresh-identity" in code


def test_the_merge_refreshes_wider_than_the_purge_horizon():
    code = _code(BIN / "merge.sh")
    match = re.search(r"(\d+) \* 86400", code)
    assert match, "the refresh horizon is no longer derived from a day count"
    assert int(match.group(1)) > 180, (
        "the horizon does not exceed slurmdbd's six-month purge, so a month the fold touched "
        "can fall outside it")


def test_the_merge_gives_a_dense_week_longer_than_the_default():
    code = _code(BIN / "merge.sh")
    assert "--sacct-timeout" in code


def test_the_scheduled_collector_is_not_called_cron_sh():
    names = {p.name for p in SCRIPTS}
    assert "cron_store.sh" in names
    assert "cron.sh" not in names, "this would collide with sweep's by name"


def test_the_scheduled_collector_derives_its_lookback():
    code = _code(BIN / "cron_store.sh")
    assert "--since" in code
    assert re.search(r'SINCE="\$\{SINCE:-auto\}"', code), (
        "the cron no longer derives its lookback, or is no longer overridable")


def test_the_scheduled_collector_refreshes_the_copy_dates_on_a_pass_of_their_own():
    code = _code(BIN / "cron_store.sh")
    assert "backup --touch-only" in code, (
        "the copy dates are refreshed only when a copy happens to run")
    net = [line for line in code.splitlines() if "--touch-only" in line]
    assert len(net) == 1, net
    assert "timeout" in net[0], "the date-refreshing pass is unbounded"
    assert "TOUCH_TIMEOUT" in code, "it shares the copy pass's 30-minute bound"
    after = code.split("--touch-only", 1)[1]
    assert "|| echo" in after.split("\n", 2)[1], "a failed refresh fails the collect"


def _cron_store(tmp_path, *, logged=False, **extra):
    """cron_store.sh run against a sgpu that records each call, one line of arguments each."""
    calls = tmp_path / "calls"
    shim = tmp_path / "sgpu"
    shim.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$CALLS_OUT"\n'
                    '[ "$2" != collect ] || exit "${COLLECT_STATUS:-0}"\n')
    shim.chmod(0o755)
    env = {**_env(tmp_path), "SGPU_CMD": str(shim), "CALLS_OUT": str(calls), **extra}
    if logged:
        with (tmp_path / "slurm.out").open("w") as output:
            done = subprocess.run([str(BIN / "cron_store.sh")], stdout=output,
                                  stderr=subprocess.PIPE, text=True, env=env)
    else:
        done = subprocess.run([str(BIN / "cron_store.sh")], capture_output=True, text=True,
                              env=env)
    return done, calls.read_text().splitlines() if calls.exists() else []


@pytest.mark.parametrize("logged", [False, True], ids=["terminal", "slurm-log"])
@pytest.mark.parametrize("extra, flags", [({}, []), ({"COLLECT_FOR": ""}, []),
                                         ({"COLLECT_FOR": "50m"}, ["--for", "50m"])])
def test_the_scheduled_collector_forwards_only_a_set_duration(tmp_path, logged, extra, flags):
    done, calls = _cron_store(tmp_path, logged=logged, **extra)
    assert done.returncode == 0, done.stderr or done.stdout
    assert shlex.split(calls[0]) == ["store", "collect", "--since", "auto", *flags]


@pytest.mark.parametrize("logged", [False, True], ids=["terminal", "slurm-log"])
def test_a_stopped_scheduled_collect_runs_all_copies_and_keeps_its_status(tmp_path, logged):
    done, calls = _cron_store(tmp_path, logged=logged, COLLECT_FOR="50m", COLLECT_STATUS="75")
    assert done.returncode == 75, done.stderr or done.stdout
    assert calls == ["store collect --since auto --for 50m",
                     "store backup --timeout 1500",
                     "sweep replicate --timeout 1500",
                     "store backup --touch-only"]


@pytest.mark.parametrize("outer, inner", [("1800", 1500), ("600", 450), ("60", 45)])
def test_the_scheduled_copies_give_up_on_their_own_before_their_outer_timeout(
        outer, inner, tmp_path):
    done, calls = _cron_store(tmp_path, REPLICATE_TIMEOUT=outer)
    assert done.returncode == 0, done.stderr or done.stdout
    assert calls == ["store collect --since auto",
                     "store backup --timeout %d" % inner,
                     "sweep replicate --timeout %d" % inner,
                     "store backup --touch-only"], calls
    assert inner < int(outer)
    assert "each snapshot gives up after %ds" % inner in done.stdout
    code = _code(BIN / "cron_store.sh")
    for command in ("backup --timeout", "sweep replicate --timeout"):
        line = next(line for line in code.splitlines() if command in line)
        assert 'timeout -k "$KILL_AFTER" "$outer"' in line, (
            "%s is not under the outer timeout" % command)


@pytest.mark.parametrize("outer", ["30m", "0"])
def test_a_copy_timeout_that_is_not_whole_seconds_skips_the_copies_and_keeps_the_collect(
        outer, tmp_path):
    done, calls = _cron_store(tmp_path, REPLICATE_TIMEOUT=outer)
    assert done.returncode == 0, done.stderr or done.stdout
    assert calls == ["store collect --since auto"], calls
    assert "REPLICATE_TIMEOUT must be" in done.stdout
    assert "nothing was copied, the collect stands" in done.stdout


def test_the_scheduled_collector_leaves_the_floors_to_the_config():
    code = _code(BIN / "cron_store.sh")
    for flag in ("--min-elapsed", "--series-min-elapsed", "--sacct-timeout"):
        assert flag not in code, "%s belongs in store.toml, not in the cron entry" % flag


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_the_script_parses(path):
    done = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_every_store_subcommand_it_calls_exists(path):
    """fslatency.sh calls fs_probe.py instead: it must work when the archive does not."""
    called = set(re.findall(r'"\$\{STORE\[@\]\}"\s+([a-z-]+)', _code(path)))
    known = set()
    for action in cli._parser()._actions:
        if getattr(action, "choices", None):
            known |= set(action.choices)
    assert known, "could not read the subcommand table off the parser"
    unknown = sorted(name for name in called if name not in known)
    assert not unknown, "%s calls %s, which is not a sgpu store command" % (path.name, unknown)
    if path.name not in ("env.sh", "fslatency.sh"):
        assert called, "%s calls nothing through the STORE array" % path.name


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_it_resolves_from_its_own_location(path):
    code = _code(path)
    assert "BASH_SOURCE" in code, "%s resolves from the working directory" % path.name


def test_every_slice_writes_its_own_file():
    code = _code(BIN / "backfill.sh")
    assert "--out" in code, "backfill.sh does not name a file of its own"
    assert re.search(r'--out\s+"\$OUT"', code)


def test_the_part_file_carries_the_index_the_month_and_the_slice():
    code = _code(BIN / "submit.sh")
    assert re.search(r'\$\{?index\}?.*\$month.*\$slice|index.*month.*slice', code)
    assert ".sqlite3" in code


def test_no_slice_ever_waits_on_a_DIFFERENT_slice():
    code = _code(BIN / "submit.sh")
    for whole_array in ("afterany:", "afterok:", "after:"):
        assert whole_array not in code, (
            "%s makes a slice wait on unrelated slices; aftercorr is the per-slice form"
            % whole_array)


def test_the_array_runs_a_FROZEN_COPY_of_the_collector_script():
    code = _code(BIN / "submit.sh")
    assert "$SNAP/backfill.sh" in code, "the array no longer runs a snapshot"
    wrap = [line for line in code.splitlines() if "--wrap=" in line]
    assert wrap, "no --wrap line found"
    assert "$HERE/backfill.sh" not in wrap[0], (
        "the array runs the file in the tree, so editing it changes a job already running")


def test_the_snapshot_is_pointed_at_the_real_env_and_refuses_if_it_is_not():
    code = _code(BIN / "submit.sh")
    assert "env.sh" in code and "sed" in code, "the snapshot no longer redirects env.sh"
    assert "refusing to submit" in code, (
        "a snapshot that cannot find env.sh is submitted anyway")


def test_a_dry_run_leaves_no_snapshot_and_no_manifest(tmp_path):
    code = _code(BIN / "submit.sh")
    assert code.count("trap ") == 1, (
        "more than one EXIT trap: registering a second replaces the first and leaks the rest")
    assert "mktemp -d" in code, "a dry run writes its snapshot to a real path"


def test_the_backfill_gives_a_dense_week_longer_than_the_default():
    code = _code(BIN / "backfill.sh")
    assert "--sacct-timeout" in code, "the backfill no longer widens the enumeration deadline"
    parsed = cli._parser().parse_args(
        ["collect", "--month", "2026-08", "--sacct-timeout", "600"])
    assert parsed.sacct_timeout == 600


def test_the_backfill_reads_its_end_time_in_the_standard_time_format():
    code = _code(BIN / "backfill.sh")
    lookup = next((line for line in code.splitlines() if "scontrol show job" in line), "")
    assert "SLURM_TIME_FORMAT=standard" in lookup, (
        "an inherited SLURM_TIME_FORMAT would print an EndTime that date -d cannot read")
    assert re.search(r'timeout -k \d+ "\$SCONTROL_TIMEOUT"', lookup), (
        "the end-time lookup is no longer bounded")


def test_a_clean_stop_at_the_wall_is_reported_to_slurm_as_success():
    code = _code(BIN / "backfill.sh")
    assert "$STOPPED_EARLY" in code, "backfill.sh no longer recognises the early-stop status"
    assert "exit 0" in code, "an early stop is no longer reported as success"


def test_the_early_stop_status_the_shell_knows_is_the_one_the_tool_returns():
    from sgpu.store import cli as store_cli
    code = _code(BIN / "env.sh")
    match = re.search(r"STOPPED_EARLY=(\d+)", code)
    assert match, "env.sh no longer defines STOPPED_EARLY"
    assert int(match.group(1)) == store_cli.STOPPED_EARLY


def test_more_passes_can_be_chained_onto_a_pass_already_running():
    code = _code(BIN / "submit.sh")
    assert 'previous="$AFTER_ID"' in code, (
        "the chain no longer accepts a seed, so added passes race the running one")
    assert 'aftercorr:$previous' in code


def test_the_seeded_dependency_is_announced():
    code = _code(BIN / "submit.sh")
    assert "chained onto" in code


def test_the_concurrency_cap_is_available_but_not_imposed():
    code = _code(BIN / "submit.sh")
    assert re.search(r'--array="\$TASKS\$\{CONCURRENCY:\+%\$CONCURRENCY\}"', code), (
        "%N is applied unconditionally, so an empty CONCURRENCY would emit a bare %")
    assert re.search(r'CONCURRENCY="\$\{CONCURRENCY:-\}"', code), (
        "the default is not unlimited")


def test_the_starts_are_staggered_so_slurmdbd_is_not_stormed():
    code = _code(BIN / "backfill.sh")
    assert "SLURM_ARRAY_TASK_ID % 12" in code, "no stagger derived from the task id"
    assert "sleep" in code


def test_one_manifest_can_be_split_across_partitions():
    code = _code(BIN / "submit.sh")
    assert re.search(r'if \[ -n "\$\{MANIFEST:-\}" \]', code)
    assert re.search(r'TASKS="\$\{TASKS:-', code)


def test_a_task_reads_its_own_line_of_the_manifest():
    code = _code(BIN / "backfill.sh")
    assert "SLURM_ARRAY_TASK_ID" in _code(BIN / "submit.sh")
    assert "awk" in code and "$1 == want" in code


def test_env_unsets_pythonpath():
    assert re.search(r"^unset PYTHONPATH$", _code(BIN / "env.sh"), re.M)


def test_env_leaves_the_renamed_variables_to_the_tools_own_refusal(tmp_path):
    """sgpu refuses a stale JOBSCOPE_* name itself, so env.sh neither warns nor clears."""
    from sgpu import _legacy

    assert {"JOBSCOPE_CONFIG", "JOBSCOPE_PROM_URL"} <= set(_legacy.SCOPE)
    assert "JOBSCOPE" not in _code(BIN / "env.sh")
    done = subprocess.run(
        ["bash", "-c", '. "%s/env.sh" || exit 1; echo "C=${JOBSCOPE_CONFIG:-}"' % BIN],
        capture_output=True, text=True,
        env={**_env(tmp_path), "JOBSCOPE_CONFIG": "/old/jobscope.toml",
             "JOBSCOPE_PROM_URL": "http://old.example.org"})
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "C=/old/jobscope.toml", (
        "env.sh cleared JOBSCOPE_CONFIG, which disarms sgpu._legacy's refusal")
    assert "JOBSCOPE" not in done.stderr, done.stderr


def test_env_suggests_no_replacement_for_a_variable_that_has_none():
    assert "SGPU_SCOPE_ROOT" not in _code(BIN / "env.sh")


def test_env_sources_cleanly_under_set_u_with_only_the_command_named(tmp_path):
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "%s/env.sh" || exit 1; echo "R=$SGPU_ROOT"' % BIN],
        capture_output=True, text=True,
        env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path),
                                  **sgpu_command.environment(tmp_path / "sgpu-command")),
        cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "R=%s" % BIN.parents[1]


def _backfill_dir(tmp_path, config: str) -> str:
    named = tmp_path / "store.toml"
    named.write_text(config)
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "%s/env.sh" || exit 1; echo "$BACKFILL_DIR"' % BIN],
        capture_output=True, text=True,
        env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path),
                                  SGPU_STORE_CONFIG=str(named),
                                  **sgpu_command.environment(tmp_path / "sgpu-command")),
        cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_an_unconfigured_clone_keeps_its_backfill_artifacts_under_out(tmp_path):
    """An empty backfill_to falls back here: only the shell knows the checkout path."""
    assert _backfill_dir(tmp_path, '[store]\ncollect_to = "%s"\n' % tmp_path) == str(
        BIN.parents[1] / "out" / "store_backfill")


def test_a_configured_backfill_directory_wins_over_the_checkout(tmp_path):
    where = tmp_path / "somewhere" / "store_backfill"
    assert _backfill_dir(
        tmp_path,
        '[store]\ncollect_to = "%s"\nbackfill_to = "%s"\n' % (tmp_path, where)) == str(where)


def _sgpu_cmd(root: pathlib.Path) -> str:
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "%s/bin/store/env.sh" >/dev/null 2>&1; echo "$SGPU_CMD"' % root],
        capture_output=True, text=True,
        env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(root)))
    return done.stdout.strip()


def _fake_root(tmp_path: pathlib.Path, *, venv: bool, container: bool) -> pathlib.Path:
    root = tmp_path / "root"
    (root / "bin" / "store").mkdir(parents=True)
    (root / "bin" / "store" / "env.sh").write_text((BIN / "env.sh").read_text())
    for made, where in ((venv, ".venv/bin/sgpu"), (container, "container/sgpu-container")):
        if not made:
            continue
        target = root / where
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("#!/bin/bash\nexit 0\n")
        target.chmod(0o755)
    return root


@pytest.mark.parametrize("probe, flock_status, timeout_status", [
    ("1", "sleep", 137), ("1", "sleep", 124), ("0", "0", 137), ("0.5", "0", 137),
    ("1", "75", 137), ("x", "0", 137), ("-1", "0", 137), (".5", "0", 137), ("1.", "0", 137),
])
def test_env_deploy_lock_deadline(tmp_path, probe, flock_status, timeout_status):
    root = _fake_root(tmp_path, venv=True, container=False)
    (root / ".deploy.lock").touch()
    tools = tmp_path / "tools"
    tools.mkdir()
    calls = tmp_path / "timeout.calls"
    flock = tools / "flock"
    flock.write_text("#!/bin/sh\n" + ("exec /bin/sleep 30\n" if flock_status == "sleep"
                                     else "exit %s\n" % flock_status))
    flock.chmod(0o755)
    timeout = tools / "timeout"
    timeout.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "%s"\n%s "$@"\n'
                       'status=$?\ncase $status in 124|137) exit %s ;; esac\nexit "$status"\n'
                       % ("%s", calls, shutil.which("timeout"), timeout_status))
    timeout.chmod(0o755)
    ran = tmp_path / "ran"
    sgpu = root / ".venv" / "bin" / "sgpu"
    sgpu.write_text('#!/bin/sh\n: > "%s"\n' % ran)
    started = time.monotonic()
    done = subprocess.run(
        ["bash", "-c", '. "$1" || exit 1; "$SGPU_CMD"', "env",
         str(root / "bin" / "store" / "env.sh")],
        env=child_env.environment({}, PATH="%s:/usr/bin:/bin" % tools,
                                  SGPU_LOCK_PROBE_SECONDS=probe, RESOLVE_STORE_PATHS="0"),
        capture_output=True, text=True, timeout=20)
    assert time.monotonic() - started < 20
    if flock_status == "sleep":
        assert done.returncode == 1, done.stderr
        assert ("env.sh: the lock service of %s did not answer in 11 s, so nothing keeps "
                "a deploy apart from running scripts, and nothing runs" % root) in done.stderr
    elif probe not in ("0", "0.5", "1"):
        assert done.returncode == 1
        assert "SGPU_LOCK_PROBE_SECONDS" in done.stderr
        assert not calls.exists()
    elif flock_status == "75":
        assert done.returncode == 1
        assert "a deploy into %s is under way" % root in done.stderr
    else:
        assert done.returncode == 0, done.stderr
        assert ran.exists()
        assert calls.exists() == (probe != "0")
        if probe == "0.5":
            assert "-s KILL 10.5 flock" in calls.read_text()
    if done.returncode:
        assert not ran.exists()


def test_the_venv_answers_when_there_is_one(tmp_path):
    """A checkout keeps the venv: it picks up edits without an image rebuild."""
    root = _fake_root(tmp_path, venv=True, container=True)
    assert _sgpu_cmd(root) == str(root / ".venv" / "bin" / "sgpu")


def test_the_container_answers_when_there_is_no_venv(tmp_path):
    """A deployment works unedited: env.sh finds the container wrapper with no rewrite."""
    root = _fake_root(tmp_path, venv=False, container=True)
    assert _sgpu_cmd(root) == str(root / "container" / "sgpu-container")


def test_neither_present_still_names_the_venv(tmp_path):
    """Fail as a missing install, not as an empty command."""
    root = _fake_root(tmp_path, venv=False, container=False)
    assert _sgpu_cmd(root) == str(root / ".venv" / "bin" / "sgpu")


def _store_tree(tmp_path: pathlib.Path) -> pathlib.Path:
    """A checkout under tmp_path with this tree's store scripts, so env.sh's fallback is there."""
    root = tmp_path / "root"
    (root / "bin" / "store").mkdir(parents=True)
    for script in SCRIPTS:
        shutil.copy(script, root / "bin" / "store" / script.name)
    return root


def _unresolved(env: dict) -> dict:
    """``env`` without the store paths, so env.sh asks sgpu for them."""
    return {name: value for name, value in env.items()
            if name not in ("SGPU_STORE_PARTS", "BACKFILL_DIR")}


SOURCED = ('set -u; . "$1/bin/store/env.sh" && mkdir -p "$BACKFILL_DIR/logs"; '
           'echo "status=$? P=${SGPU_STORE_PARTS-unset} B=${BACKFILL_DIR-unset}"')


def _sourced(tmp_path: pathlib.Path, root: pathlib.Path, env: dict) -> subprocess.CompletedProcess:
    """Source root's env.sh and create its backfill log directory, as the guide does."""
    return subprocess.run(["bash", "-c", SOURCED, "sourced", str(root)], capture_output=True,
                          text=True, cwd=str(tmp_path), env=env)


def test_env_runs_no_command_inside_an_export():
    """export VAR=$(cmd) succeeds whatever cmd did, so a failed resolution would go unseen."""
    exports = [line for line in _code(BIN / "env.sh").splitlines() if "export " in line]
    assert exports, "env.sh exports nothing; the filter stopped matching"
    assert not [line for line in exports if "$(" in line], exports


@pytest.mark.parametrize("fault, text, said", [
    ("missing", None, "cannot read"),
    ("malformed", "[store\n", "cannot parse"),
])
def test_a_bad_store_config_stops_env_before_anything_is_created(tmp_path, fault, text, said):
    root = _store_tree(tmp_path)
    chosen = tmp_path / ("%s.toml" % fault)
    if text is not None:
        chosen.write_text(text)
    done = _sourced(tmp_path, root,
                    {**_unresolved(_env(tmp_path)), "SGPU_STORE_CONFIG": str(chosen)})
    assert done.stdout.strip() == "status=1 P=unset B=unset", done.stdout + done.stderr
    assert "sgpu store: error: %s %s" % (said, chosen) in done.stderr, "sgpu's error was lost"
    assert "env.sh: sgpu could not resolve the store paths (above), so nothing runs." \
        in done.stderr
    assert not (root / "out").exists(), "it fell back to the checkout's out/"


@pytest.mark.parametrize("fails", ["parts", "backfill"])
def test_env_exports_no_store_path_when_one_cannot_be_resolved(tmp_path, fails):
    shim = tmp_path / "sgpu"
    shim.write_text('#!/bin/bash\n[ "$4" = %s ] && { echo "sgpu store: error: no $4" >&2; exit 2; }\n'
                    'echo "%s/$4"\n' % (fails, tmp_path))
    shim.chmod(0o755)
    root = _store_tree(tmp_path)
    done = _sourced(tmp_path, root, {**_unresolved(_env(tmp_path)), "SGPU_CMD": str(shim)})
    assert done.stdout.strip() == "status=1 P=unset B=unset", done.stdout + done.stderr
    assert "sgpu store: error: no %s" % fails in done.stderr, "sgpu's error was lost"
    assert "env.sh: sgpu could not resolve the store paths (above)" in done.stderr
    assert not (root / "out").exists() and not (tmp_path / "backfill").exists()


@pytest.mark.parametrize("backfill_to", [None, "chosen-backfill"])
def test_a_store_config_without_a_backfill_path_falls_back_to_the_checkout(tmp_path,
                                                                          backfill_to):
    root = _store_tree(tmp_path)
    chosen = tmp_path / "chosen.toml"
    text = '[store]\ncollect_to = "%s"\n' % (tmp_path / "archive")
    if backfill_to:
        text += 'backfill_to = "%s"\n' % (tmp_path / backfill_to)
    chosen.write_text(text)
    done = _sourced(tmp_path, root,
                    {**_unresolved(_env(tmp_path)), "SGPU_STORE_CONFIG": str(chosen)})
    want = tmp_path / backfill_to if backfill_to else root / "out" / "store_backfill"
    assert done.stdout.strip() == "status=0 P=%s B=%s" % (
        tmp_path / "archive" / "parts", want), done.stdout + done.stderr
    assert (want / "logs").is_dir()


def test_a_reused_manifest_reaches_no_sbatch_when_the_store_config_is_missing(tmp_path):
    """With SGPU_STORE_PARTS given and a manifest reused, only env.sh reads the configuration."""
    root = _store_tree(tmp_path)
    manifest = tmp_path / "parts.tsv"
    manifest.write_text("1\t2026-07\t1\t%s\n" % (tmp_path / "parts" / "01-2026-07-1.sqlite3"))
    missing = tmp_path / "missing.toml"
    env = {**_unresolved(_submitting(tmp_path)),
           **sgpu_command.environment(tmp_path / "sgpu-command"),
           "SGPU_STORE_PARTS": str(tmp_path / "parts"), "MANIFEST": str(manifest),
           "SGPU_STORE_CONFIG": str(missing)}
    done = subprocess.run(["bash", str(root / "bin" / "store" / "submit.sh")],
                          capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert done.returncode == 1, done.stdout + done.stderr
    assert not (tmp_path / "wraps").exists(), "it submitted with no configuration to read"
    assert "sgpu store: error: cannot read %s" % missing in done.stderr, done.stderr
    assert not (root / "out").exists(), "it fell back to the checkout's out/"


def test_the_latency_sweep_asks_sgpu_for_nothing(tmp_path):
    """fslatency.sh measures the filesystems when the store configuration or sgpu does not."""
    asked = tmp_path / "asked"
    shim = tmp_path / "sgpu"
    shim.write_text('#!/bin/sh\necho "$*" >> "%s"\nexit 2\n' % asked)
    shim.chmod(0o755)
    probed = tmp_path / "probed"
    probed.mkdir()
    done = subprocess.run([str(BIN / "fslatency.sh"), "--dry-run"], capture_output=True,
                          text=True, timeout=60,
                          env={**_unresolved(_env(tmp_path)), "SGPU_CMD": str(shim),
                               "SGPU_STORE_CONFIG": str(tmp_path / "missing.toml"),
                               "FS_PROBE_PATHS": str(probed),
                               "FSLATENCY_CSV": str(tmp_path / "latency.csv")})
    assert done.returncode == 0, done.stderr
    assert "would run stat flock posix sqlite bulk" in done.stdout, done.stdout
    assert not asked.exists(), "it asked sgpu for %s" % asked.read_text()


def _installed_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """A checkout whose configuration is only in configfiles/ and whose .venv/bin/sgpu is a
    non-editable copy of sgpu, which finds no checkout. Its sweep replicate call records the
    sweep configuration it was given and the store and replicas that configuration names."""
    import sgpu

    site = tmp_path / "site"
    shutil.copytree(pathlib.Path(sgpu.__file__).resolve().parent, site / "sgpu",
                    ignore=shutil.ignore_patterns("__pycache__"))
    root = tmp_path / "root"
    (root / "bin" / "store").mkdir(parents=True)
    for name in ("env.sh", "cron_store.sh"):
        shutil.copy(BIN / name, root / "bin" / "store" / name)
    (root / "configfiles").mkdir()
    (root / "configfiles" / "sweep.toml").write_text(
        '[paths]\nbase = "%s"\ndb = "%s"\ndb_replicas = ["%s", "%s"]\n'
        % (tmp_path / "sweep", tmp_path / "db" / "idle.sqlite3", tmp_path / "copy-a.sqlite3",
           tmp_path / "copy-b.sqlite3"))
    (root / "configfiles" / "store.toml").write_text(
        '[store]\ncollect_to = "%s"\n' % (tmp_path / "archive"))
    shim = root / ".venv" / "bin" / "sgpu"
    shim.parent.mkdir(parents=True)
    python = "PYTHONPATH=%s %s -m sgpu" % (shlex.quote(str(site)), shlex.quote(sys.executable))
    shim.write_text(
        '#!/bin/bash\n'
        'if [ "$1 $2" = "sweep replicate" ]; then\n'
        '    printf "replicate config=%%s store=%%s replicas=%%s\\n" "${SGPU_SWEEP_CONFIG-unset}" '
        '"$(%s sweep config path store)" "$(%s sweep config path replicas)" >> "$CALLS_OUT"\n'
        '    exit 0\n'
        'fi\n'
        'printf "%%s\\n" "$*" >> "$CALLS_OUT"\n' % (python, python))
    shim.chmod(0o755)
    return root


def _replicated(tmp_path: pathlib.Path, **extra: str) -> str:
    root = _installed_root(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    calls = tmp_path / "calls"
    done = subprocess.run(
        [str(root / "bin" / "store" / "cron_store.sh")], capture_output=True, text=True,
        cwd=str(elsewhere), timeout=120,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "home"), "CALLS_OUT": str(calls),
             "BACKFILL_DIR": str(tmp_path / "backfill"),
             "SGPU_STORE_PARTS": str(tmp_path / "parts"), **extra})
    assert done.returncode == 0, done.stderr or done.stdout
    return next(line for line in calls.read_text().splitlines()
                if line.startswith("replicate "))


def test_a_scheduled_replicate_reads_the_checkouts_sweep_config_with_a_non_editable_install(
        tmp_path):
    assert _replicated(tmp_path) == "replicate config=%s store=%s replicas=%s:%s" % (
        tmp_path / "root" / "configfiles" / "sweep.toml", tmp_path / "db" / "idle.sqlite3",
        tmp_path / "copy-a.sqlite3", tmp_path / "copy-b.sqlite3")


def test_a_sweep_config_named_by_hand_still_wins_over_the_checkouts(tmp_path):
    chosen = tmp_path / "chosen.toml"
    chosen.write_text('[paths]\ndb = "%s"\n' % (tmp_path / "chosen.sqlite3"))
    assert _replicated(tmp_path, SGPU_SWEEP_CONFIG=str(chosen)) == (
        "replicate config=%s store=%s replicas=" % (chosen, tmp_path / "chosen.sqlite3"))


def test_only_the_submitter_knows_about_slurm():
    for name in ("env.sh", "backfill.sh"):
        code = _code(BIN / name)
        for word in ("sbatch", "--array", "--cpus-per-task", "--job-name", "--mem",
                     "#SBATCH", "#SCRON"):
            assert word not in code, "%s knows about Slurm: %r" % (name, word)


def test_the_root_is_defined_in_one_place():
    assert "SGPU_ROOT=" in _code(BIN / "env.sh")
    for name in ("backfill.sh", "submit.sh"):
        assert "SGPU_ROOT=" not in _code(BIN / name), "%s redefines SGPU_ROOT" % name


def test_the_submitter_names_a_whole_allocation():
    code = _code(BIN / "submit.sh")
    for flag in ("--partition=", "--time=", "--cpus-per-task=", "--mem=", "--job-name=",
                 "--output="):
        assert flag in code, "submit.sh asks for no %s" % flag
    assert re.search(r'mkdir -p "\$LOGS"', code), "Slurm will not create the log directory"


def test_the_submitter_wraps_rather_than_submitting_the_script():
    code = _code(BIN / "submit.sh")
    assert "--wrap=" in code


def test_the_submitter_can_be_asked_what_it_would_do(tmp_path):
    code = _code(BIN / "submit.sh")
    assert "DRY" in code


@pytest.mark.parametrize("limit, seconds", [
    ("10", 5 * 60), ("90", 81 * 60), ("90:30", 81 * 60), ("12:00:00", 690 * 60),
    ("1-00", 1410 * 60), ("1-00:30", 1440 * 60), ("2-00:00:00", 2850 * 60),
], ids=["shortest", "minutes", "minutes-seconds", "hours-minutes-seconds", "days-hours",
        "days-hours-minutes", "days-hours-minutes-seconds"])
def test_the_for_submit_computes_from_each_time_limit_form_is_one_the_tool_accepts(
        tmp_path, limit, seconds):
    from sgpu.scope import config as jconfig

    done = subprocess.run(["bash", "-c", 'DRY=1 "%s/submit.sh" 2026-07 2>&1' % BIN],
                          capture_output=True, text=True, env={**_env(tmp_path), "TIME": limit})
    assert done.returncode == 0, done.stdout[-800:]
    given = re.findall(r"--for '([^']*)'", done.stdout)
    assert len(given) == 1, done.stdout[-800:]
    assert jconfig.parse_duration(given[0]) == seconds, given


def test_the_job_name_is_constant_so_squeue_can_match_it():
    code = _code(BIN / "submit.sh")
    assert re.search(r'--job-name="\$JOB_NAME"', code), (
        "the job name is not passed verbatim; `squeue -n $JOB_NAME` will match nothing")
    assert not re.search(r'--job-name="\$JOB_NAME-\$month"', code)


def test_the_month_is_still_discoverable_per_task():
    code = _code(BIN / "submit.sh")
    assert "$month" in code and "$slice" in code
    assert "%A_%a" in code, "the log name cannot identify which task wrote it"


def test_the_submitter_prints_how_to_cancel_what_it_just_submitted():
    code = _code(BIN / "submit.sh")
    assert "scancel" in code


def test_an_argument_that_is_not_a_month_is_refused_before_anything_is_submitted(tmp_path):
    done = subprocess.run(["bash", str(BIN / "submit.sh"), "not-a-month"],
                          capture_output=True, text=True,
                          env={**_env(tmp_path), "DRY": "1"})
    assert done.returncode != 0
    assert "YYYY-MM" in done.stderr or "YYYY-MM" in done.stdout


def test_help_is_help_and_submits_nothing(tmp_path):
    env = _env(tmp_path)
    called = tmp_path / "sbatch-called"
    sbatch = tmp_path / "tools" / "sbatch"
    sbatch.write_text('#!/bin/sh\necho "$*" >> %s\n' % shlex.quote(str(called)))
    sbatch.chmod(0o755)
    done = subprocess.run(["bash", str(BIN / "submit.sh"), "--help"],
                          capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr
    assert "submit.sh" in done.stdout
    assert not called.exists(), "--help submitted: %s" % called.read_text()


def test_help_says_where_the_partition_and_account_come_from(tmp_path):
    done = subprocess.run(["bash", str(BIN / "submit.sh"), "--help"],
                          capture_output=True, text=True, env=_env(tmp_path))
    assert done.returncode == 0, done.stderr
    for word in ("SGPU_SLURM_PARTITION", "SGPU_SLURM_ACCOUNT", "DRY=1", "MANIFEST="):
        assert word in done.stdout, word


def _env(tmp_path):
    """A child's environment with store config, parts and backfill under tmp_path, the sgpu
    under test, and first on PATH tmp_path/tools, where a test puts its own stand-ins.

    A checkout that is also a deployment has its site store.toml in configfiles/, which env.sh
    would otherwise pick up, and submit.sh would mkdir the real archive's parts directory.
    """
    tools = tmp_path / "tools"
    tools.mkdir(exist_ok=True)
    config = tmp_path / "store.toml"
    if not config.exists():
        config.write_text('[store]\ncollect_to = "%s"\n' % tmp_path)
    return child_env.environment(
        {}, first=[tools], PATH=os.environ["PATH"], HOME=str(tmp_path),
        **sgpu_command.environment(tmp_path / "sgpu-command"), SGPU_STORE_CONFIG=str(config),
        BACKFILL_DIR=str(tmp_path / "store_backfill"),
        SGPU_STORE_PARTS=str(tmp_path / "store_backfill" / "parts"))


def test_the_stop_deadline_is_derived_from_the_time_limit():
    code = _code(BIN / "submit.sh")
    assert "--for" in code, "submit.sh does not pass --for at all"
    assert re.search(r"FOR_SECONDS|_seconds_of|TIME_SECONDS", code), (
        "--for is not computed from TIME")


def test_the_deadline_leaves_margin_under_the_wall(tmp_path):
    for limit, want_max in (("12:00:00", 12 * 3600), ("2-00:00:00", 48 * 3600)):
        done = subprocess.run(["bash", "-c", 'DRY=1 "%s/submit.sh" 2026-07 2>&1' % BIN],
                              capture_output=True, text=True, env={**_env(tmp_path), "TIME": limit})
        found = re.search(r"--for\s+'?(\d+)m", done.stdout)
        assert found, "no --for in the submitted command:\n%s" % done.stdout[-800:]
        seconds = int(found.group(1)) * 60
        assert 0 < seconds < want_max, "--for %ss is not under the %ss wall" % (seconds, want_max)
        assert want_max - seconds <= 3600, "more than an hour of the allocation is unused"


def test_the_partition_and_limit_can_be_overridden_without_editing_the_file():
    code = _code(BIN / "submit.sh")
    assert re.search(r'PARTITION="\$\{PARTITION:-', code)
    assert re.search(r'TIME="\$\{TIME:-', code)


def test_no_site_partition_is_baked_in():
    """With no PARTITION or SGPU_SLURM_PARTITION, Slurm's own default partition is used."""
    code = _code(BIN / "submit.sh")
    assert re.search(r'^PARTITION="\$\{PARTITION:-\$\{SGPU_SLURM_PARTITION:-\}\}"$', code, re.M)
    assert re.search(r'\$\{PARTITION:\+--partition="\$PARTITION"\}', code), (
        "an unset partition would be passed as an empty --partition")
    assert not re.search(r"--(partition|account)=[A-Za-z0-9]", code), code


@pytest.mark.parametrize("given, partition, account", [
    ({}, None, None),
    ({"SGPU_SLURM_PARTITION": "cpu_q", "SGPU_SLURM_ACCOUNT": "lab_q"}, "cpu_q", "lab_q"),
    ({"SGPU_SLURM_PARTITION": "cpu_q", "SGPU_SLURM_ACCOUNT": "lab_q",
      "PARTITION": "other_q", "ACCOUNT": "lab_r"}, "other_q", "lab_r"),
], ids=["unset", "site-wide", "per-run"])
def test_the_plan_names_a_partition_and_account_only_when_given(tmp_path, given, partition,
                                                                  account):
    done = subprocess.run(["bash", "-c", 'DRY=1 "%s/submit.sh" 2026-07 2>&1' % BIN],
                          capture_output=True, text=True, env={**_env(tmp_path), **given})
    assert done.returncode == 0, done.stdout[-800:]
    plan = next(line for line in done.stdout.splitlines() if line.startswith("sbatch "))
    assert re.findall(r"--partition=(\S+)", plan) == ([partition] if partition else []), plan
    assert re.findall(r"--account=(\S+)", plan) == ([account] if account else []), plan


def test_a_dry_run_leaves_no_manifest_behind(tmp_path):
    import os as _os
    env = _env(tmp_path)
    where = env["BACKFILL_DIR"]
    done = subprocess.run(
        ["bash", "-c", 'DRY=1 "%s/submit.sh" 2026-07 >/dev/null 2>&1' % BIN],
        capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stderr or done.stdout
    left = sorted(n for n in _os.listdir(where) if n not in ("logs", "parts")) \
        if _os.path.isdir(where) else []
    assert not left, "a dry run left a submission or manifest behind: %s" % left


STAMP = "2026-11-11T120000Z"


def _submitting(tmp_path) -> dict:
    """_env with a clock stuck in one second, an sbatch that records each --wrap and answers a
    job id, and an sgpu that gives every month two slices and records what collect is handed."""
    env = _env(tmp_path)
    tools = tmp_path / "tools"
    scripts = {
        "date": '#!/bin/sh\ncase "$*" in *%%H%%M%%S*) echo %s ;; *) exec %s "$@" ;; esac\n' % (
            STAMP, shutil.which("date")),
        "sbatch": ('#!/bin/bash\nfor a; do case "$a" in --wrap=*) printf "%%s\\0" "${a#--wrap=}"'
                   ' >> "%s" ;; esac; done\necho 4242\n' % (tmp_path / "wraps")),
        "sgpu": ('#!/bin/bash\ncase "$2" in\n    slices) echo 2 ;;\n'
                 '    collect) printf "%%s\\0" "$@" > "%s" ;;\nesac\n' % (tmp_path / "collected")),
    }
    for name, text in scripts.items():
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    return {**env, "SGPU_CMD": str(tools / "sgpu")}


def _submitted_wraps(tmp_path, env, *months, script=BIN / "submit.sh") -> list:
    for month in months:
        done = subprocess.run(["bash", str(script), month], capture_output=True, text=True,
                              env=env, cwd=str(tmp_path))
        assert done.returncode == 0, done.stdout + done.stderr
    return (tmp_path / "wraps").read_text().split("\0")[:-1]


def test_two_submissions_in_one_second_keep_their_own_snapshot_and_manifest(tmp_path):
    env = _submitting(tmp_path)
    wraps = [shlex.split(wrap) for wrap in _submitted_wraps(tmp_path, env, "2026-07", "2026-08")]
    (first_script, first), (second_script, second) = [wrap[:2] for wrap in wraps]
    assert STAMP in first and STAMP in second, "the stopped clock did not take"
    assert first != second, "the second submission rewrote the first one's manifest"
    assert first_script != second_script and pathlib.Path(first_script).is_file()
    for manifest, month in ((first, "2026-07"), (second, "2026-08")):
        rows = pathlib.Path(manifest).read_text().splitlines()
        assert [row.split("\t")[1] for row in rows] == [month, month], rows


def test_the_batch_job_hands_the_collector_exactly_the_paths_and_partitions_given(tmp_path):
    copy = tmp_path / "it's a \"$checkout\"" / "bin" / "store"
    copy.mkdir(parents=True)
    for script in SCRIPTS:
        shutil.copy(script, copy / script.name)
    backfill = tmp_path / "back fill's $(dir)"
    partitions = ["it's", "*", "a;b", "$(touch${IFS}injected)", "`id`", "\\z", 'x"y']
    env = {**_submitting(tmp_path), "BACKFILL_DIR": str(backfill),
           "SGPU_STORE_PARTS": str(backfill / "parts"), "ONLY_PARTITION": " ".join(partitions)}
    wrap, = _submitted_wraps(tmp_path, env, "2026-07", script=copy / "submit.sh")

    ran = subprocess.run(["/bin/sh", "-c", wrap], capture_output=True, text=True,
                         env={**env, "SLURM_ARRAY_TASK_ID": "2", "STAGGER": "0"},
                         cwd=str(tmp_path))
    assert ran.returncode == 0, ran.stdout + ran.stderr
    argv = (tmp_path / "collected").read_text().split("\0")[:-1]
    assert argv[:2] == ["store", "collect"], argv
    assert [argv[at + 1] for at, word in enumerate(argv) if word == "--partition"] == partitions
    assert argv[argv.index("--out") + 1] == str(backfill / "parts" / "02-2026-07-2.sqlite3")
    assert not (tmp_path / "injected").exists(), "a partition name was run as a command"


def test_the_backfiller_prefers_the_jobs_real_wall_over_the_for_it_was_given():
    code = _code(BIN / "backfill.sh")
    assert "SLURM_JOB_ID" in code and "EndTime" in code
    assert re.search(r'wall=\$\(\(\s*ends_at - margin\s*\)\)', code), (
        "no margin subtracted from the wall")
    assert re.search(r'margin=\$\(\(\s*remaining / 10\s*\)\)', code)
    assert re.search(r'"\$margin"\s+-lt\s+300', code)
    assert re.search(r'"\$margin"\s+-gt\s+1800', code)
    assert re.search(r'timeout -k \d+ "\$SCONTROL_TIMEOUT" scontrol', code), (
        "the lookup is unbounded")


NOW = 1_800_000_000


def _backfill(tmp_path, *flags, ends_in=None, setup=0, hangs=False, **extra):
    """backfill.sh on one manifest row, on a clock that ``date +%s`` reads and only ``sleep`` and
    scontrol move: scontrol takes ``setup`` seconds and says the job ends ``ends_in`` seconds
    after the start, or hangs. Returns the run, what collect was handed (None when it was not
    called) and the clock at the end."""
    env = _submitting(tmp_path)
    tools, clock = tmp_path / "tools", tmp_path / "clock"
    clock.write_text("%d\n" % NOW)
    move = 'echo $(( $(cat "{0}") + {1} )) > "{0}"\n'
    end = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(NOW + (ends_in or 0)))
    scripts = {
        "date": '#!/bin/bash\n[ "$*" = "+%s" ] && exec cat "{}"\nexec {} "$@"\n'.format(
            clock, shutil.which("date")),
        "sleep": "#!/bin/bash\n" + move.format(clock, "$1"),
        "scontrol": "#!/bin/bash\n" + move.format(clock, setup)
                    + ("exec %s 30\n" % shutil.which("sleep") if hangs else "")
                    + "echo JobId=7 JobState=RUNNING EndTime=%s Partition=test\n" % end,
    }
    for name, text in scripts.items():
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    manifest = tmp_path / "parts.tsv"
    manifest.write_text("1\t2026-07\t1\t%s\n" % (tmp_path / "parts" / "01-2026-07-1.sqlite3"))
    job = {"SLURM_JOB_ID": "7"} if ends_in is not None or hangs else {}
    done = subprocess.run(["bash", str(BIN / "backfill.sh"), str(manifest), "1", *flags],
                          capture_output=True, text=True, timeout=20,
                          env={**env, "TZ": "UTC", **job, **extra})
    collected = tmp_path / "collected"
    argv = collected.read_text().split("\0")[:-1] if collected.exists() else None
    return done, argv, int(clock.read_text())


@pytest.mark.parametrize("flags, ends_in, task, budget", [
    (("--for", "1h"), 7200, None, 3600),
    (("--for", "690m"), 3600, None, 3600 - 360),
    ((), 7200, "5", 7200 - 720 - 75),
    (("--for", "2h"), None, "5", 7200 - 75),
], ids=["asked-ends-first", "job-ends-first", "job-less-stagger", "asked-less-stagger"])
def test_the_collector_gets_the_earlier_deadline_less_the_stagger(tmp_path, flags, ends_in, task,
                                                                   budget):
    extra = {"SLURM_ARRAY_TASK_ID": task, "STAGGER": "15"} if task else {}
    done, argv, _clock = _backfill(tmp_path, *flags, ends_in=ends_in, **extra)
    assert done.returncode == 0, done.stdout + done.stderr
    assert argv is not None and argv[argv.index("--for") + 1] == "%ds" % budget, argv


@pytest.mark.parametrize("flags, ends_in, setup, task", [
    (("--for", "690m"), 300, 0, None),
    (("--for", "2m"), 7200, 0, "5"),
    (("--for", "2m"), 7200, 90, None),
], ids=["job-nearly-over", "stagger-uses-the-budget", "setup-uses-the-budget"])
def test_a_budget_used_up_before_collecting_stops_without_collecting(tmp_path, flags, ends_in,
                                                                     setup, task):
    extra = {"SLURM_ARRAY_TASK_ID": task, "STAGGER": "15"} if task else {}
    done, argv, clock = _backfill(tmp_path, *flags, ends_in=ends_in, setup=setup, **extra)
    assert done.returncode == 0, "the next pass would not run:\n" + done.stdout + done.stderr
    assert argv is None, "collect ran with too little time left: %s" % argv
    assert "nothing collected" in done.stdout
    assert clock == NOW + setup, "it slept through a stagger it had no time for"
    assert not list(tmp_path.glob("parts/*.done"))


def _collector(tmp_path, status, marks):
    """An sgpu whose collect exits status, first marking its --out finished when marks is set."""
    fake = tmp_path / "collector"
    fake.write_text('#!/bin/bash\nwhile [ $# -gt 0 ]; do [ "$1" = --out ] && out="$2"; shift; done\n'
                    + ('touch "$out%s"\n' % cli.DONE_SUFFIX if marks else "")
                    + "exit %d\n" % status)
    fake.chmod(0o755)
    return str(fake)


@pytest.mark.parametrize("status, marks", [(0, True), (0, False), (cli.STOPPED_EARLY, False),
                                           (1, False)],
                         ids=["finished", "unmarked", "stopped", "failed"])
def test_the_backfiller_leaves_the_finished_marker_to_the_collector(tmp_path, status, marks):
    done, _argv, _clock = _backfill(tmp_path, "--for", "1h",
                                    SGPU_CMD=_collector(tmp_path, status, marks))
    marker = pathlib.Path("%s%s" % (tmp_path / "parts" / "01-2026-07-1.sqlite3", cli.DONE_SUFFIX))
    assert done.returncode == (1 if status == 1 else 0), done.stdout + done.stderr
    assert marker.exists() is marks, "backfill.sh wrote the marker that only collect may write"
    report = "done  : %s" % marker if marks else "done  : <not marked: exit %d>" % status
    assert report in done.stdout.splitlines(), done.stdout


def test_a_scheduler_lookup_that_hangs_is_abandoned_and_the_asked_budget_kept(tmp_path):
    done, argv, _clock = _backfill(tmp_path, "--for", "1h", hangs=True, SCONTROL_TIMEOUT="1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "scontrol gave no end time for job 7 within 1s" in done.stdout
    assert argv is not None and argv[argv.index("--for") + 1] == "3600s", argv


@pytest.mark.parametrize("given", ["90", "1h30m", "0m", "m", "1.5h"])
def test_a_for_the_collector_would_refuse_is_refused_before_anything_runs(tmp_path, given):
    done, argv, _clock = _backfill(tmp_path, "--for", given, ends_in=7200)
    assert done.returncode == 2, done.stdout
    assert "--for %s is not a duration above 0" % given in done.stderr
    assert argv is None


def test_the_two_scripts_agree_about_the_margin():
    submit, runner = _code(BIN / "submit.sh"), _code(BIN / "backfill.sh")
    for fragment in ("/ 10", "300", "1800"):
        assert fragment in submit and fragment in runner, (
            "%r appears in only one of the two margin computations" % fragment)


def _planned(tmp_path, limit):
    env = {**_submitting(tmp_path), "TIME": limit, "DRY": "1"}
    return subprocess.run(["bash", str(BIN / "submit.sh"), "2026-07"], capture_output=True,
                          text=True, env=env, cwd=str(tmp_path))


@pytest.mark.parametrize("limit, minutes", [
    ("45", 40), ("90", 81), ("90:30", 81), ("12:00:00", 690), ("08:09:00", 459),
    ("1-00", 1410), ("2-12", 3570), ("1-00:00", 1410), ("1-06:30", 1800),
    ("1-00:00:00", 1410), ("0-02:00:30", 108),
])
def test_every_slurm_time_limit_form_gives_the_task_its_length_less_the_margin(
        tmp_path, limit, minutes):
    done = _planned(tmp_path, limit)
    assert done.returncode == 0, done.stdout + done.stderr
    plan = next(line for line in done.stdout.splitlines() if line.startswith("sbatch "))
    assert "--time=%s " % limit in plan, plan
    assert re.findall(r"--for '(\d+)m'", plan) == [str(minutes)], plan


@pytest.mark.parametrize("limit", ["abc", " 90", "1h", "1.5", ":30", "1:", "1:2:3:4", "1-",
                                   "-5", "1-2-3", "1-00:00:00:00", "UNLIMITED", "1234567890"])
def test_a_time_limit_in_no_slurm_form_is_refused_before_anything_is_made(tmp_path, limit):
    done = _planned(tmp_path, limit)
    assert done.returncode == 2, done.stdout + done.stderr
    assert "TIME=%s is not a time limit this script can read" % limit in done.stderr
    assert "days-hours:minutes" in done.stderr
    assert not done.stdout and not (tmp_path / "store_backfill").exists()


@pytest.mark.parametrize("limit", ["0", "0:00", "0-0", "00:00:00"])
def test_a_time_limit_of_zero_is_refused_as_no_deadline(tmp_path, limit):
    done = _planned(tmp_path, limit)
    assert done.returncode == 2, done.stdout + done.stderr
    assert "TIME=%s asks Slurm for no time limit" % limit in done.stderr
    assert not done.stdout and not (tmp_path / "store_backfill").exists()


def _submitted(tmp_path, env: dict):
    """submit.sh 2026-07 run for real, with env, which _submitting gives its fake sbatch."""
    return subprocess.run(["bash", str(BIN / "submit.sh"), "2026-07"], capture_output=True,
                          text=True, env=env, cwd=str(tmp_path))


@pytest.mark.parametrize("passes", ["0", "-1", "1.5", "abc", " 2", "101"])
def test_a_pass_count_that_is_not_1_to_100_is_refused_before_anything_is_made(tmp_path,
                                                                              passes):
    done = _submitted(tmp_path, {**_submitting(tmp_path), "PASSES": passes})
    assert done.returncode == 2, done.stdout + done.stderr
    assert ("PASSES=%s is not a number of passes; give a whole number from 1 to 100" % passes
            in done.stderr), done.stderr
    assert not done.stdout and not (tmp_path / "store_backfill").exists()
    assert not (tmp_path / "wraps").exists(), "it submitted a job"


@pytest.mark.parametrize("passes, submitted", [("", 1), ("1", 1), ("3", 3), ("100", 100)])
def test_every_pass_asked_for_is_submitted(tmp_path, passes, submitted):
    done = _submitted(tmp_path, {**_submitting(tmp_path), "PASSES": passes})
    assert done.returncode == 0, done.stdout + done.stderr
    assert len((tmp_path / "wraps").read_text().split("\0")[:-1]) == submitted
    assert "pass %d/%d" % (submitted, submitted) in done.stdout, done.stdout


def test_an_sbatch_that_answers_no_job_id_fails_the_submission(tmp_path):
    env = _submitting(tmp_path)
    (tmp_path / "tools" / "sbatch").write_text("#!/bin/sh\nexit 0\n")
    done = _submitted(tmp_path, env)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "sbatch gave no job id for pass 1/1" in done.stderr, done.stderr
    assert "submitted array" not in done.stdout and "watch" not in done.stdout, done.stdout


def _sbatch_answering(tmp_path, *replies: str) -> pathlib.Path:
    """Make the sbatch first on PATH save the arguments of its call n in calls/n and answer
    replies[n - 1]; returns the calls directory."""
    calls = tmp_path / "calls"
    calls.mkdir()
    cases = "".join("    %d) printf '%%s\\n' %s ;;\n" % (n, shlex.quote(reply))
                    for n, reply in enumerate(replies, 1))
    (tmp_path / "tools" / "sbatch").write_text(
        '#!/bin/bash\nn=$(( $(ls "%s" | wc -l) + 1 ))\nprintf "%%s\\0" "$@" > "%s/$n"\n'
        'case $n in\n%sesac\n' % (calls, calls, cases))
    return calls


def _calls(calls: pathlib.Path) -> list:
    return [(calls / str(n)).read_text().split("\0")[:-1]
            for n in range(1, len(list(calls.iterdir())) + 1)]


@pytest.mark.parametrize("cluster", ["", "clusterA"])
def test_each_pass_waits_on_the_job_id_sbatch_answered_with_or_without_a_cluster(tmp_path,
                                                                                 cluster):
    env = _submitting(tmp_path)
    suffix = ";" + cluster if cluster else ""
    calls = _sbatch_answering(tmp_path, "12345" + suffix, "12346" + suffix)
    done = _submitted(tmp_path, {**env, "PASSES": "2"})
    assert done.returncode == 0, done.stdout + done.stderr
    first, second = _calls(calls)
    assert not [arg for arg in first if arg.startswith(("--clusters", "--dependency"))], first
    assert "--dependency=aftercorr:12345" in second, second
    assert [arg for arg in second if arg.startswith("--clusters")] == (
        ["--clusters=" + cluster] if cluster else []), second
    assert "12345;" not in done.stdout, done.stdout
    on = " -M " + cluster if cluster else ""
    for line in ("submitted array 12346%s  pass 2/2  aftercorr:12345"
                 % (" on cluster " + cluster if cluster else ""),
                 "watch  : squeue%s -j 12345,12346 " % on,
                 "/sgpu-store-backfill-12345_*.out",
                 "cancel : scancel%s 12345 12346 " % on,
                 "scancel%s 12345_1 12346_1 " % on):
        assert line in done.stdout, done.stdout


def _cancels(stdout: str) -> list:
    """The arguments of each scancel command a submission printed, its note left out."""
    return [shlex.split(line.split("scancel", 1)[1].split("  (", 1)[0])
            for line in stdout.splitlines() if "scancel" in line]


def test_each_submission_prints_cancel_commands_for_its_own_arrays_only(tmp_path):
    """Every backfill has the same job name, so a cancel by job name and user would also stop
    the arrays of another submission."""
    printed = []
    for run, (cluster, ids) in enumerate((("", ["12345", "12346"]),
                                          ("clusterA", ["22345", "22346"]))):
        where = tmp_path / str(run)
        where.mkdir()
        env = _submitting(where)
        _sbatch_answering(where, *("%s;%s" % (jobid, cluster) if cluster else jobid
                                   for jobid in ids))
        done = _submitted(where, {**env, "PASSES": "2"})
        assert done.returncode == 0, done.stdout + done.stderr
        printed.append((cluster, ids, done.stdout))
    for (cluster, ids, stdout), (_, others, _) in zip(printed, reversed(printed)):
        cancels = _cancels(stdout)
        assert len(cancels) == 2, stdout
        for words in cancels:
            if cluster:
                assert words[:2] == ["-M", cluster], words
                words = words[2:]
            assert words and all(re.fullmatch(r"[0-9]+(_[0-9]+)?", word) for word in words), (
                "a cancel names more than this submission's arrays: %s" % words)
            assert sorted({word.partition("_")[0] for word in words}) == ids, words
        assert cancels[0][-2:] == ids, cancels
        assert not [jobid for jobid in others if re.search(r"\b%s\b" % jobid, stdout)], stdout


@pytest.mark.parametrize("tasks, first", [("", "1"), ("6-34", "6"), ("3,5", "3"), ("09-12", "9"),
                                          ("31", "31"), ("x", None)])
def test_the_slice_cancel_example_names_the_first_task_submitted(tmp_path, tasks, first):
    env = _submitting(tmp_path)
    _sbatch_answering(tmp_path, "12345", "12346")
    done = _submitted(tmp_path, {**env, "PASSES": "2", "TASKS": tasks})
    assert done.returncode == 0, done.stdout + done.stderr
    slices = [words for words in _cancels(done.stdout) if any("_" in word for word in words)]
    assert slices == ([["12345_" + first, "12346_" + first]] if first else []), done.stdout
    assert first is None or "(slice %s in every pass)" % first in done.stdout, done.stdout


@pytest.mark.parametrize("reply", ["12345;", "0", "012", "abc", "-1", "12345;clusterA;x",
                                   "12345 clusterA", "12345;-M", "12345\n12346"])
def test_a_reply_that_is_not_a_job_id_and_a_cluster_stops_before_the_next_pass(tmp_path,
                                                                               reply):
    env = _submitting(tmp_path)
    calls = _sbatch_answering(tmp_path, reply, "12346")
    done = _submitted(tmp_path, {**env, "PASSES": "2"})
    assert done.returncode == 1, done.stdout + done.stderr
    assert "sbatch answered '%s' for pass 1/2" % reply in done.stderr, done.stderr
    assert len(_calls(calls)) == 1, "it submitted a pass after an answer it could not read"
    assert "submitted array" not in done.stdout and "watch" not in done.stdout, done.stdout


@pytest.mark.parametrize("cluster", ["", "clusterA"])
def test_the_first_pass_waits_on_the_job_id_after_names_on_its_cluster(tmp_path, cluster):
    env = _submitting(tmp_path)
    suffix = ";" + cluster if cluster else ""
    calls = _sbatch_answering(tmp_path, "12345" + suffix, "12346" + suffix)
    done = _submitted(tmp_path, {**env, "PASSES": "2", "AFTER": "777" + suffix})
    assert done.returncode == 0, done.stdout + done.stderr
    clusters = ["--clusters=" + cluster] if cluster else []
    for call, waits_on in zip(_calls(calls), ("777", "12345")):
        assert [arg for arg in call if arg.startswith("--dependency")] == [
            "--dependency=aftercorr:" + waits_on], call
        assert [arg for arg in call if arg.startswith("--clusters")] == clusters, call
    assert "chained onto: 777%s  (first pass" % (" on cluster " + cluster if cluster else "") in (
        done.stdout), done.stdout
    assert "777;" not in done.stdout, done.stdout


@pytest.mark.parametrize("after", ["777;", "0", "012", "abc", "-1", "777;clusterA;x", "777 888",
                                   "777;-M", "777_3", "777:888"])
def test_an_after_that_is_not_a_job_id_and_a_cluster_is_refused_before_anything_is_made(
        tmp_path, after):
    env = _submitting(tmp_path)
    calls = _sbatch_answering(tmp_path, "12345")
    done = _submitted(tmp_path, {**env, "AFTER": after})
    assert done.returncode == 2, done.stdout + done.stderr
    assert "AFTER=%s is not a job id with an optional ;cluster" % after in done.stderr, done.stderr
    assert not done.stdout and not (tmp_path / "store_backfill").exists()
    assert _calls(calls) == [], "it submitted a job"


@pytest.mark.parametrize("after, replies", [
    ("777;clusterA", ["12345;clusterB"]),
    ("777;clusterA", ["12345"]),
    ("", ["12345;clusterA", "12346;clusterB"]),
], ids=["after on another cluster", "after on an unnamed cluster", "previous pass elsewhere"])
def test_a_pass_put_on_another_cluster_than_the_job_it_waits_for_stops_the_chain(tmp_path,
                                                                                  after, replies):
    env = _submitting(tmp_path)
    calls = _sbatch_answering(tmp_path, *replies, "99999")
    done = _submitted(tmp_path, {**env, "PASSES": "3", "AFTER": after})
    assert done.returncode == 1, done.stdout + done.stderr
    jobid, _, landed = replies[-1].partition(";")
    assert ("sbatch put pass %d/3, array %s, on %s, not on clusterA, where the job it waits for"
            % (len(replies), jobid, landed or "a cluster it did not name")) in done.stderr, (
        done.stderr)
    assert "check squeue%s -j %s before" % (" -M " + landed if landed else "", jobid) in (
        done.stderr), done.stderr
    assert len(_calls(calls)) == len(replies), "it submitted a pass after one went astray"
    assert "watch" not in done.stdout, done.stdout


def test_passes_chain_each_slice_to_itself_and_not_to_the_others():
    code = _code(BIN / "submit.sh")
    assert "aftercorr" in code, "passes are not chained per slice"
    assert re.search(r'PASSES="\$\{PASSES:-', code), "the pass count is not a knob"


def test_the_account_is_a_knob_and_omitted_when_unset():
    code = _code(BIN / "submit.sh")
    assert re.search(r'ACCOUNT="\$\{ACCOUNT:-\$\{SGPU_SLURM_ACCOUNT:-\}\}"', code), (
        "the account is not a knob")
    assert re.search(r'\$\{ACCOUNT:\+--account="\$ACCOUNT"\}', code), (
        "an unset account would be passed as an empty --account")


def test_the_refresher_never_touches_the_metrics_backend():
    code = _code(BIN / "refresh.sh")
    assert "refresh-identity" in code
    for forbidden in ("collect", "--out", "prometheus"):
        assert forbidden not in code, "refresh.sh reaches for %r" % forbidden


def test_the_refresher_asks_for_no_gpu_and_little_else(tmp_path):
    """Its sbatch example moved from a comment header into --help, and names no site's partition."""
    done = subprocess.run([str(BIN / "refresh.sh"), "--help"], capture_output=True, text=True,
                          env=_env(tmp_path))
    assert done.returncode == 0, done.stderr
    example = done.stdout.split("sbatch", 1)[1][:400]
    assert "--cpus-per-task=1" in example
    assert not re.search(r"--(gres|gpus)", example), example
    assert not re.search(r"--partition=\w", example), example


def test_the_refresher_validates_its_months_before_doing_anything():
    code = _code(BIN / "refresh.sh")
    assert "is not a month" in code
    assert re.search(r'\[0-9\]\[0-9\]\[0-9\]\[0-9\]-\[01\]\[0-9\]', code)


def test_one_months_failure_does_not_stop_the_others():
    code = _code(BIN / "refresh.sh")
    assert "status=1" in code and "exit \"$status\"" in code


def test_extra_flags_expand_to_nothing_when_unset():
    code = _code(BIN / "refresh.sh")
    assert 'EXTRA_ARGS[@]' in code
    assert '"${EXTRA:-}" 2' not in code


def test_the_collected_partitions_can_be_narrowed_without_editing_the_config():
    submit = _code(BIN / "submit.sh")
    assert re.search(r'ONLY_PARTITION="\$\{ONLY_PARTITION:-', submit), (
        "submit.sh has no ONLY_PARTITION override")
    assert "--only-partition" in _code(BIN / "backfill.sh"), (
        "backfill.sh does not accept the flag submit.sh forwards")


def test_the_slice_forwards_the_narrowing_to_the_collector_it_runs(tmp_path):
    argv = tmp_path / "argv"
    shim = tmp_path / "sgpu"
    shim.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$ARGV_OUT"\n')
    shim.chmod(0o755)

    out = tmp_path / "slice.sqlite3"
    manifest = tmp_path / "parts.tsv"
    manifest.write_text("1\t2026-07\t1\t%s\n" % out)

    done = subprocess.run(
        [str(BIN / "backfill.sh"), str(manifest), "1", "--only-partition", "kempner"],
        capture_output=True, text=True,
        env={**_env(tmp_path), "SGPU_CMD": str(shim), "ARGV_OUT": str(argv)})
    assert done.returncode == 0, done.stderr or done.stdout
    got = argv.read_text().splitlines()
    assert got[:2] == ["store", "collect"], got
    assert "--partition" in got, "the narrowing never reached the collector: %s" % got
    assert got[got.index("--partition") + 1] == "kempner", got


def test_the_narrowing_reaches_the_collector_as_its_own_partition_flag(tmp_path):
    done = subprocess.run(
        ["bash", "-c", 'DRY=1 ONLY_PARTITION="kempner" "%s/submit.sh" 2026-07 2>&1' % BIN],
        capture_output=True, text=True, env=_env(tmp_path))
    assert "--only-partition 'kempner'" in done.stdout, done.stdout[-800:]
    assert "collects    : kempner" in done.stdout, (
        "the plan does not say which partitions it would collect:\n%s" % done.stdout[-800:])


def test_collecting_every_partition_stays_the_default(tmp_path):
    done = subprocess.run(
        ["bash", "-c", 'DRY=1 "%s/submit.sh" 2026-07 2>&1' % BIN],
        capture_output=True, text=True, env=_env(tmp_path))
    assert "--only-partition" not in done.stdout, done.stdout[-800:]
    assert "collects    : every partition in store.toml" in done.stdout, done.stdout[-800:]


def test_a_partition_glob_is_not_offered_to_the_shell(tmp_path):
    (tmp_path / "kempner_h100").write_text("")
    (tmp_path / "kempner_dev").write_text("")
    done = subprocess.run(
        ["bash", "-c", 'DRY=1 ONLY_PARTITION="kempner*" "%s/submit.sh" 2026-07 2>&1' % BIN],
        capture_output=True, text=True, env=_env(tmp_path), cwd=str(tmp_path))
    assert "--only-partition 'kempner*'" in done.stdout, done.stdout[-800:]
    assert "kempner_h100" not in done.stdout, (
        "a filename from the working directory reached the collector:\n%s" % done.stdout[-800:])


def _stub_stat(tmp_path, fstype):
    bin_dir = tmp_path / "stub-bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "stat"
    stub.write_text(
        '#!/bin/bash\n'
        'if [ "$1" = "-f" ] && [ "$2" = "-c" ] && [ "$3" = "%%T" ]; then echo %s; exit 0; fi\n'
        'exec /usr/bin/stat "$@"\n' % fstype)
    stub.chmod(0o755)
    return str(bin_dir)


def test_parts_on_nfs_are_submitted(tmp_path):
    env = _submitting(tmp_path)
    env["PATH"] = _stub_stat(tmp_path, "nfs") + os.pathsep + env["PATH"]
    done = _submitted(tmp_path, env)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "wraps").read_text(), "it did not submit the array"
    assert "submitted array" in done.stdout, done.stdout
    assert "stat -f" not in _code(BIN / "submit.sh")


def test_parts_on_a_filesystem_that_holds_a_database_are_accepted(tmp_path):
    env = _env(tmp_path)
    env["PATH"] = _stub_stat(tmp_path, "lustre") + os.pathsep + env["PATH"]
    done = subprocess.run(
        ["bash", "-c", 'DRY=1 "%s/submit.sh" 2026-07 2>&1' % BIN],
        capture_output=True, text=True, env=env)
    assert done.returncode == 0, done.stdout[-800:]
    assert "sbatch" in done.stdout, (
        "a usable parts directory produced no plan:\n%s" % done.stdout[-800:])


def test_each_tools_logs_land_beside_that_tools_own_output():
    """Each tool logs to its own directory. env.sh must not export a default for it."""
    for env in (BIN / "env.sh", BIN.parent / "sweep" / "env.sh"):
        code = _code(env)
        assert not re.search(r'export SGPU_SLURM_LOGS=', code), (
            "%s pins SGPU_SLURM_LOGS, which sends both tools' logs to one directory"
            % env.parent.name)

    store = re.search(r'LOGS="\$\{SGPU_SLURM_LOGS:-(.+)$', _code(BIN / "submit.sh"), re.M)
    sweep = re.search(r'LOGS="\$\{SGPU_SLURM_LOGS:-(.+)$',
                      _code(BIN.parent / "sweep" / "submit.sh"), re.M)
    assert store and sweep, "a submitter stopped deriving its own log directory"
    assert "BACKFILL_DIR" in store.group(1), store.group(1)
    assert "config path output" in sweep.group(1), sweep.group(1)
    assert store.group(1) != sweep.group(1), "both tools derive the same log directory"


def test_both_submitters_honour_the_shared_log_directory():
    for script in (BIN / "submit.sh", BIN.parent / "sweep" / "submit.sh"):
        code = _code(script)
        assert "SGPU_SLURM_LOGS" in code, "%s does not use it" % script.name
        assert re.search(r'LOGS="\$\{SGPU_SLURM_LOGS:-', code), (
            "%s no longer falls back when the variable is unset" % script.name)


def test_the_backfill_parts_do_not_follow_the_logs():
    """Parts use their configured directory independently of the Slurm logs."""
    code = _code(BIN / "submit.sh")
    parts = re.search(r'^PARTS="([^"]+)"', code, re.M).group(1)
    assert "SGPU_SLURM_LOGS" not in parts, "the parts directory follows the Slurm logs"
    assert "SGPU_STORE_PARTS" in parts


def test_every_documented_scron_line_names_its_own_tools_log_directory():
    """The guide's scrontab entries log under their own tool's logs/, which the submitters create.

    These entries were comments in the scripts; docs/deployment.md carries them now.
    """
    wanted = {"store": "<store-backfill>/logs/", "sweep": "<sweep-output>/logs/"}
    seen = 0
    for options, command in _scrontab_entries(GUIDE.read_text()):
        tool = re.search(r"bin/(sweep|store)/", command)
        if not tool:
            continue
        output = re.search(r"--output=(\S+)", options)
        assert output, "a documented entry names no --output: %s" % command
        assert output.group(1).startswith(wanted[tool.group(1)]), (
            "%s documents --output outside %s: %s" % (command, wanted[tool.group(1)], options))
        seen += 1
    assert seen >= 4, "found only %d documented scrontab entries; the check is not looking" % seen


def test_no_documented_scrontab_entry_arms_an_action():
    for _options, command in _scrontab_entries(GUIDE.read_text()):
        assert "execute" not in command, command


PROBE = BIN / "fs_probe.py"


def test_the_latency_sweep_abandons_a_wedged_probe_rather_than_waiting():
    """Background the probe: timeout waits on a child that cannot die (seen on holylfs06)."""
    code = _code(BIN / "fslatency.sh")
    assert re.search(r'"\$PROBE"[^\n]*&\s*$', code, re.M), (
        "the probe is no longer backgrounded, so the sweep waits on it")
    assert "kill -0" in code, "nothing polls for the child finishing"
    assert not re.search(r'^\s*wait\s+"?\$child', code, re.M), (
        "the sweep waits on the child, which a wedged probe never lets return")
    assert not re.search(r'timeout\s+(-s\s+\w+\s+)?"?\$PROBE_TIMEOUT', code), (
        "back to `timeout`, which waits for a child that cannot die")


def test_the_probe_output_never_lands_on_the_filesystem_under_test():
    """A probe's own output must not need the mount it is measuring."""
    code = _code(BIN / "fslatency.sh")
    assert "mktemp" in code and "TMPDIR" in code


def test_the_latency_sweep_fits_its_slot(tmp_path):
    """The documented slot must cover each path's whole bound, or the job dies mid-sweep.

    The bound is the one the script prints with its default PROBE_TIMEOUT, which the stall
    tests hold it to; the guide's entry and its promise of how many paths fit are what an
    operator copies, so they are what is checked.
    """
    probed = tmp_path / "probed"
    probed.mkdir()
    done = subprocess.run([str(BIN / "fslatency.sh"), "--dry-run"], capture_output=True,
                          text=True, timeout=60,
                          env={**_env(tmp_path), "FS_PROBE_PATHS": str(probed),
                               "FSLATENCY_CSV": str(tmp_path / "latency.csv")})
    assert done.returncode == 0, done.stderr
    per_path = int(re.search(r"(\d+)s per path", done.stdout).group(1))
    text = GUIDE.read_text()
    paths = int(re.search(r"fits up to (\d+) paths", text).group(1))
    slots = [options for options, command in _scrontab_entries(text) if "fslatency.sh" in command]
    assert slots, "the guide has no scrontab entry for fslatency.sh"
    for options in slots:
        slot = re.search(r'--time=(\d+):(\d+):(\d+)', options)
        seconds = int(slot.group(1)) * 3600 + int(slot.group(2)) * 60 + int(slot.group(3))
        assert paths * per_path <= seconds, (
            "%d paths x %ds = %ds, which does not fit a %ds slot"
            % (paths, per_path, paths * per_path, seconds))
        assert (paths + 1) * per_path > seconds, "the guide promises fewer paths than fit"


def test_the_probe_paths_have_no_built_in_list():
    """Which filesystems to probe is site knowledge, so env.sh names none."""
    env = _code(BIN / "env.sh")
    assert re.search(r'^export FS_PROBE_PATHS="\$\{FS_PROBE_PATHS:-\}"$', env, re.M), env
    assert "/n/" not in env


def test_the_guide_says_to_name_the_archive_by_its_parent():
    """The probe writes into every path given, so the archive directory itself stays off the list."""
    assert "rather than the archive directory itself" in GUIDE.read_text()


def test_the_latency_sweep_refuses_to_run_without_paths(tmp_path):
    csv = tmp_path / "latency.csv"
    done = subprocess.run([str(BIN / "fslatency.sh")], capture_output=True, text=True,
                          env={**_env(tmp_path), "FSLATENCY_CSV": str(csv)})
    assert done.returncode == 2, done.stdout
    assert "FS_PROBE_PATHS" in done.stderr
    assert not csv.exists(), "it wrote a CSV with nothing to measure"


def test_the_latency_help_names_what_it_reads(tmp_path):
    done = subprocess.run([str(BIN / "fslatency.sh"), "--help"], capture_output=True, text=True,
                          env=_env(tmp_path))
    assert done.returncode == 0, done.stderr
    for word in ("FS_PROBE_PATHS", "PROBE_TIMEOUT", "FSLATENCY_CSV", "--summary", "--dry-run"):
        assert word in done.stdout, word


def _tree(root: pathlib.Path) -> list:
    """Every path under root and root itself, with its size and modification time."""
    return sorted((str(path), path.stat().st_size, path.stat().st_mtime_ns)
                  for path in [root, *root.rglob("*")])


def test_a_dry_run_lists_the_plan_and_creates_removes_probes_and_writes_nothing(tmp_path):
    host = subprocess.run(["hostname", "-s"], capture_output=True, text=True).stdout.strip()
    probed = tmp_path / "probed"
    stale = probed / (".fsprobe-%s-99999999" % host)
    stale.mkdir(parents=True)
    (stale / "bulk.bin").write_bytes(b"\0" * 64)
    before = _tree(probed)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    ran = tmp_path / "python-ran"
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\necho "$@" >> %s\n' % ran)
    python.chmod(0o755)
    csv = tmp_path / "out" / "fslatency" / "latency.csv"
    done = subprocess.run([str(BIN / "fslatency.sh"), "--dry-run"], capture_output=True,
                          text=True, timeout=120,
                          env={**_env(tmp_path), "FSLATENCY_CSV": str(csv),
                               "FS_PROBE_PATHS": str(probed), "TMPDIR": str(scratch),
                               "SGPU_PYTHON": str(python)})
    assert done.returncode == 0, done.stderr
    assert "would remove %s" % stale in done.stdout, done.stdout
    assert ("would run stat flock posix sqlite bulk in %s/.fsprobe-%s-<pid>" % (probed, host)
            in done.stdout), done.stdout
    assert _tree(probed) == before, "a dry run changed the probed directory"
    assert not ran.exists(), "a dry run started a probe: %s" % ran.read_text()
    assert not (tmp_path / "out").exists(), "a dry run created the CSV directory"
    assert list(scratch.iterdir()) == [], "a dry run wrote to TMPDIR"


def test_a_sweep_probes_each_path_and_appends_one_row_per_probe(tmp_path):
    probed = tmp_path / "probed"
    probed.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    csv = tmp_path / "out" / "latency.csv"
    done = subprocess.run([str(BIN / "fslatency.sh")], capture_output=True, text=True,
                          timeout=300,
                          env={**_env(tmp_path), "FSLATENCY_CSV": str(csv),
                               "FS_PROBE_PATHS": str(probed), "TMPDIR": str(scratch),
                               "SGPU_PYTHON": sys.executable})
    assert done.returncode == 0, done.stderr
    header, *rows = [line.split(",") for line in csv.read_text().splitlines()]
    assert header[5] == "probe" and len(header) == 8, header
    assert [row[5] for row in rows] == ["stat", "flock", "posix", "sqlite", "bulk"], rows
    assert all(row[3] == str(probed) and row[7] == "ok" for row in rows), rows
    assert list(probed.iterdir()) == [], "a probe left its directory behind"
    assert list(scratch.iterdir()) == [], "a probe left its output file behind"


STALL = 90

SWEEP_DEADLINE = 60

SWEEP_PROBES = ("stat", "flock", "posix", "sqlite", "bulk")


def _stalling(tools: pathlib.Path, name: str, real: str, when: str) -> None:
    """``name`` first on PATH: given arguments matching ``when``, it ignores SIGTERM and sleeps.

    That is how a task stuck on a stalled mount looks to ``timeout``, which signals it and
    then waits for it to end.
    """
    fake = tools / name
    fake.write_text('#!/bin/bash\ncase "$*" in %s) trap "" TERM; sleep %d; exit 1 ;; esac\n'
                    'exec %s "$@"\n' % (when, STALL, real))
    fake.chmod(0o755)


@pytest.mark.parametrize("stall", ["cleanup", "fstype"])
def test_a_stalled_path_is_abandoned_within_the_bound_the_sweep_prints(tmp_path, stall):
    import shutil
    import time

    host = subprocess.run(["hostname", "-s"], capture_output=True, text=True).stdout.strip()
    stalled = tmp_path / "stalled"
    (stalled / (".fsprobe-%s-99999999" % host)).mkdir(parents=True)
    healthy = tmp_path / "healthy"
    healthy.mkdir()
    env = _env(tmp_path)
    tools = tmp_path / "tools"
    if stall == "cleanup":
        _stalling(tools, "rm", shutil.which("rm"), '*"%s/.fsprobe-"*' % stalled)
    else:
        _stalling(tools, "stat", shutil.which("stat"), '-f*"%s"*' % stalled)
    python = tools / "python"
    python.write_text(
        '#!/bin/bash\ncase "$*" in\n'
        '    *--header*) exec %s "$@" ;;\n'
        '    *"%s"*) exec sleep %d ;;\n'
        'esac\n'
        'while [ $# -gt 0 ]; do\n'
        '    case "$1" in --path) path=$2 ;; --probe) probe=$2 ;; esac\n'
        '    shift\n'
        'done\n'
        'echo "2026-01-01T00:00:00+00:00,host,,$path,fake,$probe,0.001,ok"\n'
        % (sys.executable, stalled, STALL))
    python.chmod(0o755)
    csv = tmp_path / "out" / "latency.csv"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    log, errors = tmp_path / "sweep.out", tmp_path / "sweep.err"
    began = time.monotonic()
    with open(log, "w") as out, open(errors, "w") as err:
        try:
            done = subprocess.run(
                [str(BIN / "fslatency.sh")], stdout=out, stderr=err, timeout=SWEEP_DEADLINE,
                env={**env, "FSLATENCY_CSV": str(csv), "PROBE_TIMEOUT": "2",
                     "FS_PROBE_PATHS": "%s %s" % (stalled, healthy), "TMPDIR": str(scratch),
                     "SGPU_PYTHON": str(python)})
        except subprocess.TimeoutExpired:
            pytest.fail("the sweep still ran after %ds; it printed:\n%s"
                        % (SWEEP_DEADLINE, log.read_text()))
    took = time.monotonic() - began
    assert done.returncode == 0, errors.read_text()
    claimed = int(re.search(r"at most (\d+)s for 2 path", log.read_text()).group(1))
    assert took <= claimed + 10, "took %.0fs against a printed bound of %ds" % (took, claimed)
    header, *rows = [line.split(",") for line in csv.read_text().splitlines()]
    assert [(row[3], row[5], row[7]) for row in rows] == (
        [(str(stalled), probe, "timeout") for probe in SWEEP_PROBES]
        + [(str(healthy), probe, "ok") for probe in SWEEP_PROBES]), rows
    assert "%s did not finish" % stalled in errors.read_text()


PROBE_SLEEP = 91


def _probe_pids(log: pathlib.Path) -> list[int]:
    return [int(pid) for pid in log.read_text().split()] if log.exists() else []


def _still_probing(pid: int, seconds: int = PROBE_SLEEP) -> bool:
    """Whether pid is still a process the test started: a live sleep of that many seconds."""
    try:
        program, *args = pathlib.Path("/proc/%d/cmdline" % pid).read_bytes().split(b"\0")[:-1]
        state = pathlib.Path("/proc/%d/stat" % pid).read_text().rpartition(")")[2].split()[0]
    except (OSError, IndexError, ValueError):
        return False
    return os.path.basename(program) == b"sleep" and args == [b"%d" % seconds] and state != "Z"


def _sleeping(log: pathlib.Path, seconds: int = PROBE_SLEEP) -> list[int]:
    """The pids in log that are still sleeps of that many seconds, given 3 seconds to end."""
    settled = time.monotonic() + 3
    while any(_still_probing(pid, seconds) for pid in _probe_pids(log)) and (
            time.monotonic() < settled):
        time.sleep(0.1)
    return [pid for pid in _probe_pids(log) if _still_probing(pid, seconds)]


def _stop_sleeping(log: pathlib.Path, seconds: int = PROBE_SLEEP) -> None:
    import signal

    for pid in _probe_pids(log):
        if _still_probing(pid, seconds):
            os.kill(pid, signal.SIGKILL)


HELD_TICK = 93


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_an_abandoned_path_leaves_no_probe_running_and_no_probe_output(tmp_path):
    """The path's deadline falls while its probe runs, whatever the load on the node: each
    one-second tick of the worker's watchdog is held by a sleep that does not return, so the
    probe never reaches its own timeout and only the path's deadline, which the sweep counts in
    ticks of its own, can end it."""
    stalled = tmp_path / "stalled"
    stalled.mkdir()
    env = _env(tmp_path)
    sweep_pid, held, probes = tmp_path / "sweep-pid", tmp_path / "held", tmp_path / "probe-pids"
    real_sleep = shutil.which("sleep")
    holding = tmp_path / "tools" / "sleep"
    holding.write_text('#!/bin/bash\nif [ "$*" = 1 ] && [ "$PPID" != "$(cat %s)" ]; then\n'
                       '    echo $$ >> %s\n    exec %s %d\nfi\nexec %s "$@"\n'
                       % (sweep_pid, held, real_sleep, HELD_TICK, real_sleep))
    holding.chmod(0o755)
    python = _instant_python(tmp_path, "echo $$ >> %s; exec sleep %d" % (probes, PROBE_SLEEP))
    csv = tmp_path / "latency.csv"
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    errors = tmp_path / "sweep.err"
    try:
        with open(tmp_path / "sweep.out", "w") as out, open(errors, "w") as err:
            done = subprocess.run(
                ["bash", "-c", 'echo $$ > "$1" && exec "$2"', "sweep", str(sweep_pid),
                 str(BIN / "fslatency.sh")], stdout=out, stderr=err, timeout=SWEEP_DEADLINE,
                env={**env, "FSLATENCY_CSV": str(csv), "PROBE_TIMEOUT": "2",
                     "FS_PROBE_PATHS": str(stalled), "TMPDIR": str(scratch),
                     "SGPU_PYTHON": str(python)})
        left = _sleeping(probes) + _sleeping(held, HELD_TICK)
    finally:
        _stop_sleeping(probes)
        _stop_sleeping(held, HELD_TICK)
    assert done.returncode == 0, errors.read_text()
    assert "%s did not finish" % stalled in errors.read_text(), errors.read_text()
    assert len(_probe_pids(probes)) == 1 and _probe_pids(held), "the probe was not held"
    assert not left, "processes %s outlived the sweep that abandoned them" % left
    assert list(scratch.iterdir()) == [], "the abandoned probe's output was left in TMPDIR"
    rows = [line.split(",") for line in csv.read_text().splitlines()[1:]]
    assert [(row[5], row[7]) for row in rows] == [(probe, "timeout") for probe in SWEEP_PROBES]


STARTED_BY_PROBE = 94


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_a_probe_past_its_time_is_stopped_with_every_process_it_started(tmp_path):
    """Like the stat -f that fs_probe.py runs; the path here ends long before its own deadline,
    so only the probe's timeout can stop them."""
    probed = tmp_path / "probed"
    probed.mkdir()
    probes, started = tmp_path / "probe-pids", tmp_path / "started-by-probe"
    python = _instant_python(tmp_path, "sleep %d & echo $! >> %s; echo $$ >> %s; exec sleep %d"
                             % (STARTED_BY_PROBE, started, probes, PROBE_SLEEP))
    csv, scratch = tmp_path / "latency.csv", tmp_path / "scratch"
    scratch.mkdir()
    try:
        done = subprocess.run(
            [str(BIN / "fslatency.sh")], capture_output=True, text=True, timeout=SWEEP_DEADLINE,
            env={**_env(tmp_path), "FSLATENCY_CSV": str(csv), "PROBE_TIMEOUT": "2",
                 "FS_PROBE_PATHS": str(probed), "TMPDIR": str(scratch),
                 "SGPU_PYTHON": str(python)})
        left = _sleeping(probes) + _sleeping(started, STARTED_BY_PROBE)
    finally:
        _stop_sleeping(probes)
        _stop_sleeping(started, STARTED_BY_PROBE)
    assert done.returncode == 0, done.stderr
    assert "did not finish" not in done.stderr, done.stderr
    assert _probe_pids(probes) and _probe_pids(started), "the stat probe did not start"
    assert not left, "processes %s outlived the probe that started them" % left
    rows = [line.split(",") for line in csv.read_text().splitlines()[1:]]
    assert [(row[5], row[7]) for row in rows] == [("stat", "timeout")] + [
        (probe, "ok") for probe in SWEEP_PROBES[1:]], rows


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
@pytest.mark.parametrize("name", ["TERM", "INT", "HUP"])
def test_a_sweep_that_is_signaled_stops_its_probes_and_exits(tmp_path, name):
    import signal

    probed = tmp_path / "probed"
    probed.mkdir()
    probes = tmp_path / "probe-pids"
    python = _instant_python(tmp_path, "echo $$ >> %s; exec sleep %d" % (probes, PROBE_SLEEP))
    csv, scratch = tmp_path / "latency.csv", tmp_path / "scratch"
    scratch.mkdir()
    with open(tmp_path / "sweep.out", "w") as out, open(tmp_path / "sweep.err", "w") as err:
        sweep = subprocess.Popen(
            [str(BIN / "fslatency.sh")], stdout=out, stderr=err,
            env={**_env(tmp_path), "FSLATENCY_CSV": str(csv), "PROBE_TIMEOUT": "40",
                 "FS_PROBE_PATHS": str(probed), "TMPDIR": str(scratch),
                 "SGPU_PYTHON": str(python)})
        try:
            started = time.monotonic() + 30
            while not _probe_pids(probes) and time.monotonic() < started:
                time.sleep(0.1)
            assert _probe_pids(probes), "the stat probe did not start"
            sweep.send_signal(getattr(signal, "SIG" + name))
            status = sweep.wait(timeout=20)
            left = _sleeping(probes)
        finally:
            if sweep.poll() is None:
                sweep.kill()
                sweep.wait()
            _stop_sleeping(probes)
    assert status == 128 + getattr(signal, "SIG" + name), (tmp_path / "sweep.err").read_text()
    assert not left, "probes %s outlived the sweep" % left
    assert list(scratch.iterdir()) == [], "the sweep left its temporary files in TMPDIR"
    assert csv.read_text() == HEADER, "the rows of the path under way were appended"


HEADER = "stamp,host,slurm_job,path,fstype,probe,seconds,outcome\n"

UNWRITABLE = pytest.mark.skipif(os.geteuid() == 0, reason="root writes through a read-only mode")


def _instant_python(directory: pathlib.Path, first: str) -> pathlib.Path:
    """A python for fslatency.sh: the real header, and a made-up row for each probe at once.

    ``first`` is shell code it runs before the row of the first probe.
    """
    python = directory / "python"
    python.write_text(
        '#!/bin/bash\ncase "$*" in *--header*) exec %s "$@" ;; esac\n'
        'while [ $# -gt 0 ]; do\n'
        '    case "$1" in --path) path=$2 ;; --probe) probe=$2 ;; esac\n'
        '    shift\n'
        'done\n'
        '[ "$probe" = stat ] && { %s; }\n'
        'echo "2026-01-01T00:00:00+00:00,host,,$path,fake,$probe,0.001,ok"\n'
        % (sys.executable, first))
    python.chmod(0o755)
    return python


def _sweep(tmp_path, csv, scratch, first=":"):
    """One sweep of tmp_path/probed into csv, with TMPDIR at scratch and instant probes."""
    probed = tmp_path / "probed"
    probed.mkdir(exist_ok=True)
    return subprocess.run(
        [str(BIN / "fslatency.sh")], capture_output=True, text=True, timeout=120,
        env={**_env(tmp_path), "FSLATENCY_CSV": str(csv), "FS_PROBE_PATHS": str(probed),
             "TMPDIR": str(scratch), "SGPU_PYTHON": str(_instant_python(tmp_path, first))})


def _failed(done) -> None:
    assert done.returncode == 1, done.stdout + done.stderr
    assert "wrote" not in done.stdout, done.stdout


@pytest.mark.parametrize("where", ["full-device", pytest.param("read-only-directory",
                                                               marks=UNWRITABLE)])
def test_a_csv_that_cannot_take_its_header_stops_the_sweep_before_any_probe(tmp_path, where):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    if where == "full-device":
        csv = pathlib.Path("/dev/full")
        if not csv.exists():
            pytest.skip("no /dev/full here")
    else:
        (tmp_path / "locked").mkdir(mode=0o500)
        csv = tmp_path / "locked" / "latency.csv"
    done = _sweep(tmp_path, csv, scratch)
    _failed(done)
    assert "could not write the header of %s, so nothing was measured" % csv in done.stderr, (
        done.stderr)
    assert ",fake," not in done.stdout, "it probed with nowhere to write the rows"


@UNWRITABLE
def test_rows_that_cannot_be_appended_stay_in_tmpdir_and_fail_the_sweep(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    csv = tmp_path / "latency.csv"
    csv.write_text(HEADER)
    csv.chmod(0o444)
    done = _sweep(tmp_path, csv, scratch)
    _failed(done)
    [kept] = scratch.iterdir()
    assert "they are kept in %s" % kept in done.stderr, done.stderr
    assert [row.split(",")[5] for row in kept.read_text().splitlines()] == list(SWEEP_PROBES)
    assert csv.read_text() == HEADER


@UNWRITABLE
def test_a_staging_file_that_cannot_be_made_fails_the_sweep(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir(mode=0o500)
    csv = tmp_path / "latency.csv"
    done = _sweep(tmp_path, csv, scratch)
    _failed(done)
    assert ("could not create a staging file in %s, so %s was not measured"
            % (scratch, tmp_path / "probed") in done.stderr), done.stderr
    assert csv.read_text() == HEADER


@UNWRITABLE
def test_a_probe_with_no_temporary_file_fails_the_sweep_rather_than_recording_a_timeout(
        tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    csv = tmp_path / "latency.csv"
    try:
        done = _sweep(tmp_path, csv, scratch, first="chmod 500 %s" % shlex.quote(str(scratch)))
    finally:
        scratch.chmod(0o700)
    _failed(done)
    assert ("so the flock probe of %s and those after it did not run" % (tmp_path / "probed")
            in done.stderr), done.stderr
    rows = [line.split(",") for line in csv.read_text().splitlines()[1:]]
    assert [(row[5], row[7]) for row in rows] == [("stat", "ok")], rows


QUOTED = "lab,\"shared\",x'y"


def _latency_rows(path: pathlib.Path) -> list:
    """The rows of a latency CSV as the summary reads them, with any field past the eighth
    under None."""
    import csv

    with open(str(path), newline="") as handle:
        return list(csv.DictReader(handle))


def _quoted_sweep(tmp_path, probed, python, limit) -> subprocess.CompletedProcess:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    return subprocess.run(
        [str(BIN / "fslatency.sh")], capture_output=True, text=True, timeout=SWEEP_DEADLINE,
        env={**_env(tmp_path), "FSLATENCY_CSV": str(tmp_path / "latency.csv"),
             "PROBE_TIMEOUT": limit, "FS_PROBE_PATHS": str(probed), "TMPDIR": str(scratch),
             "SGPU_PYTHON": str(python)})


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="needs /proc")
def test_a_probe_timeout_keeps_a_path_with_commas_and_quotes_in_one_field(tmp_path):
    probed = tmp_path / QUOTED
    probed.mkdir()
    probes = tmp_path / "probe-pids"
    python = tmp_path / "python"
    python.write_text('#!/bin/bash\ncase "$*" in *"--probe stat"*) echo $$ >> %s; exec sleep %d ;; '
                      'esac\nexec %s "$@"\n'
                      % (shlex.quote(str(probes)), PROBE_SLEEP, shlex.quote(sys.executable)))
    python.chmod(0o755)
    try:
        done = _quoted_sweep(tmp_path, probed, python, "2")
    finally:
        _stop_sleeping(probes)
    assert done.returncode == 0, done.stderr
    assert _probe_pids(probes), "the stat probe did not start"
    rows = _latency_rows(tmp_path / "latency.csv")
    assert [(row["path"], row["probe"], row["outcome"], None in row) for row in rows] == (
        [(str(probed), "stat", "timeout", False)]
        + [(str(probed), probe, "ok", False) for probe in SWEEP_PROBES[1:]]), rows


def test_an_abandoned_path_with_commas_and_quotes_keeps_its_timeouts_in_one_field(tmp_path):
    host = subprocess.run(["hostname", "-s"], capture_output=True, text=True).stdout.strip()
    stalled = tmp_path / QUOTED
    (stalled / (".fsprobe-%s-99999999" % host)).mkdir(parents=True)
    _env(tmp_path)
    rm, python = tmp_path / "tools" / "rm", tmp_path / "python"
    rm.write_text('#!/bin/bash\ncase "$*" in *%s*) trap "" TERM; sleep %d; exit 1 ;; esac\n'
                  'exec %s "$@"\n' % (shlex.quote("%s/.fsprobe-" % stalled), STALL,
                                      shlex.quote(shutil.which("rm"))))
    python.write_text('#!/bin/bash\ncase "$*" in *--header*) exec %s "$@" ;; esac\nexec sleep %d\n'
                      % (shlex.quote(sys.executable), STALL))
    for fake in (rm, python):
        fake.chmod(0o755)
    done = _quoted_sweep(tmp_path, stalled, python, "1")
    assert done.returncode == 0, done.stderr
    assert "did not finish" in done.stderr, done.stderr
    rows = _latency_rows(tmp_path / "latency.csv")
    assert [(row["path"], row["probe"], row["outcome"], None in row) for row in rows] == [
        (str(stalled), probe, "timeout", False) for probe in SWEEP_PROBES], rows
    assert rows[-1]["fstype"] == "?", "the last timeout was not written for the abandoned path"


def test_a_path_with_a_line_break_is_not_measured_and_fails_the_sweep(tmp_path):
    (tmp_path / "line\nbreak").mkdir()
    csv, scratch = tmp_path / "latency.csv", tmp_path / "scratch"
    scratch.mkdir()
    ran = tmp_path / "probed"
    done = subprocess.run(
        [str(BIN / "fslatency.sh")], capture_output=True, text=True, timeout=120,
        env={**_env(tmp_path), "FSLATENCY_CSV": str(csv),
             "FS_PROBE_PATHS": str(tmp_path / "line?break"), "TMPDIR": str(scratch),
             "SGPU_PYTHON": str(_instant_python(tmp_path, "touch %s" % shlex.quote(str(ran))))})
    _failed(done)
    assert "$'%s/line\\nbreak' holds a line break" % tmp_path in done.stderr, done.stderr
    assert csv.read_text() == HEADER and not ran.exists(), "a probe ran on the path"


def test_each_word_of_the_probe_paths_is_a_wildcard_pattern(tmp_path):
    for name in ("lab1", "lab2"):
        (tmp_path / name).mkdir()
    done = subprocess.run([str(BIN / "fslatency.sh"), "--dry-run"], capture_output=True,
                          text=True, timeout=60,
                          env={**_env(tmp_path), "FS_PROBE_PATHS": str(tmp_path / "lab*"),
                               "FSLATENCY_CSV": str(tmp_path / "latency.csv")})
    assert done.returncode == 0, done.stderr
    assert re.findall(r"^would run .* in (.*)/\.fsprobe-", done.stdout, re.M) == [
        str(tmp_path / "lab1"), str(tmp_path / "lab2")], done.stdout
    helped = subprocess.run([str(BIN / "fslatency.sh"), "--help"], capture_output=True,
                            text=True, env=_env(tmp_path))
    for text in (helped.stdout, GUIDE.read_text()):
        assert "word is expanded as a shell wildcard pattern" in " ".join(text.split())


def test_the_summary_reads_a_quoted_line_break_as_the_csv_module_does(tmp_path, capsys):
    """Opened with newline="", a quoted carriage return stays in the path it belongs to."""
    latency = tmp_path / "latency.csv"
    latency.write_bytes(HEADER.encode() + b"".join(
        b'2026-01-01T00:00:00+0000,host,,"/x/a%sb",fake,stat,%s,ok\n' % (line_break, seconds)
        for line_break, seconds in ((b"\r\n", b"0.5"), (b"\n", b"1.5"))))
    assert _probe_module().summarise(str(latency), None) == 0
    out = capsys.readouterr().out
    assert "/x/a\r\nb" in out and out.count(" stat ") == 2, repr(out)


def test_the_probe_separates_the_two_lock_apis():
    """A filesystem can serve flock(2) and not fcntl byte-range locks, or the reverse; time both."""
    source = PROBE.read_text()
    assert "fcntl.flock(" in source and "fcntl.lockf(" in source
    assert "posix" in re.search(r"^PROBES = \((.*?)\)", source, re.M).group(1)


def _probe_module():
    spec = importlib.util.spec_from_file_location("fs_probe", str(PROBE))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_sqlite_probe_waits_on_a_held_lock_rather_than_writing_through_it(tmp_path):
    """The probe must lock like the archive does: nolock=1, or any other way around locking,
    would answer a different question than the one being asked."""
    holder = sqlite3.connect(str(tmp_path / "probe.sqlite3"), isolation_level=None)
    try:
        holder.execute("CREATE TABLE t (k INTEGER PRIMARY KEY, v TEXT)")
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            _probe_module().probe_sqlite(str(tmp_path), str(tmp_path))
        holder.execute("ROLLBACK")
        assert holder.execute("SELECT COUNT(*) FROM t").fetchone() == (0,), (
            "the probe wrote through a lock another connection held")
    finally:
        holder.close()


@pytest.mark.parametrize("probe", ["stat", "flock", "posix", "sqlite", "bulk"])
def test_every_probe_writes_one_row_on_a_working_filesystem(tmp_path, probe):
    out = subprocess.run([sys.executable, str(PROBE), "--path", str(tmp_path),
                          "--probe", probe],
                         capture_output=True, text=True, timeout=60, env=child_env.environment())
    assert out.returncode == 0, out.stderr
    row = out.stdout.strip().split(",")
    assert len(row) == 8, out.stdout
    assert row[5] == probe
    assert row[7] == "ok", "tmp_path is local; a failure here is the probe's own bug"


@UNWRITABLE
def test_a_probe_on_an_unwritable_path_reports_rather_than_raising(tmp_path):
    """Every outcome is recorded; a crash with no row would look like an unmeasured filesystem."""
    blocked = tmp_path / "blocked"
    blocked.mkdir(mode=0o500)
    try:
        out = subprocess.run([sys.executable, str(PROBE), "--path", str(blocked),
                              "--probe", "bulk"],
                             capture_output=True, text=True, timeout=60,
                             env=child_env.environment())
        assert out.returncode == 0
        assert out.stdout.strip().split(",")[7].startswith("error:")
    finally:
        blocked.chmod(0o700)


def test_the_probe_leaves_nothing_behind(tmp_path):
    subprocess.run([sys.executable, str(PROBE), "--path", str(tmp_path), "--probe", "sqlite"],
                   capture_output=True, text=True, timeout=60, env=child_env.environment())
    assert list(tmp_path.iterdir()) == [], "a probe's temp directory outlived it"


def test_the_system_python3_can_still_run_the_probe(tmp_path):
    """fslatency.sh falls back to python3 on PATH, which can be as old as Python 3.6."""
    out = subprocess.run(["python3", str(PROBE), "--path", str(tmp_path), "--probe", "stat"],
                         capture_output=True, text=True, timeout=60, env=child_env.environment())
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().split(",")[7] == "ok"


def _probe(*args):
    return subprocess.run([sys.executable, str(PROBE), *args], capture_output=True, text=True,
                          timeout=60, env=child_env.environment())


def test_the_probe_prints_its_header_alone():
    out = _probe("--header")
    assert out.returncode == 0, out.stderr
    assert out.stdout == "stamp,host,slurm_job,path,fstype,probe,seconds,outcome\n"


def test_the_probe_wants_a_path_and_a_probe_unless_it_prints_or_reads_a_csv():
    out = _probe("--probe", "stat")
    assert out.returncode == 2
    assert "--path and --probe are required" in out.stderr


def _csv(tmp_path, rows):
    path = tmp_path / "latency.csv"
    lines = ["stamp,host,slurm_job,path,fstype,probe,seconds,outcome"]
    lines += [",".join(row) for row in rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_the_summary_counts_each_path_and_probe_with_its_failures(tmp_path):
    now = "2026-01-01T00:00:00+0000"
    csv = _csv(tmp_path, [
        [now, "h", "", "/lab", "lustre", "stat", "0.0100", "ok"],
        [now, "h", "", "/lab", "lustre", "stat", "0.0300", "ok"],
        [now, "h", "", "/lab", "lustre", "stat", "", "timeout"],
        [now, "h", "", "/scratch", "xfs", "bulk", "", "error:OSError"]])
    out = _probe("--summary", "--csv", str(csv))
    assert out.returncode == 0, out.stderr
    rows = {tuple(line.split()[:2]): line.split()[2:] for line in out.stdout.splitlines()[1:]}
    assert rows[("/lab", "stat")] == ["3", "0.030", "0.030", "0.030", "1"]
    assert rows[("/scratch", "bulk")] == ["1", "-", "-", "-", "1"]


def test_the_summary_leaves_out_rows_older_than_since(tmp_path):
    csv = _csv(tmp_path, [
        ["2020-01-01T00:00:00+0000", "h", "", "/lab", "lustre", "stat", "9.0000", "ok"],
        ["not a stamp", "h", "", "/lab", "lustre", "stat", "0.5000", "ok"]])
    out = _probe("--summary", "--csv", str(csv), "--since", "24h")
    assert out.returncode == 0, out.stderr
    [row] = out.stdout.splitlines()[1:]
    assert row.split()[2:] == ["1", "0.500", "0.500", "0.500", "0"]


@pytest.mark.parametrize("stamp, epoch", [
    ("2026-07-01T00:30:00-0400", 1782880200),
    ("2026-07-01T00:30:00-04:00", 1782880200),
    ("2026-07-01T10:00:00+0530", 1782880200),
    ("2026-07-01T04:30:00+00:00", 1782880200),
    ("2026-07-01T04:30:00", None),
    ("2026-13-01T00:00:00+0000", None),
    ("", None),
], ids=["probe-west", "date-west", "probe-east", "date-utc", "no-offset", "no-such-month",
        "empty"])
def test_a_stamp_is_read_with_its_utc_offset(stamp, epoch):
    assert _probe_module()._epoch(stamp) == epoch


@pytest.mark.parametrize("stamp", year_spelled("2026-07-01T00:30:00-0400")
                         + ["2026-07-01T00:30:00-%s00" % hours for hours in spelled("04")],
                         ids=ascii)
def test_a_stamp_in_digits_other_than_ascii_is_no_time(stamp):
    assert _probe_module()._epoch(stamp) is None


def _stamp(seconds_ago: int, east: int, colon: bool) -> str:
    """The stamp of seconds_ago in a zone east minutes ahead of UTC.

    Without colon it is what fs_probe.py writes, +HHMM; with colon what date -Is writes, +HH:MM.
    """
    clock = time.strftime("%Y-%m-%dT%H:%M:%S",
                          time.gmtime(time.time() - seconds_ago + east * 60))
    hours, minutes = divmod(abs(east), 60)
    return "%s%s%02d%s%02d" % (clock, "-" if east < 0 else "+", hours, ":" if colon else "",
                               minutes)


@pytest.mark.parametrize("python", [sys.executable, "python3"],
                         ids=["this-python", "system-python3"])
@pytest.mark.parametrize("reader", ["UTC0", "EST5EDT", "IST-5:30"])
def test_since_counts_from_the_moment_whatever_the_writer_and_reader_zones(tmp_path, python,
                                                                          reader):
    """A row 59 minutes old is inside --since 1h, and one 61 minutes old is not."""
    rows = []
    for writer, colon in (("probe", False), ("date", True)):
        rows.append([_stamp(59 * 60, -240, colon), "h", "", "/recent-" + writer, "lustre",
                     "stat", "0.0100", "ok"])
        rows.append([_stamp(61 * 60, 330, colon), "h", "", "/old-" + writer, "lustre",
                     "stat", "0.0100", "ok"])
    csv = _csv(tmp_path, rows)
    out = subprocess.run([python, str(PROBE), "--summary", "--csv", str(csv), "--since", "1h"],
                         capture_output=True, text=True, timeout=60,
                         env=child_env.environment(TZ=reader))
    assert out.returncode == 0, out.stderr
    assert [line.split()[0] for line in out.stdout.splitlines()[1:]] == [
        "/recent-date", "/recent-probe"], out.stdout


def _old_row(tmp_path):
    return _csv(tmp_path, [
        ["2020-01-01T00:00:00+0000", "h", "", "/lab", "lustre", "stat", "9.0000", "ok"]])


@pytest.mark.parametrize("python", [sys.executable, "python3"],
                         ids=["this-python", "system-python3"])
@pytest.mark.parametrize("since", ["a while", "24hours", "24", "h", "", "1.5h", "-1h", "24H",
                                   "24h ", "24h\n"] + spelled("24h"), ids=ascii)
def test_a_since_it_cannot_read_is_refused_and_nothing_is_summarized(tmp_path, python, since):
    csv = _old_row(tmp_path)
    out = subprocess.run([python, str(PROBE), "--summary", "--csv", str(csv),
                          "--since=%s" % since],
                         capture_output=True, text=True, timeout=60, env=child_env.environment())
    assert out.returncode == 2, out.stdout
    assert out.stdout == ""
    assert "argument --since:" in out.stderr and "such as 24h or 7d" in out.stderr, out.stderr


@pytest.mark.parametrize("args", [["--summary", "--since"], ["--summary", "--since", ""],
                                  ["--since", "--summary"]],
                         ids=["at-the-end", "empty", "followed-by-an-option"])
def test_the_latency_summary_refuses_a_since_with_no_duration(tmp_path, args):
    done = subprocess.run([str(BIN / "fslatency.sh"), *args], capture_output=True, text=True,
                          timeout=60,
                          env={**_env(tmp_path), "FSLATENCY_CSV": str(_old_row(tmp_path))})
    assert done.returncode == 2, done.stdout
    assert "fslatency.sh: --since needs a duration after it, such as 24h or 7d" in done.stderr, (
        done.stderr)
    assert "/lab" not in done.stdout


def test_the_latency_summary_refuses_a_since_it_cannot_read(tmp_path):
    done = subprocess.run([str(BIN / "fslatency.sh"), "--summary", "--since", "24hours"],
                          capture_output=True, text=True, timeout=60,
                          env={**_env(tmp_path), "FSLATENCY_CSV": str(_old_row(tmp_path))})
    assert done.returncode == 2, done.stdout
    assert "'24hours' is not a duration" in done.stderr, done.stderr
    assert done.stdout == ""


def test_a_summary_without_a_csv_says_to_run_the_sweep_first(tmp_path):
    out = _probe("--summary", "--csv", str(tmp_path / "missing.csv"))
    assert out.returncode == 1
    assert "run fslatency.sh first" in out.stderr
