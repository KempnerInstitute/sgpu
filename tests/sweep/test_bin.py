import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import time

import pytest

from sgpu.sweep import cli, config_cmd, health_gate, storage_health
from tests import child_env, sgpu_command

from .test_health import _health

BIN = pathlib.Path(__file__).resolve().parents[2] / "bin" / "sweep"
SCRIPTS = sorted(BIN.glob("*.sh"))
HEALTH = BIN.parent / "health" / "fs_health.sh"
BASH = shutil.which("bash") or "/bin/bash"

HEREDOC = re.compile(r"(?<!<)<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
TIMEOUT_CALL = re.compile(r"(?:^|[\s;&|(])(timeout\s+(?:-s\s+\S+|\S+))", re.M)


def _real_addresses(text: str) -> list:
    """Email addresses in text, leaving out the reserved example.* domains."""
    return [found.group(0) for found in ADDRESS.finditer(text)
            if not found.group(0).split("@", 1)[1].startswith("example.")]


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


def test_there_are_scripts_to_check():
    assert {path.name for path in SCRIPTS} == {"act.sh", "cron.sh", "email.sh", "enforce.sh",
                                               "env.sh", "sweep_run.sh", "submit.sh"}


@pytest.mark.parametrize("path", SCRIPTS + [HEALTH], ids=lambda p: p.name)
def test_the_script_parses(path):
    done = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("path", SCRIPTS + [HEALTH], ids=lambda p: p.name)
def test_the_script_carries_no_comments(path):
    """Usage text lives in usage(), and the reasoning in docs/deployment.md."""
    assert not _comment_lines(path), "\n".join(_comment_lines(path))


@pytest.mark.parametrize("path", SCRIPTS + [HEALTH], ids=lambda p: p.name)
def test_the_script_names_no_person_or_site_directory(path):
    text = path.read_text()
    assert not _real_addresses(text), _real_addresses(text)
    assert not re.search(r"/n/[A-Za-z]", text), "a site directory is written into %s" % path.name


@pytest.mark.parametrize("path", SCRIPTS + [HEALTH], ids=lambda p: p.name)
def test_every_timeout_kills_a_command_that_outlives_its_signal(path):
    """timeout alone waits for a command that ignores SIGTERM or is stuck in a filesystem call."""
    calls = TIMEOUT_CALL.findall(_code(path))
    assert all(call.split()[1] == "-k" or call.split()[1:] == ["-s", "KILL"]
               for call in calls), calls


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_every_sweep_subcommand_it_calls_exists(path):
    called = set(re.findall(r'"\$\{SWEEP\[@\]\}"\s+([a-z-]+)', _code(path)))
    unknown = sorted(name for name in called if name not in cli.BLURBS)
    assert not unknown, "%s calls %s, which is not a sgpu sweep command" % (path.name, unknown)


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_every_config_path_it_asks_for_exists(path):
    asked = set(re.findall(r'config\s+path\s+([a-z]+)', _code(path)))
    unknown = sorted(name for name in asked if name not in config_cmd.PATHS)
    assert not unknown, "%s asks for path %s, which is not one" % (path.name, unknown)


def test_the_round_never_arms_anything():
    code = _code(BIN / "sweep_run.sh")
    assert "execute" not in code, "sweep_run.sh arms an action: %r" % code
    assert not re.search(r"--(kill|email)\s+(execute|test)", code), \
        "sweep_run.sh arms an action: %r" % code


def test_the_round_measures_and_does_not_decide():
    code = _code(BIN / "sweep_run.sh")
    assert "--sweep" in code, "it still has to measure"
    assert "--kill" not in code, "the kill stage belongs to enforce.sh and its own allowlist"
    assert "--email" not in code, "the email stage belongs to email.sh and its own allowlist"


@pytest.mark.parametrize("name", ["enforce.sh", "email.sh"])
def test_the_stage_wrappers_do_not_bake_in_the_word(name):
    calls = [line for line in _code(BIN / name).splitlines() if "${SWEEP[@]}" in line]
    assert calls, "%s calls nothing through the SWEEP array" % name
    for line in calls:
        assert "execute" not in line and " test" not in line, \
            "%s arms its own round: %r" % (name, line)


STAGE_CONFIGS = {"enforce.sh": "sweep-enforce.toml", "email.sh": "sweep-email.toml"}


@pytest.mark.parametrize("name", sorted(STAGE_CONFIGS))
def test_the_stage_wrappers_name_a_config_of_their_own(name):
    code = _code(BIN / name)
    assert "--config" in code
    for stage, config in STAGE_CONFIGS.items():
        assert (config in code) is (stage == name), (name, config)


def test_the_stage_wrappers_run_one_stage_each():
    enforce, email = _code(BIN / "enforce.sh"), _code(BIN / "email.sh")
    assert "--kill" in enforce and "--email" not in enforce
    assert "--email" in email and "--kill" not in email


def test_cron_runs_the_round_rather_than_reimplementing_it():
    code = _code(BIN / "cron.sh")
    assert "sweep_run.sh" in code
    assert not re.search(r'(\bsgpu\s+sweep\b|\$\{SWEEP\[@\]\})', code), (
        "cron.sh runs the tool itself instead of deferring to sweep_run.sh: %r" % code)


def test_cron_arms_nothing_of_its_own():
    code = _code(BIN / "cron.sh")
    assert "execute" not in code
    assert "--kill" not in code and "--email" not in code


def test_cron_does_not_submit():
    code = _code(BIN / "cron.sh")
    for word in ("sbatch", "--partition", "--mem", "#SBATCH"):
        assert word not in code, "cron.sh submits: %r" % word


def test_cron_execs_the_round_so_the_shell_does_not_linger():
    code = _code(BIN / "cron.sh")
    assert re.search(r'exec\s+"\$HERE/\$ROUND"', code)


def test_cron_finds_the_round_beside_itself():
    code = _code(BIN / "cron.sh")
    assert "BASH_SOURCE" in code
    assert "$HERE/$ROUND" in code
    assert "ROUND=sweep_run.sh" in code, "and it still defaults to the measure-only round"


def test_cron_falls_back_to_the_terminal_rather_than_writing_nowhere():
    code = _code(BIN / "cron.sh")
    assert code.count('exec "$HERE/$ROUND"') >= 2, (
        "cron.sh has no fallback path when stdout is not a file")


def test_the_round_gates_on_preflight_before_any_stage():
    code = _code(BIN / "sweep_run.sh")
    assert code.index("preflight") < code.index("--sweep")


def test_the_submitter_names_an_absolute_log_path():
    code = _code(BIN / "submit.sh")
    assert '--output="$LOGS/' in code
    assert "cd; \"$LOGS\"" not in code and "cd $LOGS" not in code


def test_the_submitter_submits_the_round_and_not_a_batch_file():
    assert not list(BIN.glob("*.sbatch")), "a batch file came back"
    code = _code(BIN / "submit.sh")
    assert "sbatch" in code and "sweep_run.sh" in code
    assert "--wrap=" in code, "a submitted copy cannot find env.sh; see sweep_run.sh"


def test_the_submitter_names_a_whole_allocation(tmp_path):
    code = _code(BIN / "submit.sh")
    for flag in ("--partition=", "--time=", "--cpus-per-task=", "--mem=", "--job-name="):
        assert flag in code, "submit.sh asks for no %s" % flag
    assert 'mkdir -p "$LOGS"' in code, "Slurm will not create the log directory"


def test_the_submitter_bakes_in_no_partition_or_account():
    """A site value with no generic default comes from the environment, or is left to Slurm."""
    code = _code(BIN / "submit.sh")
    assert not re.search(r"--(partition|account)=[A-Za-z0-9]", code), code
    assert re.search(r'^PARTITION="\$\{SGPU_SLURM_PARTITION:-\}"$', code, re.M)
    assert re.search(r'^ACCOUNT="\$\{SGPU_SLURM_ACCOUNT:-\}"$', code, re.M)
    assert re.search(r'\$\{PARTITION:\+--partition="\$PARTITION"\}', code)
    assert re.search(r'\$\{ACCOUNT:\+--account="\$ACCOUNT"\}', code)


def _submitted(tmp_path, **extra):
    """sbatch's argv from submit.sh, on a PATH where no real Slurm command can be reached."""
    box = tmp_path / "sandbox-bin"
    box.mkdir()
    for tool in ("dirname", "mkdir"):
        found = shutil.which(tool)
        assert found, "%s is not installed" % tool
        (box / tool).symlink_to(found)
    argv = tmp_path / "sbatch-argv"
    sbatch = box / "sbatch"
    sbatch.write_text('#!/bin/bash\nprintf "%%s\\n" "$@" > "%s"\n' % argv)
    sbatch.chmod(0o755)
    sgpu = tmp_path / "sgpu"
    sgpu.write_text("#!/bin/bash\nexit 0\n")
    sgpu.chmod(0o755)
    env = child_env.environment({}, first=[box], HOME=str(tmp_path), SGPU_CMD=str(sgpu),
                                SGPU_SLURM_LOGS=str(tmp_path / "logs"), **extra)
    done = subprocess.run([BASH, str(BIN / "submit.sh"), "gpu_a", "gpu_b"],
                          capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "logs").is_dir(), "the log directory was not created"
    return argv.read_text().splitlines()


def test_an_unset_partition_and_account_are_left_to_slurm(tmp_path):
    argv = _submitted(tmp_path)
    assert not [a for a in argv if a.startswith(("--partition", "--account"))], argv
    assert "--time=00:45:00" in argv and "--job-name=sgpu-sweep" in argv
    assert "--output=%s/%%x-%%j.out" % (tmp_path / "logs") in argv
    assert argv[-1] == "--wrap='%s/sweep_run.sh' 'gpu_a' 'gpu_b'" % BIN


AWKWARD = ["gpu a", "it's", "*", "$(touch injected)", "a;b", "`id`", "\\x", "", "--x=y z", "'",
           "two\nlines"]


def test_the_batch_job_runs_the_round_with_exactly_the_arguments_given(tmp_path):
    copy = tmp_path / "it's a \"$checkout\"" / "bin" / "sweep"
    copy.mkdir(parents=True)
    for name in ("submit.sh", "env.sh"):
        shutil.copy(BIN / name, copy / name)
    got = tmp_path / "argv"
    (copy / "sweep_run.sh").write_text('#!/bin/bash\nprintf "%%s\\0" "$@" > "%s"\n' % got)
    (copy / "sweep_run.sh").chmod(0o755)
    shim, _asked, _ran = _sgpu_shim(tmp_path)
    box = tmp_path / "sandbox-bin"
    box.mkdir()
    for tool in ("dirname", "mkdir"):
        (box / tool).symlink_to(shutil.which(tool))
    wrap = tmp_path / "wrap"
    (box / "sbatch").write_text('#!/bin/bash\nfor a; do case "$a" in --wrap=*) '
                                'printf "%%s" "${a#--wrap=}" > "%s" ;; esac; done\n' % wrap)
    (box / "sbatch").chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    (work / "gpu_h100").write_text("")
    env = child_env.environment({}, first=[box], HOME=str(tmp_path), SGPU_CMD=str(shim),
                                SGPU_SLURM_LOGS=str(tmp_path / "logs"))
    done = subprocess.run([BASH, str(copy / "submit.sh"), *AWKWARD], capture_output=True,
                          text=True, env=env, cwd=str(work))
    assert done.returncode == 0, done.stderr

    ran = subprocess.run(["/bin/sh", "-c", wrap.read_text()], capture_output=True, text=True,
                         env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path)),
                         cwd=str(work))
    assert ran.returncode == 0, ran.stderr
    assert got.read_text().split("\0")[:-1] == AWKWARD
    assert not (work / "injected").exists(), "an argument was run as a command"


def test_the_partition_and_account_come_from_the_environment(tmp_path):
    argv = _submitted(tmp_path, SGPU_SLURM_PARTITION="cpu_queue", SGPU_SLURM_ACCOUNT="lab_x")
    assert "--partition=cpu_queue" in argv and "--account=lab_x" in argv, argv


def test_only_the_submitter_knows_about_slurm(tmp_path):
    for name in ("env.sh", "sweep_run.sh"):
        code = _code(BIN / name)
        for word in ("sbatch", "--partition", "--mem", "#SBATCH", "#SCRON"):
            assert word not in code, "%s knows about Slurm: %r" % (name, word)


def test_the_root_is_defined_in_one_place(tmp_path):
    assert "SGPU_ROOT=" in _code(BIN / "env.sh")
    for stale in ("JOBSCOPE_ROOT=", "SGPU_SCOPE_ROOT=", "PYTHONPATH="):
        assert stale not in _code(BIN / "env.sh"), (
            "env.sh should not set %s: sgpu.scope ships with this tool, and $PYTHONPATH is\n"
            "searched before site-packages, which is what made the old arrangement unsafe"
            % stale)
    for name in ("sweep_run.sh", "submit.sh"):
        code = _code(BIN / name)
        assert "SGPU_ROOT=" not in code, "%s redefines SGPU_ROOT" % name


def _sgpu_shim(directory: pathlib.Path, fails: str = "") -> tuple:
    """A fake sgpu: ``sweep config path NAME`` prints /resolved/NAME, or fails as a malformed
    configuration does when NAME is ``fails``, and is noted in ``asked``; any other call, a
    stage, is recorded in ``ran`` with the paths it was handed."""
    asked, ran, shim = directory / "asked", directory / "ran", directory / "sgpu"
    shim.write_text(
        '#!/bin/bash\n'
        'if [ "$2 $3" = "config path" ]; then\n'
        '    echo "$4" >> "%s"\n'
        '    if [ "$4" = "%s" ]; then\n'
        '        echo "sweep: error: cannot parse /nowhere/sweep.toml" >&2\n'
        '        exit 2\n'
        '    fi\n'
        '    echo "/resolved/$4"\n'
        '    exit 0\n'
        'fi\n'
        'echo "$* BASE=${SGPU_SWEEP_BASE-unset} DB=${SGPU_SWEEP_DB-unset}'
        ' REPLICAS=${SGPU_SWEEP_DB_REPLICAS-unset}" >> "%s"\n' % (asked, fails, ran))
    shim.chmod(0o755)
    return shim, asked, ran


def _sandbox(tmp_path, ran: pathlib.Path) -> pathlib.Path:
    """A PATH holding the few tools the wrappers use and an sbatch that only records."""
    box = tmp_path / "sandbox-bin"
    box.mkdir()
    for tool in ("cat", "dirname", "mkdir", "timeout"):
        found = shutil.which(tool)
        assert found, "%s is not installed" % tool
        (box / tool).symlink_to(found)
    sbatch = box / "sbatch"
    sbatch.write_text('#!/bin/bash\necho "sbatch $*" >> "%s"\n' % ran)
    sbatch.chmod(0o755)
    return box


def _source_env(tmp_path, extra_env=None, show="PP=${PYTHONPATH:-}", bin_dir=None):
    shim, _asked, _ran = _sgpu_shim(tmp_path)
    env = child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path), SGPU_CMD=str(shim),
                                searched=("SGPU_SWEEP_CONFIG", "SGPU_SCOPE_CONFIG"),
                                **(extra_env or {}))
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "%s/env.sh" || exit 1; echo "%s"' % (bin_dir or BIN, show)],
        capture_output=True, text=True, env=env, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.mark.parametrize("probe, flock_status, timeout_status", [
    ("1", "sleep", 137), ("1", "sleep", 124), ("0", "0", 137), ("0.5", "0", 137),
    ("1", "75", 137), ("x", "0", 137),
])
def test_env_deploy_lock_deadline(tmp_path, probe, flock_status, timeout_status):
    root = tmp_path / "root"
    scripts = root / "bin" / "sweep"
    scripts.mkdir(parents=True)
    shutil.copy(BIN / "env.sh", scripts / "env.sh")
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
    sgpu = tmp_path / "sgpu"
    sgpu.write_text('#!/bin/sh\n: > "%s"\n' % ran)
    sgpu.chmod(0o755)
    started = time.monotonic()
    done = subprocess.run(
        ["bash", "-c", '. "$1" || exit 1; "$SGPU_CMD"', "env", str(scripts / "env.sh")],
        env=child_env.environment({}, PATH="%s:/usr/bin:/bin" % tools, SGPU_CMD=str(sgpu),
                                  SGPU_LOCK_PROBE_SECONDS=probe, SGPU_SWEEP_BASE="/base",
                                  SGPU_SWEEP_DB="/db", SGPU_SWEEP_DB_REPLICAS="/replicas"),
        capture_output=True, text=True, timeout=20)
    assert time.monotonic() - started < 20
    if flock_status == "sleep":
        assert done.returncode == 1, done.stderr
        assert ("env.sh: the lock service of %s did not answer in 11 s, so nothing keeps "
                "a deploy apart from running scripts, and nothing runs" % root) in done.stderr
    elif probe == "x":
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


@pytest.mark.parametrize("files,found", [
    (("configfiles/sweep.toml",), "configfiles/sweep.toml"),
    (("sweep.toml",), "sweep.toml"),
    (("configfiles/sweep.toml", "sweep.toml"), "configfiles/sweep.toml"),
])
def test_the_clone_finds_its_own_config_from_any_directory(tmp_path, files, found):
    clone = tmp_path / "clone"
    (clone / "bin" / "sweep").mkdir(parents=True)
    shutil.copy(BIN / "env.sh", clone / "bin" / "sweep" / "env.sh")
    for name in files:
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / name).write_text("")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    assert _source_env(elsewhere, show="C=${SGPU_SWEEP_CONFIG:-}",
                       bin_dir=clone / "bin" / "sweep") == "C=%s" % (clone / found)


def test_an_explicit_config_is_not_overridden(tmp_path):
    assert _source_env(tmp_path, {"SGPU_SWEEP_CONFIG": "/by/hand.toml"},
                       show="C=$SGPU_SWEEP_CONFIG") == "C=/by/hand.toml"


def test_a_clone_with_no_config_is_left_to_discovery(tmp_path):
    fake = tmp_path / "clone" / "bin" / "sweep"
    fake.mkdir(parents=True)
    (fake / "env.sh").write_text((BIN / "env.sh").read_text())
    shim, _asked, _ran = _sgpu_shim(tmp_path)
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "%s/env.sh"; echo "C=${SGPU_SWEEP_CONFIG:-unset}"' % fake],
        capture_output=True, text=True, cwd=str(tmp_path),
        env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path),
                                  SGPU_CMD=str(shim), searched=("SGPU_SWEEP_CONFIG",)))
    assert "C=unset" in done.stdout, done.stdout


def test_the_round_needs_its_environment_to_run_at_all(tmp_path):
    copy = tmp_path / "slurm_script"
    copy.write_text((BIN / "sweep_run.sh").read_text())
    done = subprocess.run(["bash", str(copy)], capture_output=True, text=True,
                          env=child_env.environment({}, PATH="/usr/bin:/bin",
                                                    HOME=str(tmp_path)))
    assert done.returncode != 0
    assert "### sgpu sweep run" not in done.stdout, "it ran a stage with nothing set up"


def test_the_tool_word_is_written_once():
    assert _code(BIN / "env.sh").count("SWEEP=(") == 1
    for name in ("sweep_run.sh", "submit.sh"):
        code = _code(BIN / name)
        assert "SGPU_CMD" not in code, "%s should call \"${SWEEP[@]}\", not $SGPU_CMD" % name


def test_the_executable_it_names_is_one_the_project_installs():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    root = pathlib.Path(__file__).resolve().parents[2]
    with open(root / "pyproject.toml", "rb") as handle:
        declared = set(tomllib.load(handle)["project"]["scripts"])
    named = set(re.findall(r'\.venv/bin/([A-Za-z0-9_.-]+)', _code(BIN / "env.sh")))
    assert named, "env.sh names no executable at all"
    assert named <= declared, ("env.sh calls %s; pyproject installs %s"
                               % (sorted(named), sorted(declared)))


def test_env_sets_the_paths_once_for_every_stage():
    code = _code(BIN / "env.sh")
    for name, path in (("SGPU_SWEEP_BASE", "output"), ("SGPU_SWEEP_DB", "store"),
                       ("SGPU_SWEEP_DB_REPLICAS", "replicas")):
        assert re.search(r'=\$\{%s:-\$\("\$\{SWEEP\[@\]\}" config path %s\)\}' % (name, path),
                         code), "%s is not resolved with a :- default" % name
        assert re.search(r'^export %s="\$_[a-z]+"$' % name, code, re.M), \
            "%s is not exported once resolved" % name


def test_env_runs_no_command_inside_an_export():
    """export VAR=$(cmd) succeeds whatever cmd did, so a failed resolution would go unseen."""
    exports = [line for line in _code(BIN / "env.sh").splitlines() if "export " in line]
    assert exports, "env.sh exports nothing; the filter stopped matching"
    assert not [line for line in exports if "$(" in line], exports


@pytest.mark.parametrize("fails", ["output", "store", "replicas"])
def test_env_exports_no_path_when_one_cannot_be_resolved(tmp_path, fails):
    shim, _asked, _ran = _sgpu_shim(tmp_path, fails=fails)
    done = subprocess.run(
        ["bash", "-c", 'set -u; . "%s/env.sh"; echo "status=$? B=${SGPU_SWEEP_BASE-unset} '
         'D=${SGPU_SWEEP_DB-unset} R=${SGPU_SWEEP_DB_REPLICAS-unset}"' % BIN],
        capture_output=True, text=True, cwd=str(tmp_path),
        env=child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(tmp_path),
                                  SGPU_CMD=str(shim),
                                  SGPU_SWEEP_CONFIG=str(tmp_path / "missing.toml")))
    assert done.stdout.strip() == "status=1 B=unset D=unset R=unset"
    assert "sweep: error: cannot parse /nowhere/sweep.toml" in done.stderr, "sgpu's error was lost"
    assert "env.sh: sgpu could not resolve the sweep paths (above), so nothing runs." \
        in done.stderr


@pytest.mark.parametrize("name, argv, extra", [
    ("sweep_run.sh", ["gpu"], {}),
    ("enforce.sh", [], {}),
    ("email.sh", [], {}),
    ("email.sh", ["test"], {"TEST_EMAIL": "ops@example.org"}),
    ("submit.sh", ["gpu"], {"SGPU_SLURM_LOGS": "logs"}),
])
@pytest.mark.parametrize("fails", ["output", "store", "replicas"])
def test_a_wrapper_invokes_no_stage_when_the_paths_cannot_be_resolved(tmp_path, name, argv,
                                                                       extra, fails):
    shim, asked, ran = _sgpu_shim(tmp_path, fails=fails)
    env = child_env.environment({}, first=[_sandbox(tmp_path, ran)], HOME=str(tmp_path),
                                SGPU_CMD=str(shim),
                                SGPU_SWEEP_CONFIG=str(tmp_path / "missing.toml"), **extra)
    done = subprocess.run([BASH, str(BIN / name)] + argv, capture_output=True, text=True,
                          env=env, cwd=str(tmp_path))
    assert done.returncode == 1, (done.stdout, done.stderr)
    assert not ran.exists(), "%s went on to %s" % (name, ran.read_text())
    assert "###" not in done.stdout
    assert fails in asked.read_text().split()
    assert "sweep: error: cannot parse /nowhere/sweep.toml" in done.stderr, "sgpu's error was lost"
    assert "env.sh: sgpu could not resolve the sweep paths" in done.stderr


@pytest.mark.parametrize("given", [{}, {"SGPU_SWEEP_DB": "/given/idle.sqlite3"}])
def test_a_wrapper_hands_its_stage_the_resolved_paths(tmp_path, given):
    shim, asked, ran = _sgpu_shim(tmp_path)
    env = child_env.environment({}, first=[_sandbox(tmp_path, ran)], HOME=str(tmp_path),
                                SGPU_CMD=str(shim), SGPU_SWEEP_ENFORCE_CONFIG="/kill.toml",
                                **given)
    done = subprocess.run([BASH, str(BIN / "enforce.sh")], capture_output=True, text=True,
                          env=env, cwd=str(tmp_path))
    assert done.returncode == 0, done.stderr
    db = given.get("SGPU_SWEEP_DB", "/resolved/store")
    assert ran.read_text().splitlines() == [
        "sweep run --config /kill.toml --kill dry-run BASE=/resolved/output DB=%s "
        "REPLICAS=/resolved/replicas" % db]
    assert ("store" in asked.read_text().split()) is not bool(given)


@pytest.mark.parametrize("name", ["enforce.sh", "email.sh"])
@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_the_stage_wrappers_answer_for_themselves_without_any_configuration(tmp_path, name,
                                                                            flag):
    shim, asked, ran = _sgpu_shim(tmp_path, fails="output")
    done = subprocess.run([BASH, str(BIN / name), flag], capture_output=True, text=True,
                          cwd=str(tmp_path),
                          env=child_env.environment(
                              {}, first=[_sandbox(tmp_path, ran)], HOME=str(tmp_path),
                              SGPU_CMD=str(shim),
                              SGPU_SWEEP_CONFIG=str(tmp_path / "missing.toml")))
    assert done.returncode == 0, done.stderr
    assert "Usage: %s" % name in done.stdout
    assert done.stderr == ""
    assert not asked.exists() and not ran.exists(), "help asked sgpu something"


def test_every_environment_variable_env_sets_is_one_the_tool_reads():
    known = {name for name, _ in config_cmd.OVERRIDES} | {"SGPU_SWEEP_CONFIG"}
    exported = set(re.findall(r'export (SGPU_SWEEP_[A-Z_]+)=', _code(BIN / "env.sh")))
    assert exported, "env.sh exports nothing; the regex stopped matching"
    assert not (exported - known), "env.sh sets %s, which nothing reads" % sorted(exported - known)


def test_the_wrapper_and_the_direct_cli_use_one_store_when_base_and_db_are_relative(tmp_path):
    work = tmp_path.resolve()
    config = work / "sweep.toml"
    config.write_text('[paths]\nbase = "rounds"\ndb = "idle.sqlite3"\n')
    env = child_env.environment({}, PATH="/usr/bin:/bin", HOME=str(work),
                                SGPU_SWEEP_CONFIG=str(config),
                                **sgpu_command.environment(work / "sgpu-command"))
    asked = {}
    for name in ("output", "store"):
        direct = subprocess.run([env["SGPU_CMD"], "sweep", "config", "path", name],
                                capture_output=True, text=True, env=env, cwd=str(work))
        wrapped = subprocess.run(
            [BASH, "-c", 'set -u; . "%s/env.sh"; "${SWEEP[@]}" config path %s' % (BIN, name)],
            capture_output=True, text=True, env=env, cwd=str(work))
        assert direct.returncode == 0 and wrapped.returncode == 0, (direct.stderr,
                                                                    wrapped.stderr)
        asked[name] = {os.path.join(str(work), done.stdout.strip())
                       for done in (direct, wrapped)}
    assert asked == {"output": {str(work / "rounds")},
                     "store": {str(work / "rounds" / "idle.sqlite3")}}, asked


@pytest.mark.parametrize("name", ["enforce.sh", "email.sh"])
@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_the_stage_wrappers_answer_for_themselves(name, flag, tmp_path):
    done = subprocess.run([str(BIN / name), flag], capture_output=True, text=True,
                          cwd=str(tmp_path), env=child_env.environment())
    assert done.returncode == 0, done.stderr
    out = done.stdout
    assert name in out, "it should name itself"
    assert "execute" in out, "the arming word has to appear in the usage"
    assert "sgpu sweep run --help" in out, "and point at the flags it passes through"


@pytest.mark.parametrize("name, modes, config, override, allowlist, also", [
    ("enforce.sh", ("dry-run", "execute"), "sweep-enforce.toml", "SGPU_SWEEP_ENFORCE_CONFIG",
     "[kill.only]", "permits nothing"),
    ("email.sh", ("dry-run", "test", "execute"), "sweep-email.toml", "SGPU_SWEEP_EMAIL_CONFIG",
     "[mail.only]", "TEST_EMAIL"),
])
def test_the_help_says_what_the_old_header_said(name, modes, config, override, allowlist, also):
    """The usage replaced a comment header printed as help: modes, config and allowlist."""
    done = subprocess.run([str(BIN / name), "--help"], capture_output=True, text=True,
                          env=child_env.environment())
    assert done.returncode == 0, done.stderr
    out = done.stdout
    for mode in modes:
        assert re.search(r"(^|\s)%s(\s|$)" % re.escape(mode), out, re.M), mode
    for word in (config, override, allowlist, also):
        assert word in out, word


def test_the_email_help_says_every_mode_also_selects_stored_cancellations():
    """pipeline.pending_kills selects pending confirmed cancellations before any warning."""
    done = subprocess.run([str(BIN / "email.sh"), "--help"], capture_output=True, text=True,
                          env=child_env.environment())
    assert done.returncode == 0, done.stderr
    out = " ".join(done.stdout.split())
    assert ("Every notify mode, a warning round included, also selects the pending notices "
            "about confirmed cancellations already in the store") in out, out
    assert "nothing was canceled" not in out
    assert "job_observations instead" not in out


def test_act_never_arms_a_cancellation():
    code = _code(BIN / "act.sh")
    assert "execute" not in code, "act.sh arms a real action: %r" % code
    assert re.search(r'email\.sh"?\s+test', code), "it should still rehearse the notice"


def test_act_runs_the_three_stages_in_order():
    ran = re.findall(r'"\$HERE/(\S+?\.sh)"', _code(BIN / "act.sh"))
    assert ran == ["sweep_run.sh", "enforce.sh", "email.sh"], ran


def test_act_goes_through_the_wrappers_not_the_tool():
    code = _code(BIN / "act.sh")
    assert not re.search(r'(\bsgpu\s+sweep\b|\$\{SWEEP\[@\]\})', code), (
        "act.sh runs the tool itself instead of deferring to the wrappers: %r" % code)


def test_act_carries_no_rehearsal_address_of_its_own():
    code = _code(BIN / "act.sh")
    assert not re.search(r"TEST_EMAIL:-[^}]", code), "act.sh defaults the rehearsal address"
    assert not _real_addresses((BIN / "act.sh").read_text())
    assert "export TEST_EMAIL" not in code, "exported, it would reach `execute` too"
    assert "TEST_EMAIL" in _code(BIN / "email.sh")


def _act_with_recording_stages(tmp_path):
    work = tmp_path / "bin"
    work.mkdir()
    shutil.copy(BIN / "act.sh", work / "act.sh")
    ran = tmp_path / "ran"
    for name in ("sweep_run.sh", "enforce.sh", "email.sh"):
        stage = work / name
        stage.write_text('#!/bin/bash\necho "%s $* TEST_EMAIL=${TEST_EMAIL-unset}" >> "%s"\n'
                         % (name, ran))
        stage.chmod(0o755)
    return work / "act.sh", ran


def test_act_refuses_to_start_without_a_rehearsal_address(tmp_path):
    act, ran = _act_with_recording_stages(tmp_path)
    done = subprocess.run([str(act), "gpu_a"], capture_output=True, text=True,
                          env=child_env.environment({}, PATH="/usr/bin:/bin",
                                                    HOME=str(tmp_path)))
    assert done.returncode == 2, done.stderr
    assert "TEST_EMAIL" in done.stderr
    assert not ran.exists(), "a stage ran with no rehearsal address: %s" % ran.read_text()


def test_act_hands_the_address_to_the_notify_stage_alone(tmp_path):
    act, ran = _act_with_recording_stages(tmp_path)
    done = subprocess.run([str(act), "gpu_a"], capture_output=True, text=True,
                          env=child_env.environment({}, PATH="/usr/bin:/bin",
                                                    HOME=str(tmp_path),
                                                    TEST_EMAIL="ops@example.org"))
    assert done.returncode == 0, done.stderr
    assert ran.read_text().splitlines() == [
        "sweep_run.sh gpu_a TEST_EMAIL=unset",
        "enforce.sh  TEST_EMAIL=unset",
        "email.sh test TEST_EMAIL=ops@example.org",
    ]


def test_cron_can_run_either_round():
    assert "*.sh)" in _code(BIN / "cron.sh"), "a .sh first argument names another round"


def test_the_storage_check_keeps_the_interface_the_health_gate_calls():
    done = subprocess.run([BASH, str(HEALTH), "--help"], capture_output=True, text=True,
                          env=child_env.environment())
    assert done.returncode == 0, done.stderr
    for word in ("-f, --fs PATH", "-t, --timeout SEC", "--no-procs", "SGPU_SUPPORT_CONTACT",
                 "0 healthy, 1 warnings", "2 critical"):
        assert word in done.stdout, word


def test_the_storage_check_says_so_when_nothing_matched(tmp_path):
    done = subprocess.run([BASH, str(HEALTH), "-f", str(tmp_path / "not-a-mount"), "--no-procs"],
                          capture_output=True, text=True, timeout=120,
                          env=child_env.environment())
    assert done.returncode == 1, done.stdout
    assert "no filesystems matched" in done.stdout


def _local_mountpoint() -> str:
    """A memory or local mountpoint to point the check at, so no shared filesystem is touched."""
    with open("/proc/mounts") as handle:
        mounted = {line.split()[1] for line in handle if len(line.split()) > 2}
    for candidate in ("/dev/shm", "/run", "/tmp"):
        if candidate in mounted:
            return candidate
    pytest.skip("no local mountpoint to check here")


@pytest.mark.parametrize("contact", ["storage-help@example.org", None])
def test_a_critical_finding_names_whoever_should_hear_of_it(tmp_path, contact):
    """A stat that never answers is a stalled mount: CRIT, exit 2, and who to tell."""
    mount = _local_mountpoint()
    slow = tmp_path / "slow-bin"
    slow.mkdir()
    stat = slow / "stat"
    stat.write_text("#!/bin/bash\nexec sleep 30\n")
    stat.chmod(0o755)
    env = child_env.environment({}, first=[slow], PATH="/usr/bin:/bin", HOME=str(tmp_path))
    if contact:
        env["SGPU_SUPPORT_CONTACT"] = contact
    done = subprocess.run([BASH, str(HEALTH), "-f", mount, "-t", "1", "--no-procs"],
                          capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 2, done.stdout
    assert re.search(r"^\s+CRIT\s+%s unresponsive" % re.escape(mount), done.stdout, re.M), (
        done.stdout)
    assert "LUSTRE" not in done.stdout, "-f did not narrow the check to %s" % mount
    if contact:
        assert "report to %s" % contact in done.stdout, done.stdout
    else:
        assert "your storage administrators" in done.stdout, done.stdout
        assert not ADDRESS.search(done.stdout), done.stdout


LCTL = {
    "ost_conn_uuid": "osc.scratch-OST0000-osc-ffff0001.ost_conn_uuid=10.0.0.2@o2ib\n",
    "ost_server_uuid": ("osc.scratch-OST0000-osc-ffff0001.ost_server_uuid=\n"
                        "scratch-OST0000_UUID\tFULL\n"),
    "mds_server_uuid": "scratch-MDT0000_UUID\tFULL\n",
    "state": ("osc.scratch-OST0000-osc-ffff0001.state=\ncurrent_state: FULL\nstate_history:\n"
              " - [ 1700000000, CONNECTING ]\n - [ 1700000001, FULL ]\n"),
}
LFS = {
    "df -i": ("UUID                      Inodes       IUsed       IFree IUse% Mounted on\n"
              "scratch-MDT0000_UUID     1000000        1000      999000   1% /scratch[MDT:0]\n"
              "scratch-OST0000_UUID     1000000        1000      999000   1% /scratch[OST:0]\n\n"
              "filesystem_summary:      1000000        1000      999000   1% /scratch\n"),
    "df": ("UUID                   1K-blocks        Used   Available Use% Mounted on\n"
           "scratch-MDT0000_UUID     1000000       10000      990000   1% /scratch[MDT:0]\n"
           "scratch-OST0000_UUID    10000000     1000000     9000000  10% /scratch[OST:0]\n\n"
           "filesystem_summary:     10000000     1000000     9000000  10% /scratch\n"),
}


@pytest.fixture(scope="module")
def lustre_tools(tmp_path_factory):
    """Every command of /usr/bin and /bin except lctl, lfs and dmesg, which the tests fake."""
    tools = tmp_path_factory.mktemp("tools")
    for directory in ("/usr/bin", "/bin"):
        for command in pathlib.Path(directory).iterdir():
            link = tools / command.name
            if command.name in ("lctl", "lfs", "dmesg") or os.path.lexists(link):
                continue
            if command.is_file() and os.access(command, os.X_OK):
                link.symlink_to(command)
    return tools


def _fake(directory: pathlib.Path, name: str, answers: dict) -> None:
    """A stand-in for name that answers by a word of its arguments: text, an exit status, or None to hang."""
    script = ["#!/bin/bash", 'case "$*" in']
    for number, (word, answer) in enumerate(answers.items()):
        if answer is None:
            action = "exec sleep 30"
        elif isinstance(answer, int):
            action = "exit %d" % answer
        else:
            reply = directory / ("%s-%d.txt" % (name, number))
            reply.write_text(answer)
            action = "cat %s" % shlex.quote(str(reply))
        script.append("    *%s*) %s ;;" % (shlex.quote(word), action))
    script += ["    *) exit 3 ;;", "esac", ""]
    tool = directory / name
    tool.write_text("\n".join(script))
    tool.chmod(0o755)


def _lustre_check(tmp_path, tools, lctl=LCTL, lfs=LFS, seconds=10, source="10.0.0.1@o2ib:/scratch"):
    """The storage check of one Lustre mount with lctl and lfs faked; None leaves one out."""
    mount = tmp_path / "scratch"
    mount.mkdir()
    mounts = tmp_path / "mounts"
    mounts.write_text("%s %s lustre rw,flock 0 0\n" % (source, mount))
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    _fake(fake, "dmesg", {})
    for name, answers in (("lctl", lctl), ("lfs", lfs)):
        if answers is not None:
            _fake(fake, name, answers)
    env = child_env.environment({}, first=[fake], PATH=str(tools), HOME=str(tmp_path),
                                FS_HEALTH_MOUNTS=str(mounts))
    return subprocess.run([BASH, str(HEALTH), "-f", str(mount), "-t", str(seconds), "--no-procs"],
                          capture_output=True, text=True, env=env, timeout=120)


def _critical(done, said: str) -> None:
    assert done.returncode == 2, done.stdout
    assert re.search(r"^\s+CRIT\s+.*%s" % re.escape(said), done.stdout, re.M), done.stdout
    assert "UNHEALTHY" in done.stdout, done.stdout


@pytest.mark.parametrize("servers", [
    LCTL["ost_server_uuid"],
    "osc.scratch-OST0000-osc-ffff0001.ost_server_uuid=scratch-OST0000_UUID\tFULL\n",
], ids=["value-below-its-name", "value-beside-its-name"])
def test_a_lustre_mount_whose_checks_all_answer_is_healthy(tmp_path, lustre_tools, servers):
    done = _lustre_check(tmp_path, lustre_tools, lctl={**LCTL, "ost_server_uuid": servers})
    assert done.returncode == 0, done.stdout
    for said in ("all 1 OST connections currently FULL/IDLE", "all 1 MDT connections FULL",
                 "no DISCONN events", "filesystem 10% used overall", "HEALTHY"):
        assert said in done.stdout, done.stdout


@pytest.mark.parametrize("tool", ["lctl", "lfs"])
def test_a_lustre_mount_is_critical_when_a_utility_it_needs_is_missing(tmp_path, lustre_tools, tool):
    done = _lustre_check(tmp_path, lustre_tools, **{tool: None})
    _critical(done, "%s is not installed here" % tool)


@pytest.mark.parametrize("tool, word, answer, said", [
    ("lctl", "ost_server_uuid", 1, "OST connections of scratch could not be read: lctl exited 1"),
    ("lctl", "mds_server_uuid", "", "MDT connections of scratch could not be read: lctl gave no output"),
    ("lctl", "state", None,
     "OST connection histories of scratch could not be read: lctl did not answer within 1s"),
    ("lfs", "df -i", 1, "inode use of {mount} could not be read: lfs exited 1"),
    ("lfs", "df", "", "capacity of {mount} could not be read: lfs gave no output"),
    ("lfs", "df", None, "capacity of {mount} could not be read: lfs did not answer within 1s"),
], ids=["lctl-fails", "lctl-says-nothing", "lctl-hangs", "lfs-fails", "lfs-says-nothing", "lfs-hangs"])
def test_a_lustre_check_that_cannot_run_is_critical(tmp_path, lustre_tools, tool, word, answer, said):
    answers = {"lctl": LCTL, "lfs": LFS}[tool]
    done = _lustre_check(tmp_path, lustre_tools, seconds=1, **{tool: {**answers, word: answer}})
    _critical(done, said.format(mount=tmp_path / "scratch"))


@pytest.mark.parametrize("tool, word, said", [
    ("lctl", "ost_server_uuid", "lctl listed no OST connection of scratch"),
    ("lctl", "mds_server_uuid", "MDT connection state nonsense"),
    ("lctl", "state", "lctl gave no OST connection history of scratch"),
    ("lfs", "df", "lfs df listed no Lustre target of {mount}"),
    ("lfs", "df -i", "lfs df -i listed no Lustre target of {mount}"),
], ids=["ost-connections", "mdt-connections", "connection-histories", "capacity", "inode-use"])
def test_a_lustre_answer_that_names_no_target_is_critical(tmp_path, lustre_tools, tool, word, said):
    answers = {"lctl": LCTL, "lfs": LFS}[tool]
    done = _lustre_check(tmp_path, lustre_tools, **{tool: {**answers, word: "nonsense\n"}})
    _critical(done, said.format(mount=tmp_path / "scratch"))


STATE = "osc.scratch-OST0000-osc-ffff0001.state=\n"
HISTORY = "current_state: FULL\nstate_history:\n"
UNREAD = "the connection history of scratch-OST%s-osc-ffff0001 could not be read: "
OST0000 = UNREAD % "0000"
NOT_SECONDS = OST0000 + "an event time is not a whole number of seconds"
NOT_AN_EVENT = OST0000 + "a line of its history is not an event of the form - [ SECONDS, STATE ]"
CUT_SHORT = "lctl cut it short before its state_history line"


@pytest.mark.parametrize("answer, said", [
    (STATE + "not-a-history\n",
     OST0000 + "lctl printed a line where its current_state line belongs"),
    (STATE, OST0000 + CUT_SHORT),
    (STATE + "current_state: FULL\n", OST0000 + CUT_SHORT),
    (LCTL["state"] + "osc.scratch-OST0001-osc-ffff0001.state=\ncurrent_state: FULL\n",
     UNREAD % "0001" + CUT_SHORT),
    (STATE + "current_state: FULL\n - [ 1700000000, FULL ]\n",
     OST0000 + "lctl printed a line where its state_history line belongs"),
    (STATE + HISTORY + " - [ 1700000000, FULL ]\n - [ 1700000001, CONN", NOT_AN_EVENT),
    (STATE + HISTORY + " - [ 1700000000, DISCONN ] trailing\n", NOT_AN_EVENT),
    (STATE + HISTORY + " - [ 17000x0000, DISCONN ]\n", NOT_SECONDS),
    (STATE + HISTORY + " - [ , DISCONN ]\n", NOT_SECONDS),
    (STATE + HISTORY + " - [ 1700000000.5, DISCONN ]\n", NOT_SECONDS),
    (STATE + HISTORY + " - [ -1700000000, DISCONN ]\n", NOT_SECONDS),
    (STATE.replace("=\n", "=FULL\n") + HISTORY,
     OST0000 + "lctl named it on a line that is not osc.TARGET.state="),
    ("current_state: FULL\n" + LCTL["state"],
     "the OST connection histories of scratch could not be read: lctl printed a line before "
     "the first target"),
], ids=["not-a-history", "name-only", "no-history-line", "second-cut-short", "events-unlisted",
        "event-cut-short", "event-trailing-text", "time-malformed", "time-missing",
        "time-fractional", "time-negative", "value-beside-the-name", "text-before-the-name"])
def test_a_lustre_connection_history_that_cannot_be_read_is_critical(tmp_path, lustre_tools,
                                                                     answer, said):
    done = _lustre_check(tmp_path, lustre_tools, lctl={**LCTL, "state": answer})
    _critical(done, said)
    assert "no DISCONN events" not in done.stdout, done.stdout


@pytest.mark.parametrize("events, code, said", [
    ("", 0, r"OK\s+no DISCONN events in last 60m"),
    (" - [ {old}, DISCONN ]\n - [ {old1}, FULL ]\n", 0, r"OK\s+no DISCONN events in last 60m"),
    (" - [ {new}, DISCONN ]\n - [ {new1}, FULL ]\n", 1,
     r"WARN\s+server 10\.0\.0\.2@o2ib unstable: 1 DISCONN events in last 60m"),
    (" - [ {new}, DISCONN ]\n - [ {new}, DISCONN ]\n - [ {new}, DISCONN ]\n"
     " - [ {new1}, FULL ]\n", 2,
     r"CRIT\s+server 10\.0\.0\.2@o2ib flapping: 3 DISCONN events across its targets in last 60m"),
], ids=["empty", "outside-the-window", "one-recent", "three-recent"])
def test_a_lustre_connection_history_is_judged_by_its_recent_disconnections(
        tmp_path, lustre_tools, events, code, said):
    now = int(time.time())
    history = events.format(old=now - 7200, old1=now - 7199, new=now - 60, new1=now - 59)
    done = _lustre_check(tmp_path, lustre_tools, lctl={**LCTL, "state": STATE + HISTORY + history})
    assert done.returncode == code, done.stdout
    assert re.search(said, done.stdout), done.stdout
    assert "could not be read" not in done.stdout, done.stdout


def _lfs_row(word, row):
    """The lfs answers with the OST row of ``lfs <word>`` replaced by ``row``; the MDT row still
    reads well."""
    old = next(line for line in LFS[word].splitlines(keepends=True)
               if line.startswith("scratch-OST0000_UUID"))
    return {**LFS, word: LFS[word].replace(old, row)}


@pytest.mark.parametrize("word, what", [("df", "capacity"), ("df -i", "inode use")])
@pytest.mark.parametrize("row", [
    "scratch-OST0000_UUID\n",
    "scratch-OST0000_UUID    10000000     1000000     9000000   ?% /scratch[OST:0]\n",
    "scratch-OST0000_UUID    10000000     1000000     9000000  1x% /scratch[OST:0]\n",
    "scratch-OST0000_UUID    10000000     1000000     9000000 /scratch[OST:0]\n",
    "scratch-OST0000_UUID    10000000           -     9000000  10% /scratch[OST:0]\n",
    "scratch-OST0000_UUID          : inactive device\n",
], ids=["uuid-only", "percentage-not-a-number", "percentage-malformed", "percentage-missing",
        "count-not-a-number", "inactive"])
def test_a_lustre_target_whose_reading_cannot_be_used_is_critical(tmp_path, lustre_tools, word,
                                                                  what, row):
    done = _lustre_check(tmp_path, lustre_tools, lfs=_lfs_row(word, row))
    _critical(done, "the %s of scratch-OST0000_UUID on %s could not be read: lfs %s gave no "
                    "usable answer for it" % (what, tmp_path / "scratch", word))


@pytest.mark.parametrize("word, use, code, said", [
    ("df", 90, 1, r"WARN\s+scratch-OST0000_UUID 90% full \(bytes\)"),
    ("df", 96, 2, r"CRIT\s+scratch-OST0000_UUID 96% full \(bytes\)"),
    ("df -i", 96, 2, r"CRIT\s+scratch-OST0000_UUID 96% full \(inodes\)"),
    ("df -i", 90, 0, r"HEALTHY"),
], ids=["bytes-warn", "bytes-critical", "inodes-critical", "inodes-below-critical"])
def test_a_lustre_target_is_judged_by_its_use(tmp_path, lustre_tools, word, use, code, said):
    row = "scratch-OST0000_UUID    10000000     1000000     9000000  %d%% /scratch[OST:0]\n" % use
    done = _lustre_check(tmp_path, lustre_tools, lfs=_lfs_row(word, row))
    assert done.returncode == code, done.stdout
    assert re.search(said, done.stdout), done.stdout


def test_a_lustre_mount_with_no_fsname_is_critical(tmp_path, lustre_tools):
    done = _lustre_check(tmp_path, lustre_tools, source="10.0.0.1@o2ib:/")
    _critical(done, "no Lustre fsname in its mount source")


DF = "Use%  Size IUse%\n 40%  100G    3%\n"

MOUNT_TYPES = pytest.mark.parametrize("fstype,heading", [
    ("nfs4", "NFS"), ("xfs", "LOCAL"), ("ceph", "NETWORK")])


def _mounted(tmp_path, tools, fstype, df=DF):
    """One mount of fstype, a directory under tmp_path, and an environment with df faked."""
    mount = tmp_path / "share"
    mount.mkdir()
    mounts = tmp_path / "mounts"
    mounts.write_text("server:/share %s %s rw 0 0\n" % (mount, fstype))
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    _fake(fake, "dmesg", {})
    _fake(fake, "df", {"--output": df})
    return mount, child_env.environment({}, first=[fake], PATH=str(tools), HOME=str(tmp_path),
                                        FS_HEALTH_MOUNTS=str(mounts))


def _mount_check(tmp_path, tools, fstype, df=DF, seconds=10):
    """The storage check of one mount of fstype with df faked."""
    mount, env = _mounted(tmp_path, tools, fstype, df)
    return subprocess.run([BASH, str(HEALTH), "-f", str(mount), "-t", str(seconds), "--no-procs"],
                          capture_output=True, text=True, env=env, timeout=120)


@MOUNT_TYPES
@pytest.mark.parametrize("df", [DF, "Use%  Size IUse%\n 40%  100G     -\n"],
                         ids=["inodes-counted", "inodes-not-counted"])
def test_a_mount_whose_capacity_answers_is_healthy(tmp_path, lustre_tools, fstype, heading, df):
    done = _mount_check(tmp_path, lustre_tools, fstype, df=df)
    mount = tmp_path / "share"
    assert done.returncode == 0, done.stdout
    assert re.search(r"^%s %s  " % (heading, re.escape(str(mount))), done.stdout, re.M), done.stdout
    assert "%s 40%% full" % mount in done.stdout and "HEALTHY" in done.stdout, done.stdout


@MOUNT_TYPES
@pytest.mark.parametrize("df,said", [
    (1, "df exited 1"),
    (None, "df did not answer within 1s"),
    ("", "df gave no output"),
    ("Use%  Size IUse%\n", "df gave no usable answer"),
    ("Use%  Size IUse%\n 4x%  100G    3%\n", "df gave no usable answer"),
    ("Use%  Size IUse%\n  -     0G     -\n", "df gave no usable answer"),
    ("Use%  Size IUse%\n 40%  100G\n", "df gave no usable answer"),
    ("Use%  Size IUse%\n 40%  100G   3x%\n", "df gave no usable answer"),
], ids=["fails", "hangs", "says-nothing", "header-only", "use-not-a-number", "no-size",
        "inodes-missing", "inodes-not-a-number"])
def test_a_mount_whose_capacity_cannot_be_read_is_critical(tmp_path, lustre_tools, fstype,
                                                           heading, df, said):
    done = _mount_check(tmp_path, lustre_tools, fstype, df=df, seconds=1)
    _critical(done, "the capacity of %s could not be read: %s" % (tmp_path / "share", said))


STUCK = 60


def _stuck(directory: pathlib.Path, name: str, escaped: pathlib.Path | None = None) -> None:
    """name ignores SIGTERM for STUCK seconds, as a command in uninterruptible I/O does.

    Given escaped, it also starts a child outside its process group, which a kill of the group
    does not reach, to hold its output open as long; that child's pid is written to escaped.
    """
    lines = ["#!/bin/bash", 'trap "" TERM']
    if escaped is not None:
        lines += ["setsid sleep %d &" % STUCK, "echo $! > %s" % shlex.quote(str(escaped))]
    lines += ["sleep %d" % STUCK, ""]
    tool = directory / name
    tool.write_text("\n".join(lines))
    tool.chmod(0o755)


def _timed_check(tmp_path, mount, env) -> tuple:
    """The check of mount with -t 1, and the seconds it took.

    Its output goes through files, so nothing the check leaves running can hold this test.
    """
    out, err = tmp_path / "check.out", tmp_path / "check.err"
    began = time.monotonic()
    with open(out, "w") as stdout, open(err, "w") as stderr:
        try:
            done = subprocess.run([BASH, str(HEALTH), "-f", str(mount), "-t", "1", "--no-procs"],
                                  stdout=stdout, stderr=stderr, env=env, timeout=STUCK // 2)
        except subprocess.TimeoutExpired:
            pytest.fail("the check still ran after %ds with -t 1; it printed:\n%s"
                        % (STUCK // 2, out.read_text()))
    took = time.monotonic() - began
    return subprocess.CompletedProcess(done.args, done.returncode, out.read_text(),
                                       err.read_text()), took


def test_a_stat_that_ignores_sigterm_is_critical_within_its_timeout(tmp_path, lustre_tools):
    mount, env = _mounted(tmp_path, lustre_tools, "xfs")
    _stuck(tmp_path / "fake-bin", "stat")
    done, took = _timed_check(tmp_path, mount, env)
    _critical(done, "%s unresponsive - stat -f did not return within 1s" % mount)
    assert took < 15, "took %.0fs with -t 1" % took


def test_a_command_whose_output_outlives_sigkill_is_critical_within_its_timeout(tmp_path,
                                                                               lustre_tools):
    """What a command in uninterruptible I/O holds open must not keep the check waiting."""
    mount, env = _mounted(tmp_path, lustre_tools, "xfs")
    escaped = tmp_path / "escaped.pid"
    _stuck(tmp_path / "fake-bin", "df", escaped)
    try:
        done, took = _timed_check(tmp_path, mount, env)
        os.kill(int(escaped.read_text()), 0)
    finally:
        try:
            os.kill(int(escaped.read_text()), signal.SIGKILL)
        except (OSError, ValueError):
            pass
    _critical(done, "the capacity of %s could not be read: df did not answer within 1s" % mount)
    assert took < 15, "took %.0fs with -t 1" % took


def _selected(tmp_path, tools, *paths, root=True):
    """The storage check of paths named with -f, beside unrelated mounts, with stat, df and dmesg faked.

    The unrelated mounts are an NFS home, which is checked by default, and a local disk.
    """
    home = tmp_path / "home"
    (home / "me").mkdir(parents=True)
    share = tmp_path / "share"
    share.mkdir()
    lines = ["server:/home %s nfs4" % home, "server:/share %s nfs4" % share, "/dev/sdb1 /data xfs"]
    mounts = tmp_path / "mounts"
    mounts.write_text("".join("%s rw 0 0\n" % line
                              for line in (["/dev/sda1 / ext4"] if root else []) + lines))
    fake = tmp_path / "fake-bin"
    fake.mkdir()
    _fake(fake, "dmesg", {})
    _fake(fake, "df", {"--output": DF})
    _fake(fake, "stat", {"-f": "ext2/ext3\n"})
    env = child_env.environment({}, first=[fake], PATH=str(tools), HOME=str(home / "me"),
                                FS_HEALTH_MOUNTS=str(mounts))
    named = [word for path in paths for word in ("-f", path)]
    return subprocess.run([BASH, str(HEALTH), *named, "-t", "10", "--no-procs"],
                          capture_output=True, text=True, env=env, timeout=120)


@pytest.mark.parametrize("root", ["/", "//"])
def test_the_root_filesystem_can_be_checked_on_its_own(tmp_path, lustre_tools, root):
    done = _selected(tmp_path, lustre_tools, root)
    assert done.returncode == 0, done.stdout
    assert re.search(r"^LOCAL /  \(ext4, /dev/sda1\)$", done.stdout, re.M), done.stdout
    assert re.search(r"^\s+-\s+/ 40% full$", done.stdout, re.M), done.stdout
    assert not re.search(r"^(HOME|NFS|LOCAL /data) ", done.stdout, re.M), done.stdout
    assert "HEALTHY  - checked 0 lustre, 0 nfs/vast, 1 other" in done.stdout, done.stdout


def test_the_root_filesystem_named_but_not_mounted_matches_nothing(tmp_path, lustre_tools):
    done = _selected(tmp_path, lustre_tools, "/", root=False)
    assert done.returncode == 1, done.stdout
    assert "no filesystems matched - nothing mounted at: /" in done.stdout, done.stdout
    assert not re.search(r"^(HOME|NFS|LOCAL) ", done.stdout, re.M), done.stdout


@pytest.mark.parametrize("checked", ["/", "share"])
def test_a_named_path_that_is_not_mounted_is_critical_beside_one_that_is(tmp_path, lustre_tools,
                                                                        checked):
    elsewhere = tmp_path / "elsewhere"
    done = _selected(tmp_path, lustre_tools,
                     checked if checked == "/" else str(tmp_path / checked), str(elsewhere))
    _critical(done, "nothing is mounted at %s, so it was not checked" % elsewhere)
    heading = "LOCAL /  " if checked == "/" else "NFS %s  " % (tmp_path / checked)
    assert re.search(r"^%s" % re.escape(heading), done.stdout, re.M), done.stdout


@pytest.mark.parametrize("df", [1, ""], ids=["fails", "says-nothing"])
def test_the_gate_refuses_a_mount_whose_capacity_cannot_be_read(tmp_path, lustre_tools,
                                                                monkeypatch, df):
    mount, env = _mounted(tmp_path, lustre_tools, "nfs4", df)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    found = storage_health.snapshot([str(mount)], 60, script=str(HEALTH))
    assert found["storage_status"][str(mount)]["exit"] == 2, found
    healthy, reasons, _ = health_gate.judge(_health(**found),
                                            health_gate.HealthBounds(storage_paths=[str(mount)]))
    assert not healthy
    assert reasons[0].startswith("storage is unhealthy: %s: the capacity of %s could not be read"
                                 % (mount, mount)), reasons
