import grp
import pwd
import subprocess

import pytest

from sgpu.sweep import cli, kill_jobs, operator_gate
from sgpu.sweep.settings import ConfigError

_REAL_ADMIN_LEVEL = operator_gate.admin_level
_REAL_SACCTMGR = operator_gate._sacctmgr


@pytest.fixture
def slurm_says(monkeypatch):
    def install(stdout=None, raises=None):
        def fake(user, timeout=5.0):
            if raises is not None:
                raise raises
            return stdout
        monkeypatch.setattr(operator_gate, "admin_level", _REAL_ADMIN_LEVEL)
        monkeypatch.setattr(operator_gate, "_sacctmgr", fake)
    return install


@pytest.fixture
def sacctmgr_exits(monkeypatch):
    """The real sacctmgr adapter, with subprocess.run giving the answer sacctmgr would give."""
    def install(returncode, stdout, stderr=""):
        asked = []

        def run(argv, **kwargs):
            assert argv[0] == "sacctmgr", "only sacctmgr may run here, not %r" % (argv,)
            asked.append(list(argv))
            return subprocess.CompletedProcess(argv, returncode, stdout, stderr)

        monkeypatch.setattr(operator_gate, "admin_level", _REAL_ADMIN_LEVEL)
        monkeypatch.setattr(operator_gate, "_sacctmgr", _REAL_SACCTMGR)
        monkeypatch.setattr(operator_gate.subprocess, "run", run)
        return asked
    return install


@pytest.fixture
def not_root(monkeypatch):
    monkeypatch.setattr(operator_gate.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(operator_gate, "whoami", lambda: "alice")


@pytest.mark.usefixtures("not_root")
@pytest.mark.parametrize("level", ["Administrator", "Operator"])
def test_a_slurm_operator_may_run_the_acting_steps(slurm_says, level):
    slurm_says("alice|%s\n" % level)
    verdict = operator_gate.is_operator(table={})
    assert verdict.ok
    assert level in verdict.how


@pytest.mark.usefixtures("not_root")
def test_an_ordinary_user_is_refused(slurm_says):
    slurm_says("alice|None\n")
    verdict = operator_gate.is_operator(table={})
    assert not verdict.ok
    assert verdict.level == "None"
    assert not verdict.problem, "Slurm answered, so this is not a could-not-tell"


@pytest.mark.usefixtures("not_root")
def test_an_account_slurm_has_never_heard_of_is_refused(slurm_says):
    slurm_says("")
    verdict = operator_gate.is_operator(table={})
    assert not verdict.ok
    assert verdict.level == "None" and not verdict.problem


@pytest.mark.usefixtures("not_root")
def test_another_users_row_is_not_read_as_your_own(slurm_says):
    slurm_says("aaron|Administrator\nalice|None\n")
    assert not operator_gate.is_operator(table={}).ok


@pytest.mark.usefixtures("not_root")
def test_a_level_slurm_invents_later_is_refused_rather_than_matched(slurm_says):
    slurm_says("alice|Superuser\n")
    verdict = operator_gate.is_operator(table={})
    assert not verdict.ok and verdict.level == "Superuser"


@pytest.mark.usefixtures("not_root")
@pytest.mark.parametrize("raises, expected", [
    (FileNotFoundError(), "not on PATH"),
    (subprocess.TimeoutExpired("sacctmgr", 5.0), "did not answer"),
    (subprocess.CalledProcessError(1, "sacctmgr", "", "slurmdbd is down"), "slurmdbd is down"),
    (OSError("permission denied"), "could not be run"),
])
def test_a_check_that_could_not_run_refuses_and_says_so(slurm_says, raises, expected):
    slurm_says(raises=raises)
    verdict = operator_gate.is_operator(table={})
    assert not verdict.ok
    assert expected in verdict.problem
    assert not verdict.level, "no level was learned, so none should be claimed"
    assert "could not be determined" in operator_gate.refusal(verdict, "kill-jobs")


@pytest.mark.usefixtures("not_root")
@pytest.mark.parametrize("stderr, problem", [
    ("sacctmgr: error: Problem talking to the database\n",
     "sacctmgr failed: sacctmgr: error: Problem talking to the database"),
    ("", "sacctmgr failed: exit 1"),
], ids=["says-why", "silent"])
def test_a_failed_sacctmgr_is_not_read_however_privileged_its_output_looks(
        sacctmgr_exits, stderr, problem):
    asked = sacctmgr_exits(1, "alice|Administrator\n", stderr)
    verdict = operator_gate.is_operator(table={})
    assert asked == [["sacctmgr", "-nP", "show", "user", "alice", "format=User,AdminLevel"]]
    assert not verdict.ok and not verdict.level
    assert verdict.problem == problem


@pytest.mark.usefixtures("not_root", "cancels_jobs")
@pytest.mark.parametrize("extra", [[], ["--execute"]], ids=["dry", "execute"])
def test_a_failed_sacctmgr_stops_kill_jobs_before_it_does_anything(
        sacctmgr_exits, tmp_path, monkeypatch, capsys, extra):
    def untouchable():
        raise AssertionError("kill-jobs reached Slurm after a failed operator check")

    sacctmgr_exits(1, "alice|Administrator\n", "slurmdbd is down")
    monkeypatch.setattr(kill_jobs, "Scheduler", untouchable)
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path / "base"))
    artifact = tmp_path / "idle_gpu.jsonl.last"
    artifact.write_text('{"jobid": "1", "partition": "gpu", "user": "alice", '
                        '"qualified": true, "run_id": "R1", "start_s": 1790000000}\n')
    out = tmp_path / "actions"
    argv = ["kill-jobs", str(artifact), "--out", str(out)] + extra
    assert cli.invoke(argv) == operator_gate.NOT_OPERATOR
    err = capsys.readouterr().err
    assert "could not be determined" in err and "slurmdbd is down" in err
    assert not out.exists() and not (tmp_path / "base").exists()


@pytest.mark.usefixtures("not_root")
def test_the_two_refusals_do_not_share_wording(slurm_says):
    slurm_says("alice|None\n")
    definite = operator_gate.refusal(operator_gate.is_operator(table={}), "run")
    slurm_says(raises=FileNotFoundError())
    unknown = operator_gate.refusal(operator_gate.is_operator(table={}), "run")
    assert "you are not a Slurm operator" in definite
    assert "you are not a Slurm operator" not in unknown
    assert "could not be determined" in unknown


@pytest.mark.usefixtures("not_root")
def test_a_named_user_may_run_it_without_slurm_saying_so(slurm_says):
    slurm_says("alice|None\n")
    verdict = operator_gate.is_operator(table={"operator": {"users": ["alice"]}})
    assert verdict.ok and verdict.how == "[operator] users"


@pytest.mark.usefixtures("not_root")
def test_a_named_group_may_run_it(slurm_says, monkeypatch):
    slurm_says("alice|None\n")
    monkeypatch.setattr(operator_gate, "_unix_groups", lambda user: {"staff", "ops"})
    verdict = operator_gate.is_operator(table={"operator": {"groups": ["ops"]}})
    assert verdict.ok and "ops" in verdict.how


@pytest.mark.usefixtures("not_root")
def test_the_allowlist_admits_nobody_it_does_not_name(slurm_says, monkeypatch):
    slurm_says("alice|None\n")
    monkeypatch.setattr(operator_gate, "_unix_groups", lambda user: {"staff"})
    table = {"operator": {"users": ["bob"], "groups": ["ops"]}}
    assert not operator_gate.is_operator(table=table).ok


OPS = {"operator": {"groups": ["ops"]}}


@pytest.fixture
def accounts(monkeypatch):
    """The account and group databases the real resolver reads, and nothing above them:
    pwd.getpwnam knows each user of ``primary`` (name -> primary gid), os.getgrouplist gives
    the gid it is passed and the user's ``supplementary`` gids, and grp.getgrgid names each gid
    of ``names``. Every lookup is recorded with what it was passed."""
    def install(primary, supplementary, names):
        seen = []

        def getpwnam(name):
            seen.append(("getpwnam", name))
            if name not in primary:
                raise KeyError("getpwnam(): name not found: %r" % name)
            return pwd.struct_passwd((name, "x", 4242, primary[name], "", "/home", "/bin/sh"))

        def getgrouplist(name, gid):
            seen.append(("getgrouplist", name, gid))
            return [gid] + [one for one in supplementary.get(name, []) if one != gid]

        def getgrgid(gid):
            seen.append(("getgrgid", gid))
            if gid not in names:
                raise KeyError("getgrgid(): gid not found: %d" % gid)
            return grp.struct_group((names[gid], "x", gid, []))

        monkeypatch.setattr(operator_gate.pwd, "getpwnam", getpwnam)
        monkeypatch.setattr(operator_gate.os, "getgrouplist", getgrouplist)
        monkeypatch.setattr(operator_gate.grp, "getgrgid", getgrgid)
        return seen
    return install


@pytest.mark.usefixtures("not_root")
@pytest.mark.parametrize("primary,supplementary", [(600, [100]), (100, [600])],
                         ids=["primary", "supplementary"])
def test_the_real_resolver_admits_a_member_of_a_named_group(slurm_says, accounts, primary,
                                                            supplementary):
    slurm_says("alice|None\n")
    seen = accounts({"alice": primary}, {"alice": supplementary}, {100: "users", 600: "ops"})
    verdict = operator_gate.is_operator(table=OPS)
    assert verdict.ok and verdict.how == "[operator] groups: ops"
    assert seen[:2] == [("getpwnam", "alice"), ("getgrouplist", "alice", primary)]
    assert sorted(call[1] for call in seen[2:]) == [100, 600]


@pytest.mark.usefixtures("not_root")
def test_the_real_resolver_admits_nobody_whose_groups_the_allowlist_does_not_name(
        slurm_says, accounts):
    slurm_says("alice|None\n")
    accounts({"alice": 100}, {"alice": [700]}, {100: "users", 700: "staff", 600: "ops"})
    verdict = operator_gate.is_operator(table=OPS)
    assert not verdict.ok and verdict.level == "None" and not verdict.how


@pytest.mark.usefixtures("not_root")
def test_an_account_the_password_database_does_not_know_is_in_no_group(slurm_says, accounts):
    slurm_says("alice|None\n")
    seen = accounts({"bob": 600}, {"alice": [600]}, {600: "ops"})
    assert not operator_gate.is_operator(table=OPS).ok
    assert seen == [("getpwnam", "alice")]


@pytest.mark.usefixtures("not_root")
@pytest.mark.parametrize("primary,supplementary,groups,admitted", [
    (999, [600], ["ops"], True),
    (100, [999, 600], ["ops"], True),
    (100, [999], ["ops"], False),
    (100, [999], ["999"], False),
], ids=["primary-unnamed", "supplementary-unnamed", "only-unnamed", "unnamed-listed-by-number"])
def test_a_group_id_with_no_name_is_skipped_and_never_matches(slurm_says, accounts, primary,
                                                              supplementary, groups, admitted):
    slurm_says("alice|None\n")
    seen = accounts({"alice": primary}, {"alice": supplementary}, {100: "users", 600: "ops"})
    verdict = operator_gate.is_operator(table={"operator": {"groups": groups}})
    assert verdict.ok == admitted
    assert ("getgrgid", 999) in seen


@pytest.mark.usefixtures("not_root")
def test_the_real_resolver_looks_up_the_account_the_process_runs_as(slurm_says, accounts,
                                                                   monkeypatch):
    monkeypatch.setenv("USER", "bob")
    monkeypatch.setenv("LOGNAME", "bob")
    slurm_says("alice|None\n")
    seen = accounts({"alice": 100, "bob": 600}, {"alice": [700], "bob": [600]},
                    {100: "users", 600: "ops", 700: "staff"})
    assert not operator_gate.is_operator(table=OPS).ok
    assert seen == [("getpwnam", "alice"), ("getgrouplist", "alice", 100),
                    ("getgrgid", 100), ("getgrgid", 700)]


@pytest.mark.usefixtures("not_root")
def test_load_actions_refused_through_the_real_resolver_loads_and_writes_nothing(
        slurm_says, accounts, tmp_path, monkeypatch, capsys):
    import json

    from sgpu.sweep import decision, settings
    config = tmp_path / "sweep.toml"
    config.write_text('[operator]\ngroups = ["ops"]\n')
    monkeypatch.setenv(settings.CONFIG_ENV, str(config))
    settings._CONFIG_CACHE.clear()
    base = tmp_path / "base"
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(base))
    planned = decision.for_job({"jobid": "1", "user": "alice", "partition": "gpu",
                                "run_id": "R1"}, decision.KILL, "planned", "",
                               "2026-09-01T00:00:00Z", outcome="selected")
    journal = tmp_path / "kills_gpu_R1.jsonl"
    journal.write_text(json.dumps(planned.to_dict()) + "\n")
    store = tmp_path / "idle.sqlite3"
    argv = ["load-actions", str(journal), "--db", str(store)]
    slurm_says("alice|None\n")

    accounts({"alice": 100}, {"alice": [700]}, {100: "users", 700: "staff"})
    assert cli.invoke(argv) == operator_gate.NOT_OPERATOR
    err = capsys.readouterr().err
    assert "load-actions is an operator-only command" in err and "nothing was run." in err
    assert sorted(path.name for path in tmp_path.iterdir()) == ["kills_gpu_R1.jsonl",
                                                                "sweep.toml"]

    accounts({"alice": 100}, {"alice": [700]}, {100: "users", 700: "ops"})
    assert cli.invoke(argv) == 0
    assert not journal.exists() and store.exists()


@pytest.mark.usefixtures("not_root")
def test_a_mistyped_operator_key_is_refused_naming_the_valid_ones(slurm_says):
    slurm_says("alice|None\n")
    with pytest.raises(ConfigError) as caught:
        operator_gate.is_operator(table={"operator": {"group": ["ops"]}})
    assert "group" in str(caught.value) and "groups" in str(caught.value)


@pytest.mark.usefixtures("not_root")
def test_a_slurm_operator_is_admitted_before_the_config_is_read(slurm_says):
    slurm_says("alice|Administrator\n")
    verdict = operator_gate.is_operator(table={"operator": {"nonsense": 1}})
    assert verdict.ok


def test_root_may_run_it_with_no_slurm_and_no_config(slurm_says, monkeypatch):
    slurm_says(raises=FileNotFoundError())
    monkeypatch.setattr(operator_gate.os, "geteuid", lambda: 0)
    monkeypatch.setattr(operator_gate, "whoami", lambda: "root")
    assert operator_gate.is_operator(table={}).ok


@pytest.mark.usefixtures("not_root")
def test_no_environment_variable_grants_operator_status(slurm_says, monkeypatch):
    slurm_says("alice|None\n")
    for name in ("SGPU_SWEEP_OPERATOR", "SGPU_SWEEP_OPERATORS", "SGPU_SWEEP_ADMIN",
                 "SGPU_OPERATOR", "SWEEP_OPERATOR"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("SGPU_SWEEP_OPERATOR", "execute")
    assert not operator_gate.is_operator(table={}).ok


def test_user_in_the_environment_cannot_impersonate_an_operator(slurm_says, monkeypatch):
    monkeypatch.setenv("USER", "root")
    monkeypatch.setattr(operator_gate.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(operator_gate.pwd, "getpwuid",
                        lambda _uid: type("P", (), {"pw_name": "alice"})())
    assert operator_gate.whoami() == "alice"


def _refuse_all(monkeypatch):
    monkeypatch.setattr(operator_gate, "admin_level", lambda user, timeout=5.0: ("None", ""))
    monkeypatch.setattr(operator_gate, "whoami", lambda: "alice")
    monkeypatch.setattr(operator_gate.os, "geteuid", lambda: 1000)


@pytest.mark.parametrize("argv", [
    ["run", "--sweep"],
    ["run", "--kill", "execute"],
    ["sweep", "--partition", "kempner_h100"],
    ["kill-jobs", "art.jsonl.last", "--out", "actions"],
    ["email-users", "--execute"],
    ["load-jobs", "art.jsonl.last"],
    ["health-gate", "health.json"],
    ["load-actions", "actions.jsonl"],
    ["group-users", "kills.jsonl", "--out", "groups"],
    ["recipients", "build", "roster.csv"],
])
@pytest.mark.usefixtures("cancels_jobs")
def test_every_acting_command_refuses_with_its_own_exit_code(monkeypatch, capsys, argv):
    _refuse_all(monkeypatch)
    assert cli.invoke(argv) == operator_gate.NOT_OPERATOR
    err = capsys.readouterr().err
    assert "operator-only" in err and "nothing was run." in err


def test_the_refusal_names_the_command_as_it_was_typed(monkeypatch, capsys):
    _refuse_all(monkeypatch)
    assert cli.invoke(["kill-jobs", "art.jsonl.last", "--out", "actions"]) == (
        operator_gate.NOT_OPERATOR)
    assert "kill-jobs is an operator-only" in capsys.readouterr().err
    assert cli.invoke(["recipients", "build", "roster.csv"]) == operator_gate.NOT_OPERATOR
    assert "recipients build is an operator-only" in capsys.readouterr().err


def test_the_exit_code_is_not_the_one_a_typo_gets(monkeypatch):
    _refuse_all(monkeypatch)
    assert operator_gate.NOT_OPERATOR == 77
    assert cli.invoke(["kill-jobs", "art.jsonl.last", "--out", "x"]) == 77
    assert cli.invoke(["kill-jobs"]) == 2, "a missing argument is still a usage error"


@pytest.mark.parametrize("argv", [
    ["query", "offenders"],
    ["config", "show"],
    ["recipients", "check"],
])
def test_the_read_only_commands_stay_open(monkeypatch, argv, tmp_path):
    _refuse_all(monkeypatch)
    monkeypatch.setenv("SGPU_SWEEP_BASE", str(tmp_path))
    assert cli.invoke(argv) != operator_gate.NOT_OPERATOR


@pytest.mark.parametrize("argv", [
    ["--help"],
    ["kill-jobs", "--help"],
    ["run", "--help"],
    ["recipients", "build", "--help"],
])
def test_help_is_answered_for_everybody(monkeypatch, argv):
    _refuse_all(monkeypatch)
    assert cli.invoke(argv) == 0


@pytest.mark.usefixtures("cancels_jobs")
def test_an_armed_round_is_refused_before_it_can_reach_scancel(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("a refused round reached off this host: %r" % (args,))

    for name in ("run", "Popen", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, forbidden)
    import smtplib
    import urllib.request
    monkeypatch.setattr(smtplib, "SMTP", forbidden)
    monkeypatch.setattr(smtplib, "SMTP_SSL", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)

    _refuse_all(monkeypatch)
    assert cli.invoke(["run", "--sweep", "--kill", "execute"]) == operator_gate.NOT_OPERATOR
    assert "operator-only" in capsys.readouterr().err


def test_no_line_of_the_refusal_is_wider_than_a_terminal():
    for problem in ("", "sacctmgr is not on PATH"):
        verdict = operator_gate.Verdict(False, "alice", level="None", problem=problem)
        for line in operator_gate.refusal(verdict, "kill-jobs").splitlines():
            assert len(line) <= cli.WIDTH, "%d chars: %r" % (len(line), line)


def test_the_refusal_says_what_would_admit_you_and_what_is_still_open():
    verdict = operator_gate.Verdict(False, "alice", level="None")
    printed = operator_gate.refusal(verdict, "kill-jobs")
    assert "alice" in printed
    for level in operator_gate.LEVELS:
        assert level in printed
    assert "[operator] users / groups" in printed
    for command, _ in operator_gate.OPEN_COMMANDS:
        assert command in printed


def test_preflight_reports_operator_status_without_gating_on_it(monkeypatch):
    monkeypatch.setattr(operator_gate.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(operator_gate, "whoami", lambda: "alice")

    monkeypatch.setattr(operator_gate, "admin_level", lambda u, timeout=5.0: ("Operator", ""))
    assert "yes" in operator_gate.describe()

    monkeypatch.setattr(operator_gate, "admin_level", lambda u, timeout=5.0: ("None", ""))
    assert "no" in operator_gate.describe() and "will refuse" in operator_gate.describe()

    monkeypatch.setattr(operator_gate, "admin_level", lambda u, timeout=5.0: ("", "no sacctmgr"))
    assert "unknown" in operator_gate.describe()


def test_the_operator_list_comes_from_the_config_the_command_names(tmp_path, monkeypatch):
    from sgpu.sweep import cli, settings

    named = tmp_path / "named.toml"
    named.write_text("[operator]\nusers = [\"alice\"]\n")
    discovered = tmp_path / "discovered.toml"
    discovered.write_text("[operator]\nusers = []\n")
    monkeypatch.setenv(settings.CONFIG_ENV, str(discovered))
    settings._CONFIG_CACHE.clear()
    monkeypatch.setattr(operator_gate, "admin_level", lambda user, timeout=5.0: ("None", ""))
    monkeypatch.setattr(operator_gate.os, "geteuid", lambda: 4242)
    monkeypatch.setattr(operator_gate, "whoami", lambda: "alice")
    ran = []
    assert cli.operator_only(lambda **kw: ran.append(kw) or 0)(config=str(named)) == 0
    assert ran == [{"config": str(named)}]
    with pytest.raises(operator_gate.NotOperator):
        cli.operator_only(lambda **kw: 0)(config=str(discovered))
