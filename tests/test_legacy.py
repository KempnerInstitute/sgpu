import os
import pathlib
import re

import pytest

from sgpu import _legacy

TABLES = {"SCOPE": _legacy.SCOPE, "SWEEP": _legacy.SWEEP, "VIEW": _legacy.VIEW}
SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "sgpu"


def test_an_old_name_alone_is_stale():
    assert _legacy.stale({"OLD": "NEW"}, {"OLD": "x"}) == [("OLD", "NEW")]


def test_the_new_name_beside_it_is_not_stale():
    assert _legacy.stale({"OLD": "NEW"}, {"OLD": "x", "NEW": "y"}) == []


def test_neither_set_is_not_stale():
    assert _legacy.stale({"OLD": "NEW"}, {}) == []


@pytest.mark.parametrize("env", [{"OLD": ""}, {"OLD": "", "NEW": ""}])
def test_an_empty_value_counts_as_unset(env):
    assert _legacy.stale({"OLD": "NEW"}, env) == []


def test_an_empty_new_name_does_not_mask_a_set_old_one():
    assert _legacy.stale({"OLD": "NEW"}, {"OLD": "x", "NEW": ""}) == [("OLD", "NEW")]


def test_the_message_names_both_spellings():
    text = _legacy.message("sgpu sweep", [("JOBSWEEP_MAX_KILLS", "SGPU_SWEEP_MAX_KILLS")])
    assert "JOBSWEEP_MAX_KILLS" in text and "SGPU_SWEEP_MAX_KILLS" in text


def test_the_message_says_it_is_refusing_rather_than_defaulting():
    text = _legacy.message("sgpu sweep", [("JOBSWEEP_NEVER_KILL", "SGPU_SWEEP_NEVER_KILL")])
    assert "Refusing to run" in text


@pytest.mark.parametrize("name", sorted(TABLES))
def test_every_mapping_points_at_a_variable_the_code_reads(name):
    shell_only = {"SGPU_ROOT", "SGPU_CMD"}
    read = set(re.findall(r'"(SGPU_[A-Z0-9_]+)"', _sources()))
    missing = sorted(v for v in TABLES[name].values() if v not in read | shell_only)
    assert not missing, "%s maps to names nothing reads: %s" % (name, missing)


@pytest.mark.parametrize("name", sorted(TABLES))
def test_no_mapping_is_its_own_key(name):
    for old, new in TABLES[name].items():
        assert old != new, "%s maps %s to itself" % (name, old)


@pytest.mark.parametrize("name", sorted(TABLES))
def test_every_old_name_carries_a_pre_consolidation_prefix(name):
    prefixes = ("JOBSCOPE_", "JOBSWEEP_", "GPUVIZ_")
    for old in TABLES[name]:
        assert old.startswith(prefixes), old


def test_the_tables_do_not_overlap():
    keys = [k for table in TABLES.values() for k in table]
    assert len(keys) == len(set(keys))


def _sources() -> str:
    return "\n".join(p.read_text() for p in SRC.rglob("*.py"))


CASES = [
    ("scope", "JOBSCOPE_CONFIG", "SGPU_SCOPE_CONFIG"),
    ("sweep", "JOBSWEEP_NEVER_KILL", "SGPU_SWEEP_NEVER_KILL"),
    ("view", "GPUVIZ_WINDOW", "SGPU_VIEW_WINDOW"),
]


@pytest.mark.parametrize("tool,old,new", CASES)
def test_each_cli_refuses_a_stale_name_with_exit_2(tool, old, new, monkeypatch, capsys):
    monkeypatch.setenv(old, "something")
    monkeypatch.delenv(new, raising=False)
    main = _main_for(tool)
    if tool == "scope":
        with pytest.raises(SystemExit) as caught:
            main(["running"])
        status = caught.value.code
    else:
        status = main(["preflight"])
    assert status == 2
    err = capsys.readouterr().err
    assert old in err and new in err


@pytest.mark.parametrize("tool,old,_new", CASES)
@pytest.mark.parametrize("flag", ["--help", "-V"])
def test_help_and_version_still_answer_on_a_stale_environment(tool, old, _new, flag,
                                                              monkeypatch, capsys):
    monkeypatch.setenv(old, "something")
    main = _main_for(tool)
    flag = "--version" if (tool == "scope" and flag == "-V") else flag
    try:
        status = main([flag])
    except SystemExit as exit_:
        status = exit_.code or 0
    assert status == 0
    assert "Refusing to run" not in capsys.readouterr().err


@pytest.mark.parametrize("tool,old,new", CASES)
def test_setting_both_names_is_allowed(tool, old, new, monkeypatch, capsys):
    monkeypatch.setenv(old, "old-value")
    monkeypatch.setenv(new, "new-value")
    main = _main_for(tool)
    try:
        status = main(["-V"] if tool != "scope" else ["--version"])
    except SystemExit as exit_:
        status = exit_.code or 0
    assert status == 0
    assert "Refusing to run" not in capsys.readouterr().err


def _main_for(tool):
    import importlib
    return importlib.import_module("sgpu.%s.cli" % tool).main


def test_a_stale_config_file_is_stale(tmp_path):
    old, new = tmp_path / "config.toml", tmp_path / "sweep.toml"
    old.write_text("")
    assert _legacy.stale_files([(str(old), str(new))]) == [(str(old), str(new))]


def test_a_migrated_site_is_not_nagged_about_a_leftover(tmp_path):
    old, new = tmp_path / "config.toml", tmp_path / "sweep.toml"
    old.write_text(""), new.write_text("")
    assert _legacy.stale_files([(str(old), str(new))]) == []


def test_no_old_file_is_not_stale(tmp_path):
    assert _legacy.stale_files([(str(tmp_path / "config.toml"),
                                str(tmp_path / "sweep.toml"))]) == []


def test_a_new_file_at_any_tier_clears_every_older_tier(tmp_path):
    (tmp_path / "config.toml").write_text("")
    (tmp_path / "xdg-sweep.toml").write_text("")
    pairs = [(str(tmp_path / "config.toml"), str(tmp_path / "sweep.toml")),
             (str(tmp_path / "xdg-config.toml"), str(tmp_path / "xdg-sweep.toml"))]
    assert _legacy.stale_files(pairs) == []


def test_sweep_refuses_a_stale_config_in_the_working_directory(tmp_path, monkeypatch,
                                                               capsys):
    from sgpu.sweep import cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SGPU_SWEEP_CONFIG", raising=False)
    (tmp_path / "config.toml").write_text('[sweep]\npartitions = ["gpu"]\n')
    assert cli.main(["preflight"]) == 2
    err = capsys.readouterr().err
    assert "config.toml" in err and "sweep.toml" in err


def test_naming_a_config_explicitly_suppresses_the_file_check(tmp_path, monkeypatch,
                                                              capsys):
    from sgpu.sweep import cli
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.toml").write_text("")
    named = tmp_path / "mine.toml"
    named.write_text("")
    monkeypatch.setenv("SGPU_SWEEP_CONFIG", str(named))
    assert cli.main(["-V"]) == 0
    assert "Refusing to run" not in capsys.readouterr().err


@pytest.mark.parametrize("flags", [["-c", "{}"], ["--config", "{}"], ["--config={}"], ["-c{}"]])
def test_a_config_named_with_any_spelling_of_the_flag_suppresses_the_file_check(
        tmp_path, monkeypatch, capsys, flags):
    monkeypatch.delenv("SGPU_SCOPE_CONFIG", raising=False)
    old = tmp_path / "config.toml"
    old.write_text("")

    def pairs():
        return [(str(old), str(tmp_path / "scope.local.toml"))]

    assert _legacy.refuse_stale("sgpu scope", "SCOPE", ["config"], pairs) == 2
    assert "Refusing to run" in capsys.readouterr().err
    named = ["config"] + [flag.format(tmp_path / "mine.toml") for flag in flags]
    assert _legacy.refuse_stale("sgpu scope", "SCOPE", named, pairs) == 0
    assert "Refusing to run" not in capsys.readouterr().err


def _tier(path, root, user_base):
    text = str(path)
    if not os.path.isabs(text):
        return "cwd"
    if text.startswith(str(user_base)):
        return "user"
    if text.startswith(str(root)):
        return "repo"
    return "other"


@pytest.mark.parametrize("tool", ["scope", "sweep", "view"])
def test_every_legacy_tier_is_paired_with_the_same_tier(tool, monkeypatch):
    import importlib
    root = "/checkout"
    user_base = "/xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", user_base)
    mod = importlib.import_module(
        "sgpu.scope.config" if tool == "scope" else "sgpu.%s.settings" % tool)
    if tool == "scope":
        monkeypatch.setattr(mod, "_repo_root", lambda: pathlib.Path(root))
    else:
        monkeypatch.setattr(mod, "repo_root", lambda: root)

    pairs = mod.legacy_config_pairs()
    current = {str(p) for p in mod.config_search_paths()}
    assert pairs, "%s declares no legacy tiers" % tool
    for old_path, new_path in pairs:
        assert str(new_path) in current, (
            "%s: %s points at %s, which this loader never reads"
            % (tool, old_path, new_path))
        assert _tier(old_path, root, user_base) == _tier(new_path, root, user_base), (
            "%s: %s (%s tier) is paired with %s (%s tier)"
            % (tool, old_path, _tier(old_path, root, user_base),
               new_path, _tier(new_path, root, user_base)))
        assert str(old_path) != str(new_path), tool


