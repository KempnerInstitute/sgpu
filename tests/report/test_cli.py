import pytest

from sgpu.report import cli, settings
from sgpu.scope.errors import ScopeError


def _sel(argv):
    return cli._selection(cli._parser().parse_args(argv))[0]


def _note(argv):
    return cli._selection(cli._parser().parse_args(argv))[1]


def test_the_defaults_are_the_page_that_was_asked_for():
    got = _sel(["-j", "1"])
    assert (got.data, got.show, got.all_metrics, got.ts) == ("full", "both", False, None)


def test_the_three_axes_are_independent():
    got = _sel(["-j", "1", "--data", "series", "--show", "plot", "--all-metrics"])
    assert (got.data, got.show, got.all_metrics) == ("series", "plot", True)
    got = _sel(["-j", "1", "--data", "averaged", "--show", "table"])
    assert (got.data, got.show, got.all_metrics) == ("averaged", "table", False)


@pytest.mark.parametrize("axis,value", [("--data", "everything"), ("--show", "chart")])
def test_an_unknown_axis_value_is_refused_with_the_choices(axis, value):
    with pytest.raises(ScopeError) as caught:
        _sel(["-j", "1", axis, value])
    assert value in str(caught.value)


def test_the_selection_flags_are_spelled_as_scope_spells_them():
    opts = {o for action in cli._parser()._actions for o in action.option_strings}
    for flag in ("-j", "-u", "-p", "-A", "-D", "-N", "-S", "-E", "-t",
                 "--all-metrics", "--min-elapsed", "--no-store", "--requery-empty"):
        assert flag in opts, flag


def test_the_mode_is_a_subcommand_as_it_is_in_scope_and_view():
    assert _sel(["running", "-j", "1"]).mode == "running"
    assert _sel(["finished", "-p", "kempner"]).mode == "finished"


def test_a_window_flag_implies_finished():
    for argv in (["-D", "2"], ["-N", "5"], ["-S", "2026-09-01"], ["-t", "failed"]):
        assert _sel(argv + ["-a"]).mode == "finished", argv


def test_a_named_mode_wins_over_that_implication():
    got = _sel(["running", "-j", "1", "-D", "2"])
    assert got.mode == "running" and got.explicit_mode is True


def test_a_bare_jobid_leaves_the_mode_inferred():
    assert _sel(["-j", "1"]).explicit_mode is False


def test_a_window_selection_defaults_the_user_rather_than_passing_None():
    got = _sel(["finished", "-D", "1"])
    assert got.user, "no user was resolved for a window selection"
    assert _sel(["finished", "-D", "1", "-a"]).all_users is True
    assert _sel(["-j", "1"]).user is None, "a job id needs no user filter"


def test_a_series_is_refused_for_anything_but_one_job():
    for data in settings.SERIES_DATA:
        for argv in (["finished", "-p", "kempner_h100", "-a", "-D", "1"],
                     ["-j", "1", "-j", "2"]):
            with pytest.raises(ScopeError) as caught:
                _sel(argv + ["--data", data])
            message = str(caught.value)
            assert "--data averaged" in message, message
            assert "-j" in message, message


def test_one_job_gets_its_series():
    for data in settings.SERIES_DATA:
        assert _sel(["-j", "1", "--data", data]).data == data


def test_the_averaged_half_is_never_restricted():
    assert _sel(["finished", "-p", "kempner_h100", "-a", "-D", "1",
                 "--data", "averaged"]).data == "averaged"


def test_an_unset_data_narrows_rather_than_refusing_and_says_so():
    argv = ["finished", "-p", "kempner_h100", "-a", "-D", "1"]
    assert _sel(argv).data == "averaged"
    note = _note(argv)
    assert "averaged half only" in note and "-j" in note, note
    assert _sel(["-j", "1"]).data == "full"
    assert _note(["-j", "1"]) == ""


def test_the_grid_is_on_by_default_and_can_be_turned_off():
    assert _sel(["-j", "1"]).grid is True
    assert _sel(["-j", "1", "--grid"]).grid is True
    assert _sel(["-j", "1", "--no-grid"]).grid is False


def test_the_cap_flag_is_gone_rather_than_kept_as_a_noop():
    opts = {o for action in cli._parser()._actions for o in action.option_strings}
    assert "--max-plot-jobs" not in opts


def test_the_ts_grammar_reaches_the_selection_unparsed():
    assert _sel(["-j", "1", "--ts", "30m:90m"]).ts == "30m:90m"


def test_the_help_shows_the_axes_and_their_defaults():
    text = cli._parser().format_help()
    for phrase in ("--data", "--show", "--all-metrics", "default both", "ONE job"):
        assert phrase in text, phrase


def _help_of(flag):
    action = next(a for a in cli._parser()._actions if flag in a.option_strings)
    return " ".join(action.help.split())


def test_the_state_help_lists_every_ending_and_the_default():
    from sgpu.scope import config, slurm
    said = _help_of("--state")
    for name in list(slurm.STATE_GROUPS) + ["all"]:
        assert name in said, name
    assert "default: [defaults] state of scope.toml, which is %s" % config.DEFAULT_STATE in said


def test_the_elapsed_help_gives_the_syntax_the_default_and_the_exemption():
    from sgpu.scope import config
    said = _help_of("--min-elapsed")
    assert "a whole number and a unit (s, m, h or d)" in said and "0s keeps every run" in said
    assert "default: %s;" % config.DEFAULT_MIN_ELAPSED in said
    assert "Job ids named with -j are exempt" in said


def test_the_elapsed_default_is_the_built_in_floor_as_the_help_says(tmp_path):
    from sgpu.report import collect
    from sgpu.scope import config
    path = tmp_path / "scope.toml"
    path.write_text('[defaults]\nmin_elapsed = "5m"\n')
    request = collect._request(_sel(["finished", "-u", "alice"]), config.load_config(str(path)))
    assert request.min_elapsed == config.parse_duration(config.DEFAULT_MIN_ELAPSED)


def test_one_job_is_written_to_a_file_named_after_it():
    assert _sel(["-j", "12345"]).out == "12345.html"
    assert _sel(["-j", "12345_7"]).out == "12345_7.html"


def test_several_jobs_name_the_file_after_all_of_them():
    assert _sel(["-j", "1", "-j", "2", "--data", "averaged"]).out == "1_2.html"


def test_a_selection_without_a_jobid_is_named_after_what_it_selects():
    got = _sel(["finished", "-p", "kempner_h100", "-u", "alice", "-D", "1"])
    assert got.out == "kempner_h100_alice_finished.html"


def test_a_named_file_wins_and_a_dash_is_stdout():
    assert _sel(["-j", "1", "-o", "run.html"]).out == "run.html"
    assert _sel(["-j", "1", "-o", "-"]).out is None
