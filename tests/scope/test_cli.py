import argparse
import dataclasses
import re
import sys
import types

import pytest

from sgpu import _csvtable
from sgpu.scope import cli, config, dcgm, job_eff, limits, slurm
from sgpu.scope import select as select_mod
from sgpu.scope.cli import build_request, default_mode, main, resolve_argv
from sgpu.scope.config import parse_duration
from sgpu.scope.errors import ScopeError
from sgpu.scope.select import FINISHED, JOBIDS, RUNNING
from tests import child_env
from tests.digits import spelled
from tests.extras import needs_plotext


def test_bare_invocation_is_running():
    assert resolve_argv([]) == [RUNNING]


def test_a_window_flag_selects_finished():
    assert resolve_argv(["-D", "3"]) == [FINISHED, "-D", "3"]
    assert resolve_argv(["-N", "20"]) == [FINISHED, "-N", "20"]
    assert resolve_argv(["-S", "2026-07-15"]) == [FINISHED, "-S", "2026-07-15"]
    assert resolve_argv(["-t", "failed"]) == [FINISHED, "-t", "failed"]
    assert resolve_argv(["--days=3"]) == [FINISHED, "--days=3"]


def test_option_values_are_not_mistaken_for_jobids():
    assert default_mode(["-p", "kempner_eng", "--min-elapsed", "0s"]) == RUNNING
    assert resolve_argv(["-a", "-p", "kempner_eng"]) == [RUNNING, "-a", "-p", "kempner_eng"]


def test_explicit_mode_words_pass_through():
    assert resolve_argv(["running", "--per-gpu"]) == [RUNNING, "--per-gpu"]
    assert resolve_argv(["finished", "-D", "3"]) == [FINISHED, "-D", "3"]


def test_utilities_and_help_pass_through():
    for argv in (["plot"], ["describe", "--metrics"], ["config"], ["-h"], ["--version"]):
        assert resolve_argv(list(argv)) == argv


def test_a_jobid_needs_no_mode_word():
    assert resolve_argv(["35244230"]) == [RUNNING, "35244230"]
    assert _request(jobids=["35244230"]).mode == JOBIDS


def test_doctor_was_renamed_to_probe(capsys):
    with pytest.raises(SystemExit):
        main(["doctor"])
    err = capsys.readouterr().err
    assert "renamed" in err and "'probe'" in err


@pytest.mark.parametrize("flag", sorted(cli.RETIRED_FLAGS))
def test_every_retired_flag_names_its_replacement(flag, capsys):
    for argv in ([flag], ["probe", flag]):
        capsys.readouterr()
        try:
            main(argv)
        except SystemExit:
            pass
        if "no longer a flag" in capsys.readouterr().err:
            break
    else:
        raise AssertionError("%s is in RETIRED_FLAGS with no action to back it" % flag)


def test_an_old_subcommand_is_now_an_ordinary_word():
    for old in ("summary", "detail", "dcgm", "live"):
        argv = resolve_argv([old])
        assert argv[0] in (RUNNING, FINISHED)
        assert old in argv[1:]


def _args(**kw):
    base = {"user": "alice"}
    base.update(kw)
    return cli.ReportOptions(**base)


def _request(**kw):
    return build_request(_args(**kw))


def test_finished_defaults_to_one_day():
    assert _request(mode=FINISHED).days == 1


def test_running_needs_no_window():
    request = _request(mode=RUNNING)
    assert request.days is None and request.running


def test_explicit_jobids_take_no_default_window():
    assert _request(jobids=["1"]).days is None


@pytest.mark.parametrize("flag,kw", [
    ("-D/--days", {"days": 3}), ("-N/--lastn", {"lastn": 5}),
    ("-S/--starttime", {"starttime": "2026-07-15"}), ("-E/--endtime", {"endtime": "2026-07-16"}),
])
def test_window_flags_are_rejected_for_running(flag, kw):
    with pytest.raises(ScopeError) as exc:
        _request(mode=RUNNING, **kw)
    assert flag in str(exc.value) and "finished" in str(exc.value)


def test_state_is_rejected_for_running():
    with pytest.raises(ScopeError) as exc:
        _request(mode=RUNNING, state="failed")
    assert "-t/--state" in str(exc.value)


def test_the_running_request_averages_by_default():
    assert _request(mode=RUNNING).average is True


def test_runtime_avg_says_the_default_out_loud_and_instant_declines_it():
    assert _request(mode=RUNNING, runtime_avg=True).average is True
    assert _request(mode=RUNNING, instant=True).average is False


def test_the_default_average_reaches_an_explicit_jobid_too():
    assert _request(jobids=["36978909"]).average is True


def test_days_must_be_positive():
    with pytest.raises(ScopeError):
        _request(mode=FINISHED, days=0)


def test_days_conflicts_with_lastn_and_window():
    with pytest.raises(ScopeError):
        _request(mode=FINISHED, days=3, lastn=5)
    with pytest.raises(ScopeError):
        _request(mode=FINISHED, days=3, starttime="2026-01-01")


@pytest.mark.parametrize("lastn", [0, -1])
def test_lastn_must_be_positive(lastn):
    with pytest.raises(ScopeError, match="^-N/--lastn must be a positive integer$"):
        _request(mode=FINISHED, lastn=lastn)


def test_all_users_conflicts_with_user():
    with pytest.raises(ScopeError):
        _request(all_users=True, user="alice")


def test_all_users_clears_the_user():
    request = _request(all_users=True, user=None)
    assert request.all_users and request.user is None


def test_bad_min_elapsed_is_rejected():
    with pytest.raises(ScopeError):
        _request(min_elapsed="1 hour")


def test_jobids_warn_about_ignored_filters(capsys):
    request = _request(jobids=["1"], days=3, partition="kempner")
    err = capsys.readouterr().err
    assert "explicit JOBIDs" in err and "-D/--days" in err and "-p/--partition" in err
    assert request.mode == JOBIDS


def test_partition_survives_in_both_modes():
    assert _request(mode=RUNNING, partition="kempner").partition == "kempner"
    assert _request(mode=FINISHED, partition="kempner").partition == "kempner"


def test_account_survives_in_both_modes():
    assert _request(mode=RUNNING, account="kempner_lab").account == "kempner_lab"
    assert _request(mode=FINISHED, account="kempner_lab").account == "kempner_lab"


def test_per_gpu_is_the_only_spelling():
    assert cli.parse_argv(["--per-gpu"]).per_gpu
    with pytest.raises(SystemExit):
        cli.parse_argv(["--hwdetail"])


def test_per_gpu_and_ts_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        cli.parse_argv(["--per-gpu", "--ts"])


def test_cpu_and_gpu_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        cli.parse_argv(["--cpu", "--gpu"])


@pytest.mark.parametrize("mode", [RUNNING, FINISHED])
@pytest.mark.parametrize("argv", [
    [], ["--per-gpu"], ["--ts"], ["--cpu"], ["--gpu"], ["--all-metrics"],
    ["--per-gpu", "--all-metrics"], ["--ts", "--all-metrics"], ["--gpu", "--all-metrics"],
    ["-p", "kempner"], ["-a"], ["--csv"], ["-n"],
])
def test_every_option_parses_in_every_mode(mode, argv):
    args = cli.parse_argv([mode] + list(argv))
    assert args.mode == mode


def test_args_order_independent():
    a1 = cli.parse_argv(["finished", "-D", "3", "111", "222"])
    a2 = cli.parse_argv(["finished", "111", "-D", "3", "222"])
    a3 = cli.parse_argv(["finished", "111", "222", "-D", "3"])
    assert a1.jobids == a2.jobids == a3.jobids == ("111", "222")
    assert a1.days == a2.days == a3.days == 3


def test_jobid_flag_merges_with_positional():
    for argv in (["111", "222"], ["-j", "111", "-j", "222"], ["-j", "111", "222"]):
        args = cli.parse_argv(["finished"] + argv)
        args = dataclasses.replace(args, mode=FINISHED, user="alice")
        assert set(build_request(args).jobids) == {"111", "222"}


def test_describe_command(capsys):
    main(["describe"])
    assert "CPU%" in capsys.readouterr().out


def test_describe_dcgm_ext(capsys):
    main(["describe", "--metrics", "--all-metrics"])
    out = capsys.readouterr().out
    assert "DCGM GPU metrics" in out
    assert "%d metrics" % len(dcgm.catalog().all_specs) in out


def test_describe_metrics_alone_describes_the_catalog(capsys):
    main(["describe", "--metrics"])
    assert "DCGM GPU metrics" in capsys.readouterr().out


def test_config_example(capsys):
    main(["config", "--example"])
    assert "[prometheus]" in capsys.readouterr().out


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    printed = capsys.readouterr().out
    assert printed.startswith("sgpu "), printed
    assert "sgpu scope" not in printed


def _patch_sacct(monkeypatch, records, chunks=None, ids=None):
    ids = ids if ids is not None else list(records)
    slices = chunks if chunks is not None else [(ids, records)]
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, timeout: (ids, "last 1 day"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, timeout, **_kw: records)
    monkeypatch.setattr(select_mod, "fetch_chunks",
                        lambda i, timeout, **_kw: iter(chunks if chunks is not None
                                                else [(list(i), records)]))
    monkeypatch.setattr(select_mod, "fetch_window",
                        lambda sel, timeout: iter(list(slices)))


def test_finished_cpu_view(monkeypatch, capsys, cpu_record):
    _patch_sacct(monkeypatch, {"200": cpu_record})
    main(["finished", "--cpu", "-D", "1", "-u", "bob"])
    out = capsys.readouterr().out
    assert "200" in out and "CPU%" in out and "SM_ACT%" not in out


def _record_with_identity(record, **kw):
    return dataclasses.replace(record, **kw)


def test_show_adds_the_identity_columns_to_the_table(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": _record_with_identity(
        gpu_record, account="kempner_demo_lab", cluster="odyssey")})
    main(["finished", "--no-dcgm", "--show", "account,cluster", "-D", "1", "-u", "bob"])
    out = capsys.readouterr().out
    assert "ACCOUNT" in out and "CLUSTER" in out
    assert "kempner_demo_lab" in out and "odyssey" in out


def test_the_partition_column_needs_no_flag(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": _record_with_identity(
        gpu_record, partition="kempner_h100")})
    main(["finished", "--no-dcgm", "-D", "1", "-u", "bob"])
    out = capsys.readouterr().out
    assert "PARTITION" in out and "kempner_h100" in out
    assert out.count("PARTITION") == 1


def test_without_show_the_table_is_unchanged(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": _record_with_identity(
        gpu_record, account="kempner_demo_lab", partition="kempner_h100")})
    main(["finished", "--no-dcgm", "-D", "1", "-u", "bob"])
    out = capsys.readouterr().out
    assert "ACCOUNT" not in out and "kempner_demo_lab" not in out


def test_the_header_states_the_scope_end_to_end(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": gpu_record})
    main(["finished", "--no-dcgm", "-D", "1", "-u", "bob"])
    out = capsys.readouterr().out
    assert "Account:   (all accounts)" in out
    assert "Partition: (all partitions)" in out


def test_an_explicit_jobid_header_names_the_jobs_own_scope(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": _record_with_identity(
        gpu_record, account="kempner_demo_lab", partition="kempner_h100")})
    main(["-j", "100", "--no-dcgm"])
    out = capsys.readouterr().out
    assert "Account:   kempner_demo_lab" in out
    assert "Partition: kempner_h100" in out
    assert "(all accounts)" not in out and "(all partitions)" not in out
    assert "ACCOUNT" not in out


def test_show_reaches_the_csv_at_full_width(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": _record_with_identity(
        gpu_record, account="kempner_demo_lab", partition="kempner_h100_priority")})
    main(["finished", "--no-dcgm", "--show", "account", "--csv",
          "-D", "1", "-u", "bob"])
    out = capsys.readouterr().out
    assert "JOBID,USER,ACCOUNT,STATE" in out
    assert "kempner_demo_lab" in out
    assert ",kempner_h100_priority,-" in out


def test_show_names_the_job_block_rather_than_repeating_down_it(monkeypatch, capsys,
                                                                gpu_record):
    _patch_sacct(monkeypatch, {"100": _record_with_identity(
        gpu_record, account="kempner_demo_lab", partition="kempner_h100")})
    main(["finished", "--no-dcgm", "--show", "account", "--per-gpu", "-D", "1", "-u", "bob"])
    out = capsys.readouterr().out
    assert "Job 100" in out and "kempner_demo_lab" in out
    assert out.count("kempner_demo_lab") == 1
    assert "ACCOUNT" not in out


def test_show_rejects_an_unknown_column_by_name(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": gpu_record})
    with pytest.raises(SystemExit):
        main(["finished", "--show", "acount", "-D", "1", "-u", "bob"])
    err = capsys.readouterr().err
    assert "--show has no acount" in err
    for word in ("account", "name", "cluster"):
        assert word in err
    assert "partition" not in err


def test_no_dcgm_never_contacts_prometheus(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": gpu_record})

    def boom(*a, **k):
        raise AssertionError("--no-dcgm must not build a Prometheus client")

    monkeypatch.setattr(select_mod, "client_from_config", boom)
    monkeypatch.setattr(select_mod, "compute_dcgm", boom)
    main(["finished", "--no-dcgm", "-D", "1", "-u", "bob"])
    out = capsys.readouterr().out
    assert "100" in out and "CPU%" in out and "GPU%" in out
    assert "SM_ACT%" not in out and "TENSOR%" not in out


def test_no_dcgm_and_no_jobstats_are_refused_together(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        main(["finished", "--no-dcgm", "--no-jobstats", "-D", "1", "-u", "bob"])
    err = capsys.readouterr().err
    assert "opposites" in err and "--no-dcgm" in err and "--no-jobstats" in err


class _NoPrometheus:
    """A Prometheus client that records and refuses every use, so a broad except cannot hide it."""

    def __init__(self, asked):
        self._asked = asked

    def __getattr__(self, name):
        self._asked.append(name)
        raise AssertionError("--no-dcgm reached Prometheus (%s)" % name)


def _forbid_prometheus(monkeypatch):
    asked = []

    def factory(*a, **k):
        asked.append("client_from_config")
        return _NoPrometheus(asked)

    monkeypatch.setattr(select_mod, "client_from_config", factory)
    return asked


@pytest.mark.parametrize("argv", (["running", "--no-dcgm", "-u", "alice"],
                                  ["--no-dcgm", "-u", "alice"],
                                  ["running", "100_6", "--no-dcgm"]))
def test_no_dcgm_refuses_running_jobs_rather_than_query_prometheus(argv, monkeypatch,
                                                                  capsys):
    asked = _forbid_prometheus(monkeypatch)
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, timeout: dict(_LIVE_JOB))
    with pytest.raises(SystemExit):
        main(argv)
    err = capsys.readouterr().err
    assert "running job has no stored" in err and "sgpu scope finished --no-dcgm" in err
    assert asked == []


def test_no_dcgm_leaves_a_named_running_job_blank_without_prometheus(monkeypatch, capsys,
                                                                    gpu_record):
    running = dataclasses.replace(gpu_record, jobid="300", jobid_raw="300", state="RUNNING",
                                  stats={})
    _patch_sacct(monkeypatch, {"300": running, "100": gpu_record})
    asked = _forbid_prometheus(monkeypatch)
    main(["300", "100", "--no-dcgm"])
    captured = capsys.readouterr()
    assert "300" in captured.out and "100" in captured.out
    assert "1 running job(s) have no stored jobstats summary" in captured.err
    assert "no cgroup_* series covers them" not in captured.err
    assert asked == []


@pytest.mark.parametrize("flag", ("--ts", "--verify", "--plot-ts"))
def test_no_dcgm_refuses_a_per_scrape_series(flag, monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": gpu_record})
    asked = _forbid_prometheus(monkeypatch)
    with pytest.raises(SystemExit):
        main(["100", flag, "--no-dcgm"])
    assert "per-scrape series" in capsys.readouterr().err
    assert asked == []


def test_the_help_hides_no_dcgm_where_it_is_refused(capsys):
    _, running = _help_for(["running"], capsys)
    _, series = _help_for(["-j", "1", "--ts"], capsys)
    finished, hidden = _help_for(["finished"], capsys)
    assert "--no-dcgm" in running and "--no-dcgm" in series
    assert "--no-dcgm" not in hidden and "--no-dcgm" in finished


def test_no_dcgm_is_offered_when_a_selection_would_be_expensive(monkeypatch, capsys,
                                                                gpu_record):
    monkeypatch.setattr(select_mod, "NOTEWORTHY_QUERIES", 5)
    many = {str(i): dataclasses.replace(gpu_record, jobid=str(i)) for i in range(4)}
    _patch_sacct(monkeypatch, many)
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "compute_dcgm", lambda r, ids, *a, **k: {})
    main(["finished", "-D", "1", "-u", "bob"])
    err = capsys.readouterr().err
    assert "Prometheus queries" in err and "queries/s" in err
    assert "--no-dcgm" in err and "max_queries_per_second" in err


def test_an_ordinary_selection_is_not_warned_about(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, t: object())
    monkeypatch.setattr(select_mod, "compute_dcgm", lambda r, ids, *a, **k: {})
    main(["finished", "-D", "1", "-u", "bob"])
    assert "Prometheus queries" not in capsys.readouterr().err


def test_finished_streams_chunks_per_batch(monkeypatch, capsys, gpu_record):
    rec2 = dataclasses.replace(gpu_record, jobid="101", name="eval")
    records = {"100": gpu_record, "101": rec2}
    _patch_sacct(monkeypatch, records, chunks=[(["100"], records), (["101"], records)],
                 ids=["100", "101"])
    clients = []
    monkeypatch.setattr(select_mod, "client_from_config",
                        lambda cfg, timeout: clients.append(1) or object())
    overall = {"SM_ACT%": 60.0, "OCC%": 20.0, "TENSOR%": 5.0, "DRAM%": 10.0, "POWER_W": 400.0}
    seen = []

    def fake_compute(_records, chunk_ids, *a, **k):
        seen.append(list(chunk_ids))
        return {j: (overall, {}) for j in chunk_ids}

    monkeypatch.setattr(select_mod, "compute_dcgm", fake_compute)
    main(["finished", "-D", "1", "-u", "alice"])
    out = capsys.readouterr().out
    assert seen == [["100"], ["101"]]
    assert len(clients) == 1
    assert out.count("Used/") == 1 and out.index("Used/") > out.index("101")


def test_explicit_jobids_do_not_stream(monkeypatch, capsys, cpu_record):
    def no_stream(*a, **k):
        raise AssertionError("fetch_chunks must not be used for explicit job IDs")

    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["111"], "1 job ID(s)"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"111": cpu_record})
    monkeypatch.setattr(select_mod, "fetch_chunks", no_stream)
    main(["--cpu", "111"])
    assert "111" in capsys.readouterr().out


def test_per_gpu_renders_one_row_per_gpu(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, timeout: object())
    monkeypatch.setattr(select_mod, "compute_dcgm",
                        lambda *a, **k: {"100": ({}, {("node01", "0"): {"SM_ACT%": 80.0}})})
    main(["finished", "--per-gpu", "-D", "1", "-u", "alice"])
    out = capsys.readouterr().out
    assert "Job 100" in out and "NODE" in out and "node01" in out


def test_no_matching_jobs_is_not_an_error(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "fetch_window", lambda sel, timeout: iter([]))
    main(["finished", "--cpu", "-u", "nobody"])
    assert "No matching jobs" in capsys.readouterr().err


def test_finished_timeseries(monkeypatch, capsys, gpu_record):
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": gpu_record})

    class Client:
        sampling_period = 60

        def query(self, query, at, timeout=None):
            return [{"metric": {"uuid": "U0", "host": "node01:9400", "minor_number": "0"}}]

        def query_range(self, query, start, end, step, timeout=None):
            return ([{"metric": {"UUID": "U0"}, "values": [[1000, "0.8"]]}]
                    if "DCGM_FI_PROF_SM_ACTIVE" in query else [])

    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, timeout: Client())
    main(["--ts", "100"])
    out = capsys.readouterr().out
    assert out.startswith("JOBID,USER,EPOCH,TIME,NODE,GPU,") and "80.0" in out


GIB = 1024 ** 3


class _RunningClient:
    sampling_period = 60

    def query(self, query, at, timeout=None):
        if "DCGM_FI_PROF_SM_ACTIVE" in query:
            return [{"metric": {"UUID": "U0"}, "value": [at, "0.776"]}]
        if "nvidia_gpu_jobId" in query:
            return [{"metric": {"uuid": "U0", "host": "node01:9445", "minor_number": "3"},
                     "value": [at, "4.2e+07"]}]
        nvml = {"nvidia_gpu_duty_cycle": 90,
                "nvidia_gpu_memory_used_bytes": 40 * GIB,
                "nvidia_gpu_memory_total_bytes": 80 * GIB}
        for name, value in nvml.items():
            if name in query:
                return [{"metric": {"uuid": "U0"}, "value": [at, str(value)]}]
        cgroup = {"cgroup_cpus": 2, "cgroup_cpu_total_seconds": 5400,
                  "cgroup_memory_rss_bytes": 8 * GIB,
                  "cgroup_memory_total_bytes": 16 * GIB}
        for name, value in cgroup.items():
            if name in query:
                return [{"metric": {"host": "node01:9306", "jobid": "42000000"},
                         "value": [at, str(value)]}]
        return []

    def query_range(self, query, start, end, step, timeout=None):
        return ([{"metric": {"UUID": "U0"}, "values": [[1000, "0.8"]]}]
                if "DCGM_FI_PROF_SM_ACTIVE" in query else [])


_LIVE_JOB = {42000000: {"jobid": "100_6", "user": "alice", "node": "node01", "name": "train",
                        "start_epoch": 1000, "elapsed_seconds": 3600}}


def _patch_squeue(monkeypatch):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, timeout: dict(_LIVE_JOB))
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, timeout: _RunningClient())


def test_running_table(monkeypatch, capsys):
    _patch_squeue(monkeypatch)
    main(["running", "-j", "100_6"])
    out = capsys.readouterr().out
    assert "100_6" in out and "alice" in out and "RUNNING" in out and "77.6" in out
    assert "75" in out


def test_running_is_the_default_mode(monkeypatch, capsys):
    _patch_squeue(monkeypatch)

    def no_sacct(*a, **k):
        raise AssertionError("a bare invocation must not reach sacct")

    monkeypatch.setattr(select_mod, "select_jobs", no_sacct)
    monkeypatch.setattr(select_mod, "fetch_window", no_sacct)
    main([])
    assert "RUNNING" in capsys.readouterr().out


def test_running_per_gpu(monkeypatch, capsys):
    _patch_squeue(monkeypatch)
    main(["running", "--per-gpu", "-j", "100_6"])
    out = capsys.readouterr().out
    assert "Job 100_6" in out and "node01" in out
    assert "NODE" in out and "GPU" in out
    assert "77.6" in out


def test_running_timeseries(monkeypatch, capsys):
    _patch_squeue(monkeypatch)
    main(["running", "--ts", "-j", "100_6"])
    out = capsys.readouterr().out
    assert out.startswith("JOBID,USER,EPOCH,TIME,NODE,GPU,")


def test_running_no_matching_jobs(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, timeout: {})
    main(["running", "-a"])
    assert "No running jobs match" in capsys.readouterr().err


def test_running_jobstats_summary_is_reconstructed(monkeypatch, capsys, gpu_record):
    running = dataclasses.replace(gpu_record, jobid="300", state="RUNNING", stats={})
    _patch_sacct(monkeypatch, {"300": running})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, timeout: object())
    monkeypatch.setattr(select_mod, "compute_dcgm", lambda *a, **k: {"300": ({}, {})})

    def fake_fill(records, ids, client, timeout=None, workers=1, force=False,
                  average=False, failed=None):
        records["300"].stats = gpu_record.stats
        return 1

    monkeypatch.setattr(select_mod, "fill_running", fake_fill)
    main(["300"])
    out = capsys.readouterr().out
    assert "70" in out and "50" in out


def test_offline_view_warns_when_no_endpoint_can_fill(monkeypatch, capsys, gpu_record):
    running = dataclasses.replace(gpu_record, jobid="300", state="RUNNING", stats={})
    _patch_sacct(monkeypatch, {"300": running})

    def no_endpoint(cfg, timeout):
        raise ScopeError("no Prometheus endpoint configured")

    monkeypatch.setattr(select_mod, "client_from_config", no_endpoint)
    main(["finished", "--cpu", "-D", "1", "-u", "alice"])
    err = capsys.readouterr().err
    assert "no Prometheus" in err and "blank" in err


def test_a_finished_jobs_summary_is_never_recomputed(monkeypatch, capsys, gpu_record):
    _patch_sacct(monkeypatch, {"100": gpu_record})
    monkeypatch.setattr(select_mod, "client_from_config", lambda cfg, timeout: object())
    monkeypatch.setattr(select_mod, "compute_dcgm", lambda *a, **k: {"100": ({}, {})})

    def boom(*a, **k):
        raise AssertionError("a stored summary must not be refetched")

    monkeypatch.setattr(select_mod, "fill_running", boom)
    main(["finished", "-D", "1", "-u", "alice"])
    assert "100" in capsys.readouterr().out


def test_workers_must_be_positive(monkeypatch, capsys, cpu_record):
    _patch_sacct(monkeypatch, {"200": cpu_record})
    with pytest.raises(SystemExit):
        main(["finished", "--workers", "0", "-D", "1"])
    assert "--workers" in capsys.readouterr().err


def test_config_path(capsys):
    main(["config", "--path"])
    assert "scope.toml" in capsys.readouterr().out


def test_config_summary(monkeypatch, capsys):
    monkeypatch.setattr("sgpu.scope.config._discover_site_jobstats_dir", lambda: None)
    main(["config"])
    assert "config path" in capsys.readouterr().out


def test_config_lists_the_host_metrics_of_each_view(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sgpu.scope.config._discover_site_jobstats_dir", lambda: None)
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\ntimeseries = ["gpu", "cpu_user"]\n')
    main(["config", "--config", str(path)])
    block = capsys.readouterr().out.split("[metrics]\n", 1)[1].split("\n\n", 1)[0]
    rows = dict(line.split(None, 1) for line in block.splitlines()
                if line.split()[0] in config.VIEWS)
    assert rows["timeseries"] == "GPU% CPU_USER%"
    assert rows["summary"].endswith(" CPU% MEM%")


def _discoverable_config(monkeypatch, tmp_path):
    home = tmp_path / "xdg"
    (home / "sgpu").mkdir(parents=True)
    (home / "sgpu" / "scope.toml").write_text(
        '[prometheus]\nurl = "https://discovered.example.org"\n')
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home))
    return home / "sgpu" / "scope.toml"


def test_config_refuses_a_missing_file_named_by_the_flag(monkeypatch, tmp_path, capsys):
    _discoverable_config(monkeypatch, tmp_path)
    absent = tmp_path / "absent.toml"
    with pytest.raises(SystemExit) as caught:
        main(["config", "--config", str(absent)])
    out = capsys.readouterr()
    assert caught.value.code == 1
    assert "sgpu scope config not found: %s" % absent in out.err
    assert "config path" not in out.out and "discovered.example.org" not in out.out


@pytest.mark.parametrize("body,expect", [
    ("eff = false\n", "[eff] must be a table, not False"),
    ("thresholds = []\n", "[thresholds] must be a table, not []"),
    ('defaults = ""\n', "[defaults] must be a table, not ''"),
    ("store = 0\n", "[store] must be a table, not 0"),
    ("[thresholds]\npower_w_by_model = false\n",
     "[thresholds] power_w_by_model must be a table, not False"),
    ("[thresholds]\npower_w = true\n", "[thresholds] power_w = True is not a number"),
    ('[prometheus]\nurl = ""\n', "[prometheus] url is empty"),
    ('[prometheus]\ncredentials_file = ""\n', "[prometheus] credentials_file is empty"),
    ('[prometheus]\nsite_prom_config_path = ""\n',
     "[prometheus] site_prom_config_path is empty"),
])
def test_config_refuses_a_table_written_as_a_value(monkeypatch, tmp_path, capsys, body, expect):
    _discoverable_config(monkeypatch, tmp_path)
    path = tmp_path / "malformed.toml"
    path.write_text(body)
    with pytest.raises(SystemExit) as caught:
        main(["config", "--config", str(path)])
    out = capsys.readouterr()
    assert caught.value.code == 1
    assert "sgpu scope: error: %s" % expect in out.err
    assert "config path" not in out.out


@pytest.mark.parametrize("body,expect", [
    ("[thresholds]\nedegs = [0.1, 10, 20, 40]\n", "[thresholds] does not take 'edegs'"),
    ("[thresholds.summary.wasteful]\ngpuu = 0.1\n",
     "[thresholds.summary.wasteful] names no percentage metric 'gpuu'"),
    ('[defaults]\nverdict_windw = "60m"\n', "[defaults] does not take 'verdict_windw'"),
    ("[prometheus]\nsampling_perod = 30\n", "[prometheus] does not take 'sampling_perod'"),
    ("[threshold]\nedges = [0.1, 10, 20, 40]\n", "sgpu scope reads no table [threshold];"),
])
def test_config_refuses_a_misspelled_policy_key(monkeypatch, tmp_path, capsys, body, expect):
    _discoverable_config(monkeypatch, tmp_path)
    path = tmp_path / "misspelled.toml"
    path.write_text(body)
    with pytest.raises(SystemExit) as caught:
        main(["config", "--config", str(path)])
    out = capsys.readouterr()
    assert caught.value.code == 1
    assert "sgpu scope: error: %s" % expect in out.err
    assert "config path" not in out.out


def test_config_refuses_a_missing_file_named_by_the_environment(monkeypatch, tmp_path, capsys):
    _discoverable_config(monkeypatch, tmp_path)
    absent = tmp_path / "absent.toml"
    monkeypatch.setenv("SGPU_SCOPE_CONFIG", str(absent))
    with pytest.raises(SystemExit) as caught:
        main(["config"])
    out = capsys.readouterr()
    assert caught.value.code == 1
    assert "sgpu scope config not found: %s" % absent in out.err
    assert "config path" not in out.out


def test_config_without_a_named_file_inspects_the_one_it_finds(monkeypatch, tmp_path, capsys):
    found = _discoverable_config(monkeypatch, tmp_path)
    main(["config"])
    out = capsys.readouterr().out
    assert "config path: %s\n" % found in out
    assert "prometheus:  https://discovered.example.org" in out


def test_config_without_any_file_inspects_the_built_in_defaults(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "empty"))
    monkeypatch.setattr("sgpu.scope.config._discover_site_jobstats_dir", lambda: None)
    main(["config"])
    out = capsys.readouterr().out
    assert "(not present; using built-in defaults)" in out
    assert "prometheus:  no Prometheus endpoint configured" in out
    assert "[defaults]" in out


def test_cli_module_exposes_the_mode_words():
    assert cli.MODES == (RUNNING, FINISHED)


def test_min_elapsed_defaults_to_half_an_hour():
    from sgpu.scope.config import DEFAULT_MIN_ELAPSED
    assert DEFAULT_MIN_ELAPSED == "30m"
    assert _request(min_elapsed=None).min_elapsed == 1800


def test_min_elapsed_comes_from_config_when_unset():
    import dataclasses as dc

    from sgpu.scope import config
    base = config.get_config()
    cfg = dc.replace(base, defaults=dc.replace(base.defaults, min_elapsed="45m"))
    assert build_request(_args(min_elapsed=None), cfg).min_elapsed == 45 * 60


def test_the_flag_overrides_the_configured_floor():
    import dataclasses as dc

    from sgpu.scope import config
    base = config.get_config()
    cfg = dc.replace(base, defaults=dc.replace(base.defaults, min_elapsed="45m"))
    assert build_request(_args(min_elapsed="30s"), cfg).min_elapsed == 30


def test_zero_disables_the_floor():
    assert _request(min_elapsed="0s").min_elapsed == 0


def test_a_bad_configured_floor_blames_the_config():
    import dataclasses as dc

    from sgpu.scope import config
    base = config.get_config()
    cfg = dc.replace(base, defaults=dc.replace(base.defaults, min_elapsed="1 hour"))
    with pytest.raises(ScopeError) as exc:
        build_request(_args(min_elapsed=None), cfg)
    assert "config file" in str(exc.value) and "min_elapsed" in str(exc.value)


def _with_defaults(**changes):
    import dataclasses as dc

    from sgpu.scope import config
    base = config.get_config()
    return dc.replace(base, defaults=dc.replace(base.defaults, **changes))


def test_a_running_floor_applies_to_running_jobs_alone():
    cfg = _with_defaults(min_elapsed="45m", running_min_elapsed="0s")
    assert build_request(_args(min_elapsed=None, mode=RUNNING), cfg).min_elapsed == 0
    assert build_request(_args(min_elapsed=None, mode=FINISHED), cfg).min_elapsed == 45 * 60


def test_an_unset_running_floor_falls_back_to_min_elapsed():
    cfg = _with_defaults(min_elapsed="45m")
    assert build_request(_args(min_elapsed=None, mode=RUNNING), cfg).min_elapsed == 45 * 60


def test_the_flag_still_beats_the_running_floor():
    cfg = _with_defaults(running_min_elapsed="0s")
    assert build_request(_args(min_elapsed="10m", mode=RUNNING), cfg).min_elapsed == 600


def test_a_bad_running_floor_is_blamed_by_its_own_name():
    cfg = _with_defaults(running_min_elapsed="soon")
    with pytest.raises(ScopeError) as exc:
        build_request(_args(min_elapsed=None, mode=RUNNING), cfg)
    assert "running_min_elapsed" in str(exc.value)


def _color_args(**kw):
    base = dict(csv=False, no_color=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_color_needs_a_terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(cli.sys, "stdout", type("S", (), {"isatty": lambda self: True})())
    assert cli._want_color(_color_args()) is True
    monkeypatch.setattr(cli.sys, "stdout", type("S", (), {"isatty": lambda self: False})())
    assert cli._want_color(_color_args()) is False


def test_csv_and_no_color_and_the_env_var_all_disable_it(monkeypatch):
    monkeypatch.setattr(cli.sys, "stdout", type("S", (), {"isatty": lambda self: True})())
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert cli._want_color(_color_args(csv=True)) is False
    assert cli._want_color(_color_args(no_color=True)) is False
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli._want_color(_color_args()) is False


def test_a_stdout_without_isatty_is_treated_as_not_a_terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(cli.sys, "stdout", object())
    assert cli._want_color(_color_args()) is False


def _options_for(argv, monkeypatch, folded=None):
    captured = {}

    class FakeRenderer:
        def __init__(self, context, options, **kw):
            captured["options"] = options

        def add(self, *a, **kw):
            pass

        def finish(self):
            pass

    monkeypatch.setattr(cli, "SummaryRenderer", FakeRenderer)
    monkeypatch.setattr(cli, "DetailRenderer", FakeRenderer)

    def fake_resolve(request, *a, **kw):
        settled = request.average if request.running else True
        return select_mod.Resolved(context=[], chunks=[],
                                   folded=folded if folded is not None else settled)

    monkeypatch.setattr(cli, "resolve", fake_resolve)
    main(argv)
    return captured["options"]


@pytest.mark.parametrize("level_flag", ("--per-node", "--per-gpu"))
def test_the_detail_views_are_told_the_selection_size(monkeypatch, level_flag):
    seen = {}

    class FakeDetail:
        def __init__(self, context, options, out=None, **kw):
            seen.update(kw)

        def add(self, *a, **kw):
            pass

        def finish(self):
            pass

    monkeypatch.setattr(cli, "DetailRenderer", FakeDetail)
    monkeypatch.setattr(cli, "resolve",
                        lambda *a, **kw: select_mod.Resolved(context=[], chunks=[],
                                                             folded=True, total=37))
    main(["-p", "kempner", "-a", level_flag])
    assert seen.get("total") == 37, seen
    assert "specs" in seen, seen


def test_finished_jobs_are_weighted_by_resource_time(monkeypatch):
    assert _options_for(["finished", "-D", "1"], monkeypatch).time_weighted is True


def test_a_finished_job_id_is_weighted_by_resource_time(monkeypatch):
    assert _options_for(["35244230"], monkeypatch, folded=True).time_weighted is True


def test_a_running_job_named_by_id_is_averaged_by_default(monkeypatch):
    assert _options_for(["35244230"], monkeypatch).time_weighted is True
    assert _options_for(["35244230", "--instant"], monkeypatch,
                        folded=False).time_weighted is False


@pytest.mark.parametrize("folded", (False, True))
def test_the_weighting_and_the_sampled_line_answer_from_one_fact(monkeypatch, folded):
    from sgpu.scope import dcgm as dcgm_mod
    from sgpu.scope.report import averaging_note, sampled_pair
    argv = ["35244230"] + ([] if folded else ["--instant"])
    weighted = _options_for(argv, monkeypatch, folded=folded).time_weighted
    sampled = sampled_pair(dcgm_mod.catalog().default_specs, not folded, folded)[0][1]
    instant = "most recent scrape" in sampled
    assert weighted is not instant, sampled
    assert ("most recent scrape" in averaging_note(weighted)) is instant


def test_the_running_view_averages_over_the_runtime_by_default(monkeypatch):
    assert _options_for(["running"], monkeypatch).time_weighted is True


def test_instant_declines_the_average(monkeypatch):
    assert _options_for(["running", "--instant"], monkeypatch).time_weighted is False


def test_runtime_avg_and_instant_are_mutually_exclusive(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        _options_for(["running", "--runtime-avg", "--instant"], monkeypatch)
    assert "not allowed with" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ("--runtime-avg", "--instant"))
def test_neither_span_flag_applies_to_a_window_selection(monkeypatch, flag):
    with pytest.raises(ScopeError) as exc:
        _request(mode=FINISHED, **{flag.lstrip("-").replace("-", "_"): True})
    assert flag in str(exc.value)


def test_the_efficiency_bars_are_on_by_default(monkeypatch):
    assert _options_for(["finished", "-D", "1"], monkeypatch).plot_avgeff


def test_no_plot_switches_the_bars_off(monkeypatch):
    assert not _options_for(["finished", "-D", "1", "--no-plot"], monkeypatch).plot_avgeff


def test_the_old_plot_flag_is_gone():
    for spelling in ("--plot_avgeff", "--plot-avgeff"):
        with pytest.raises(SystemExit):
            cli.parse_argv([spelling])


def test_the_timeseries_path_cannot_reach_the_summary_renderer(monkeypatch):
    called = {}
    monkeypatch.setattr(cli, "emit_timeseries",
                        lambda *a, **kw: called.setdefault("ts", True))
    monkeypatch.setattr(cli, "SummaryRenderer",
                        lambda *a, **kw: pytest.fail("--ts built a SummaryRenderer"))
    monkeypatch.setattr(cli, "resolve",
                        lambda *a, **kw: pytest.fail("--ts resolved a summary chunk"))
    main(["finished", "-D", "1", "--ts", "--csv"])
    assert called == {"ts": True}


def _request_for(argv, monkeypatch):
    captured = {}

    def fake(request, *a, **kw):
        captured["req"] = request
        return select_mod.Resolved(context=[], chunks=[])

    monkeypatch.setattr(cli, "resolve", fake)
    monkeypatch.setattr(cli, "SummaryRenderer",
                        lambda *a, **kw: type("R", (), {"add": lambda *x: None,
                                                        "finish": lambda *x: None})())
    main(argv)
    return captured["req"]


def test_finished_defaults_to_completed_only(monkeypatch):
    assert _request_for(["finished", "-D", "1"], monkeypatch).state == "completed"


def test_dash_t_reaches_the_request_verbatim(monkeypatch):
    got = _request_for(["finished", "-D", "1", "-t", "failed,timeout"], monkeypatch)
    assert got.state == "failed,timeout"


def test_dash_t_still_implies_the_finished_mode():
    assert resolve_argv(["-t", "timeout"]) == [FINISHED, "-t", "timeout"]


def test_an_explicit_running_plus_state_is_rejected(capsys):
    with pytest.raises(SystemExit):
        main(["running", "-t", "completed"])
    assert "does not apply to running jobs" in capsys.readouterr().err


def test_nodename_reaches_the_renderer(monkeypatch):
    got = _options_for(["-j", "1", "--per-gpu", "--nodename=holygpu8a10401"], monkeypatch)
    assert got.nodename == "holygpu8a10401"


def test_node_is_accepted_as_an_alias(monkeypatch):
    assert _options_for(["-j", "1", "--per-gpu", "--node", "n1"],
                        monkeypatch).nodename == "n1"


def test_nodename_and_gpuid_reach_resolve_on_the_summary(monkeypatch):
    seen = {}

    def fake_resolve(request, cfg, timeout, workers, specs, nodename=None, gpu_ids=(),
                     host_specs=None):
        seen["nodename"], seen["gpu_ids"] = nodename, gpu_ids
        return None

    monkeypatch.setattr(cli, "resolve", fake_resolve)
    main(["-j", "1", "--nodename=n1", "--gpuid", "0,1"])
    assert seen == {"nodename": "n1", "gpu_ids": ("0", "1")}


def test_nodename_reaches_the_timeseries_emitter(monkeypatch):
    captured = {}
    monkeypatch.setattr(cli, "emit_timeseries",
                        lambda *a, **kw: captured.setdefault("options", a[-1]))
    main(["-j", "1", "--ts", "--nodename=n1"])
    assert captured["options"].nodename == "n1"


def _help_for(argv, capsys):
    with pytest.raises(SystemExit):
        main(list(argv) + ["--help"])
    out = capsys.readouterr().out
    marker = "hiding "
    if marker not in out:
        return out, []
    body, footer = out[:out.index(marker)], out[out.index(marker):]
    hidden = [f.strip() for f in footer.split(".\n")[0].split(":", 1)[1].split(",")]
    return body, hidden


def test_the_help_hides_the_flags_an_explicit_jobid_makes_inert(capsys):
    body, hidden = _help_for(["-j", "36441613", "--per-gpu"], capsys)
    for flag in ("--days", "--lastn", "--starttime", "--endtime",
                 "--partition", "--user", "--all-users", "--account", "--state"):
        assert flag in hidden
        assert flag not in body
    assert "--ts" in hidden
    assert "--step" in hidden
    assert "--runtime-avg" not in hidden
    for flag in ("--nodename", "--all-metrics", "--csv", "--no-plot", "--per-gpu",
                 "--runtime-avg"):
        assert flag in body


def test_the_hidden_set_is_exactly_what_the_run_would_reject_or_ignore(capsys):
    assert {name for name, _ in cli._JOBID_IGNORES} == {
        "-D/--days", "-N/--lastn", "-S/--starttime", "-E/--endtime",
        "-p/--partition", "-u/--user", "-a/--all-users", "-A/--account",
        "-t/--state", "--min-elapsed"}


@pytest.mark.parametrize("argv", (["running", "-h"], ["finished", "-h"],
                                  ["running", "--help-all"], ["-j", "1", "--help-all"]))
def test_all_users_is_listed_with_the_selection_flags(argv, capsys):
    body = _help_text(argv, capsys)
    selection = body.split("\nwhich jobs:\n", 1)[1].split("\n\n", 1)[0]
    assert "-a, --all-users" in selection and "every user's jobs" in selection


def test_only_retired_spellings_are_hidden_from_the_help():
    import click
    import typer.main
    root = typer.main.get_command(cli.app)
    parent = click.Context(root, info_name="sgpu scope")
    for name in root.list_commands(parent):
        for param in root.get_command(parent, name).params:
            if getattr(param, "hidden", False):
                assert set(param.opts) <= set(cli.RETIRED_FLAGS), (name, param.opts)


def test_running_hides_the_past_window_flags(capsys):
    _, hidden = _help_for(["running"], capsys)
    assert {"--days", "--lastn", "--starttime", "--endtime", "--state"} <= set(hidden)
    assert "--min-elapsed" not in hidden


def test_finished_hides_the_running_only_flags(capsys):
    body, hidden = _help_for(["finished"], capsys)
    assert "--runtime-avg" in set(hidden)
    assert "--min-elapsed" not in set(hidden)
    assert "--min-elapsed" in body
    assert "--days" not in hidden


def test_ts_hides_what_the_series_drops(capsys):
    body, hidden = _help_for(["--ts"], capsys)
    assert {"--per-gpu", "--no-plot"} <= set(hidden)
    for flag in ("--cpu", "--gpu", "--step", "--nodename"):
        assert flag not in hidden and flag in body, flag


@pytest.mark.parametrize("argv", (["-j", "1", "--ts", "--gpu"],
                                  ["-j", "1", "--plot_ts", "--gpu"],
                                  ["-j", "1", "--verify", "--gpu"]))
def test_gpu_narrows_a_series_to_the_gpu_columns_without_a_note(argv, monkeypatch, capsys):
    captured = {}

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        captured["options"] = options
        (out or sys.stdout).write(_TS_HEAD + _ts_rows(jobids=("1",)))

    monkeypatch.setattr(cli, "emit_timeseries", emit)
    monkeypatch.setattr(cli.plot, "run", lambda *a, **kw: None)
    main(argv)
    assert captured["options"].view == "gpu" and not captured["options"].combined
    assert "--gpu" not in capsys.readouterr().err


@pytest.mark.parametrize("argv", (["running", "--ts", "--step=-60"],
                                  ["-j", "1", "--ts", "--step=-60"],
                                  ["finished", "-D", "1", "--ts", "--step=-1"],
                                  ["-j", "1", "--plot_ts", "--step=-60"],
                                  ["-j", "1", "--verify", "--step=-60"]))
def test_a_negative_step_is_refused_before_any_series_is_fetched(argv, monkeypatch, capsys):
    fetched = []

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        fetched.append(step)

    monkeypatch.setenv("USER", "alice")
    monkeypatch.setattr(cli, "emit_timeseries", emit)
    monkeypatch.setattr(cli.plot, "run", lambda *a, **kw: None)
    with pytest.raises(SystemExit):
        main(argv)
    assert ("--step cannot be negative; 0, like leaving it out, lets sgpu scope choose the "
            "step") in capsys.readouterr().err
    assert fetched == []


def test_a_step_of_zero_reaches_the_series_as_the_automatic_step(monkeypatch):
    fetched = []

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        fetched.append(step)

    monkeypatch.setattr(cli, "emit_timeseries", emit)
    main(["-j", "1", "--ts", "--step", "0"])
    assert fetched == [0]
    from sgpu.scope.running import timeseries_step
    assert timeseries_step(3600, 30, fetched[0]) == timeseries_step(3600, 30)


def test_gpu_help_says_what_it_does_to_a_series(capsys):
    body = _flat(_help_text(["--ts", "--help-all"], capsys))
    assert "the GPU columns alone, without the host's CPU% and MEM%" in body


@pytest.mark.parametrize("argv", (["--cpu"], ["--cpu", "--ts"]))
def test_cpu_hides_the_gpu_source_and_lists_all_metrics(argv, capsys):
    body, hidden = _help_for(argv, capsys)
    assert "--gpu-source" in set(hidden)
    assert "--all-metrics" not in set(hidden) and "--all-metrics" in body


def test_all_metrics_help_says_what_it_adds_under_cpu(capsys):
    body = " ".join(_help_text(["--cpu", "--help-all"], capsys).split())
    assert "With --cpu it adds those three columns to the table" in body
    assert "to a --ts series every host metric" in body


def test_cpu_all_metrics_ts_is_the_host_series_with_every_host_metric(monkeypatch):
    captured = {}

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        captured["options"] = options

    monkeypatch.setattr(cli, "emit_timeseries", emit)
    main(["-j", "1", "--ts", "--cpu", "--all-metrics"])
    options = captured["options"]
    assert options.view == "cpu" and not options.combined
    assert options.cgroup_specs == list(config.get_config().metrics.host_extended)


def test_csv_hides_what_a_csv_cannot_carry(capsys):
    _, hidden = _help_for(["--csv"], capsys)
    assert {"--no-color", "--no-plot"} <= set(hidden)


@pytest.mark.parametrize("argv", (["finished"], ["-j", "1"], ["finished", "--csv"]))
def test_the_per_job_view_lists_nodename(argv, capsys):
    body, hidden = _help_for(argv, capsys)
    assert "--nodename" not in hidden and "--nodename" in body


def test_help_all_hides_nothing(capsys):
    with pytest.raises(SystemExit):
        main(["-j", "1", "--per-gpu", "--help-all"])
    body = capsys.readouterr().out
    assert "hiding" not in body
    for flag in ("--days", "--partition", "--runtime-avg", "--step", "--ts"):
        assert flag in body


def test_the_narrowed_help_names_the_way_back(capsys):
    with pytest.raises(SystemExit):
        main(["-j", "1", "--help"])
    out = capsys.readouterr().out
    assert "hiding " in out and "--help-all for the full list" in out


@pytest.mark.parametrize("argv", (["running", "-h"], ["finished", "-h"], ["-j", "1", "-h"],
                                  ["finished", "--help-all"]))
def test_the_report_examples_keep_their_lines(argv, capsys):
    lines = [line.strip() for line in _help_text(argv, capsys).splitlines()]
    assert "examples:" in lines
    assert ("sgpu scope -j <jobid> --plot_ts        chart its series, one panel per metric"
            in lines)
    assert "Flags and JOBIDs may be given in any order." in lines


@pytest.mark.parametrize("argv", (["running", "--help-all"], ["finished", "--help-all"]))
def test_the_full_help_prints_no_doubled_percent_sign(argv, capsys):
    body = _help_text(argv, capsys)
    assert "%%" not in body
    assert "CPU%/MEM%/GPU%/GMEM%" in body


def test_the_show_help_names_every_keyword_and_what_all_takes(capsys):
    from sgpu.scope.report import SHOW_ALL_KEYWORDS, SHOW_KEYWORDS
    body = _flat(_help_text(["running", "--help-all"], capsys))
    said = body.split("--show LIST", 1)[1].split(" --", 1)[0]
    for keyword in SHOW_KEYWORDS:
        assert keyword in said, keyword
    assert "'all' for every one of them but name" in said
    assert set(SHOW_ALL_KEYWORDS) == set(SHOW_KEYWORDS) - {"name"}


def test_the_top_level_help_is_untouched(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    body = capsys.readouterr().out
    for mode in ("running", "finished", "plot", "describe", "config", "probe"):
        assert mode in body, mode
    assert "hiding" not in body


def test_a_tail_argparse_cannot_parse_narrows_nothing():
    import click
    import typer.main
    root = typer.main.get_command(cli.app)
    parent = click.Context(root, info_name="sgpu scope")
    finished = root.get_command(parent, FINISHED)
    ctx = click.Context(finished, info_name=FINISHED, parent=parent)
    ctx.meta[cli._HELP_ARGV] = ["-D", "notanumber"]
    assert finished._inert(ctx) == frozenset()


def test_narrowing_leaves_a_formattable_usage_line(capsys):
    for argv in (["--ts"], ["--per-gpu"], ["--cpu", "--ts"], ["-j", "1", "--per-gpu"]):
        body, _ = _help_for(argv, capsys)
        assert body.startswith("Usage: sgpu scope")


_TS_HEAD = "JOBID,USER,EPOCH,TIME,NODE,GPU,GPU%,GMEM%\n"


def _ts_rows(jobids=("100",), nodes=("node01",), gpus=("0", "1", "2", "3")):
    return "".join(
        "%s,alice,%d,2020-01-01T00:%02d:00,%s,%s,%d,%d\n"
        % (j, 1000 + 60 * t, t, n, g, 90 + t, 50 + t)
        for j in jobids for n in nodes for g in gpus for t in range(3))


def _fake_ts(monkeypatch, body):
    def emit(*a, **kw):
        (kw.get("out") or sys.stdout).write(_TS_HEAD + body)
    monkeypatch.setattr(cli, "emit_timeseries", emit)


def _idle_ts_rows(jobid="1", n=90):
    return "".join("%s,alice,%d,2020-01-01T00:00:00,node01,0,0.5,50\n"
                   % (jobid, 1_000_000 + 60 * t) for t in range(n))


def _fake_ts_with_runtimes(monkeypatch, body, runtimes):
    def emit(*a, **kw):
        (kw.get("out") or sys.stdout).write(_TS_HEAD + body)
        return runtimes
    monkeypatch.setattr(cli, "emit_timeseries", emit)


def test_verify_refuses_to_grade_a_job_younger_than_the_window(monkeypatch, capsys):
    _fake_ts_with_runtimes(monkeypatch, _idle_ts_rows(),
                           {"1": job_eff.JobRuntime(5400, True)})
    main(["-j", "1", "--verify", "180m"])
    out = capsys.readouterr().out
    assert "No verdict:" in out
    assert "1h30m" in out and "3h00m" in out
    assert "Verdict:" not in out.replace("No verdict:", "")


def test_a_bare_verify_applies_the_same_floor_as_a_typed_one(monkeypatch, capsys):
    _fake_ts_with_runtimes(monkeypatch, _idle_ts_rows(),
                           {"1": job_eff.JobRuntime(5400, True)})
    main(["-j", "1", "--verify"])
    assert "No verdict:" in capsys.readouterr().out


def test_verify_grades_a_finished_job_whatever_window_was_asked_for(monkeypatch, capsys):
    _fake_ts_with_runtimes(monkeypatch, _idle_ts_rows(),
                           {"1": job_eff.JobRuntime(5400, False)})
    main(["-j", "1", "--verify", "180m"])
    assert "Verdict: wasteful" in capsys.readouterr().out


def test_verify_notices_a_series_that_went_quiet(monkeypatch, capsys):
    _fake_ts_with_runtimes(monkeypatch, _idle_ts_rows(),
                           {"1": job_eff.JobRuntime(999_999, True)})
    main(["-j", "1", "--verify", "180m"])
    out = capsys.readouterr().out
    assert "whether it is idle now is not measured" in out


_SM_ACT_HEAD = "JOBID,USER,EPOCH,TIME,NODE,GPU,GPU%,SM_ACT%,GMEM%\n"

SM_ACT_TIMED_OUT = {"1": {"SM_ACT%": "the SM_ACT% range query failed: query timed out"}}


def _fake_ts_failing(monkeypatch, failed, smact=""):
    """A finished job idle in GPU%, its SM_ACT% column ``smact`` in every row, blank when its
    query failed as ``failed`` says, which the fetch hands back beside the series."""
    rows = "".join("1,alice,%d,2020-01-01T00:00:00,node01,0,0.5,%s,50\n"
                   % (1_000_000 + 60 * t, smact) for t in range(90))

    def emit(*a, **kw):
        (kw.get("out") or sys.stdout).write(_SM_ACT_HEAD + rows)
        kw["failed"].update(failed)
        return {"1": job_eff.JobRuntime(5400, False)}
    monkeypatch.setattr(cli, "emit_timeseries", emit)


def test_verify_withholds_the_verdict_when_a_query_it_reads_failed(monkeypatch, capsys):
    _fake_ts_failing(monkeypatch, {})
    main(["-j", "1", "--verify", "180m"])
    assert "Verdict: wasteful" in capsys.readouterr().out
    _fake_ts_failing(monkeypatch, SM_ACT_TIMED_OUT)
    main(["-j", "1", "--verify", "180m"])
    out = capsys.readouterr().out
    assert ("No verdict: the SM_ACT% range query failed: query timed out. A metric whose query "
            "failed is unknown, not absent") in out
    assert "Verdict: wasteful" not in out


def test_eff_shows_a_job_whose_query_failed_as_no_data(monkeypatch, capsys):
    _fake_ts_failing(monkeypatch, {})
    main(["-j", "1", "--ts", "180m", "--eff", "all"])
    assert "wasteful (" in capsys.readouterr().out
    _fake_ts_failing(monkeypatch, SM_ACT_TIMED_OUT)
    main(["-j", "1", "--ts", "180m", "--eff", "all"])
    out = capsys.readouterr().out
    assert "no-data (a query failed)  1 jobs" in out
    assert "wasteful (" not in out


INVALID_SM_ACT = pytest.mark.parametrize("smact", ["140737488355328", "5000.0", "-1.0"],
                                         ids=["sentinel", "over-1000", "negative"])


@INVALID_SM_ACT
def test_verify_withholds_the_verdict_when_every_reading_of_a_voting_metric_is_invalid(
        monkeypatch, capsys, smact):
    _fake_ts_failing(monkeypatch, {}, smact)
    main(["-j", "1", "--verify", "180m"])
    out = capsys.readouterr().out
    assert ("No verdict: every SM_ACT% reading is invalid. A metric whose query failed is "
            "unknown, not absent, as is one with no valid reading") in out
    assert "Verdict: wasteful" not in out


@INVALID_SM_ACT
def test_eff_shows_a_job_whose_voting_metric_has_no_valid_reading_as_no_data(monkeypatch,
                                                                            capsys, smact):
    _fake_ts_failing(monkeypatch, {}, smact)
    main(["-j", "1", "--ts", "180m", "--eff", "all"])
    out = capsys.readouterr().out
    assert "no-data (no valid reading)  1 jobs" in out
    assert "wasteful (" not in out


class _IdleSeries:
    """A card idle in GPU% at every step it is asked for, whose SM_ACT% series reads
    ``smact`` at each step; with ``smact`` None no series answers for SM_ACT%."""

    def __init__(self, smact):
        self.smact = smact

    def query_range(self, query, start, end, step, timeout=None):
        if "DCGM_FI_PROF_SM_ACTIVE" in query:
            reading = self.smact
        elif "nvidia_gpu_duty_cycle" in query or "DCGM_FI_DEV_GPU_UTIL" in query:
            reading = "0"
        else:
            return []
        if reading is None:
            return []
        return [{"metric": {"UUID": "U0", "uuid": "U0"},
                 "values": [[at, reading] for at in range(int(start), int(end) + 1, step)]}]


class _IdleFinished(_IdleSeries):
    sampling_period = 60

    def query(self, query, at, timeout=None):
        return [{"metric": {"uuid": "U0", "host": "node01:9400", "minor_number": "0"}}]


class _IdleRunning(_IdleSeries, _RunningClient):
    pass


def _idle_finished_job(monkeypatch, gpu_record, smact):
    record = dataclasses.replace(gpu_record, start=1_000_000, end=1_005_400, duration=5400)
    monkeypatch.setattr(select_mod, "select_jobs", lambda sel, t: (["100"], "x"))
    monkeypatch.setattr(select_mod, "fetch", lambda i, t, **_kw: {"100": record})
    monkeypatch.setattr(select_mod, "client_from_config",
                        lambda cfg, timeout: _IdleFinished(smact))


def _sm_act_cells(text):
    _columns, rows = _csvtable.read(text.splitlines())
    return {row["SM_ACT%"] for row in rows}


def _view_summary(argv, capsys):
    from sgpu.view import show

    assert show.main(["--summary"] + argv) == 0
    return capsys.readouterr().out


NOT_A_NUMBER = pytest.mark.parametrize("smact", ["NaN", "+Inf", "n/a"],
                                       ids=["nan", "inf", "text"])


@NOT_A_NUMBER
def test_a_finished_job_whose_sm_act_is_never_a_number_is_never_graded(
        monkeypatch, capsys, tmp_path, gpu_record, smact):
    _idle_finished_job(monkeypatch, gpu_record, smact)
    main(["-j", "100", "--ts", "180m", "--csv"])
    capture = tmp_path / "capture.csv"
    capture.write_text(capsys.readouterr().out)
    assert _sm_act_cells(capture.read_text()) == {"nan"}
    main(["-j", "100", "--ts", "180m", "--eff", "all"])
    out = capsys.readouterr().out
    assert "no-data (no valid reading)  1 jobs" in out and "wasteful (" not in out
    main(["-j", "100", "--verify", "180m"])
    out = capsys.readouterr().out
    assert "No verdict: every SM_ACT% reading is invalid." in out
    assert "Verdict: wasteful" not in out
    for argv in (["--from", str(capture)], ["--finished", "-j", "100"]):
        out = _view_summary(argv, capsys)
        assert "no-data (no valid reading)" in out and "wasteful" not in out


def test_a_finished_job_without_an_sm_act_series_is_graded_on_its_other_metrics(
        monkeypatch, capsys, tmp_path, gpu_record):
    _idle_finished_job(monkeypatch, gpu_record, None)
    main(["-j", "100", "--ts", "180m", "--csv"])
    capture = tmp_path / "capture.csv"
    capture.write_text(capsys.readouterr().out)
    assert _sm_act_cells(capture.read_text()) == {""}
    main(["-j", "100", "--ts", "180m", "--eff", "all"])
    out = capsys.readouterr().out
    assert "wasteful (" in out and "no-data" not in out
    main(["-j", "100", "--verify", "180m"])
    assert "Verdict: wasteful" in capsys.readouterr().out
    for argv in (["--from", str(capture)], ["--finished", "-j", "100"]):
        out = _view_summary(argv, capsys)
        assert "wasteful" in out and "no-data" not in out


@NOT_A_NUMBER
def test_a_running_job_whose_sm_act_is_never_a_number_is_never_graded(monkeypatch, capsys,
                                                                      smact):
    monkeypatch.setattr(select_mod, "fetch_jobs", lambda sel, timeout: dict(_LIVE_JOB))
    monkeypatch.setattr(select_mod, "client_from_config",
                        lambda cfg, timeout: _IdleRunning(smact))
    main(["running", "-j", "100_6", "--ts", "30m", "--csv"])
    assert _sm_act_cells(capsys.readouterr().out) == {"nan"}
    main(["running", "-j", "100_6", "--ts", "30m", "--eff", "all"])
    out = capsys.readouterr().out
    assert "no-data (no valid reading)  1 jobs" in out and "wasteful (" not in out
    out = _view_summary(["-j", "100_6"], capsys)
    assert "no-data (no valid reading)" in out and "wasteful" not in out


def test_eff_refuses_to_grade_a_job_younger_than_the_window(monkeypatch, capsys):
    _fake_ts_with_runtimes(monkeypatch, _idle_ts_rows(),
                           {"1": job_eff.JobRuntime(5400, True)})
    main(["-j", "1", "--ts", "180m", "--eff", "all"])
    assert "no-data" in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["--plot-ts", "--plot_ts"])
def test_plot_ts_is_the_timeseries_plus_a_chart(flag):
    args = cli.parse_argv([flag])
    assert args.plot_ts is True


@needs_plotext
def test_plot_ts_charts_instead_of_writing_the_csv(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows())
    main(["-j", "1", "--plot_ts"])
    out = capsys.readouterr().out
    assert "JOBID,USER" not in out
    assert "┤" in out and "GPU%" in out


@needs_plotext
def test_plot_ts_takes_its_column_count_from_the_data(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "210")
    _fake_ts(monkeypatch, _ts_rows(gpus=("0", "1", "2", "3")))
    main(["-j", "1", "--plot_ts"])
    titles = [ln for ln in capsys.readouterr().out.splitlines() if "gpu0" in ln]
    assert titles and all(("gpu%d" % g) in titles[0] for g in range(4))


@needs_plotext
def test_plot_ts_narrows_the_columns_to_the_terminal(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "100")
    _fake_ts(monkeypatch, _ts_rows(gpus=("0", "1", "2", "3")))
    main(["-j", "1", "--plot_ts"])
    titles = [ln for ln in capsys.readouterr().out.splitlines() if "gpu0" in ln]
    assert "gpu3" not in titles[0]


def test_plot_ts_needs_a_nodename_when_the_job_spanned_nodes(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01", "node02")))
    with pytest.raises(SystemExit):
        main(["-j", "1", "--plot_ts"])
    err = capsys.readouterr().err
    assert "node01, node02" in err and "--nodename" in err


@needs_plotext
def test_plot_ts_needs_no_nodename_for_a_single_node_job(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01",)))
    main(["-j", "1", "--plot_ts"])
    assert "┤" in capsys.readouterr().out


@needs_plotext
def test_the_overlay_needs_no_nodename_because_each_node_is_a_row(monkeypatch, capsys):
    monkeypatch.setenv("COLUMNS", "200")
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01", "node02")))
    main(["-j", "1", "--plot_ts_overlay"])
    out = capsys.readouterr().out
    assert "┤" in out
    assert [ln.strip() for ln in out.splitlines()].count("node01") == 1
    assert [ln.strip() for ln in out.splitlines()].count("node02") == 1
    assert "2 nodes" in out


def test_the_overlay_still_refuses_several_jobs(monkeypatch, capsys):
    rows = _ts_rows(nodes=("node01",))
    _fake_ts(monkeypatch, rows.replace("100,alice", "101,alice", 1))
    with pytest.raises(SystemExit):
        main(["-j", "1", "--plot_ts_overlay"])
    assert "charts one job" in capsys.readouterr().err


def test_the_overlay_folds_into_plot_ts_so_its_guards_apply(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01",)))
    with pytest.raises(SystemExit):
        main(["-j", "1", "--plot_ts_overlay", "--csv"])
    assert "--plot_ts_overlay draws a chart" in capsys.readouterr().err


@needs_plotext
def test_plot_ts_charts_every_metric_by_default(monkeypatch, capsys):
    header = "JOBID,USER,EPOCH,TIME,NODE,GPU,GPU%,GMEM%,ENGINE%\n"
    body = "".join(
        "100,alice,%d,2020-01-01T00:%02d:00,node01,%s,%d,%d,%d\n"
        % (1000 + 60 * t, t, g, 90 + t, 50 + t, 30 + t)
        for g in ("0", "1", "2", "3") for t in range(3))

    def emit(*a, **kw):
        (kw.get("out") or sys.stdout).write(header + body)
    monkeypatch.setattr(cli, "emit_timeseries", emit)

    main(["-j", "1", "--plot_ts"])
    assert "ENGINE%" in capsys.readouterr().out

    main(["-j", "1", "--all-metrics", "--plot_ts"])
    assert "ENGINE%" in capsys.readouterr().out


def test_cpu_ts_no_longer_says_it_does_not_apply(monkeypatch, capsys):
    _fake_ts(monkeypatch, "")
    main(["-j", "1", "--cpu", "--ts"])
    assert "does not apply" not in capsys.readouterr().err


def test_cpu_and_dcgm_together_no_longer_conflict(monkeypatch, capsys):
    _fake_ts(monkeypatch, "")
    main(["-j", "1", "--cpu", "--all-metrics", "--ts"])
    assert "does not apply" not in capsys.readouterr().err


@pytest.mark.parametrize("flags,expect_combined,expect_specs_name", [
    ([], True, "key"),
    (["--cpu"], False, "default"),
    (["--all-metrics"], False, "all"),
    (["--cpu", "--all-metrics"], False, "all"),
    (["--gpu"], False, "key"),
    (["--gpu", "--all-metrics"], False, "all"),
])
def test_ts_view_resolution_truth_table(monkeypatch, flags, expect_combined, expect_specs_name):
    captured = {}

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        captured["specs"] = specs
        captured["combined"] = options.combined

    monkeypatch.setattr(cli, "emit_timeseries", emit)
    main(["-j", "1", "--ts"] + flags)
    assert captured["combined"] == expect_combined
    active = dcgm.catalog()
    expected = {"key": active.key_specs, "all": active.all_specs,
                "default": [s for s in active.all_specs if s in active.default_specs
                            or s in dcgm.default_view("summary")]}[expect_specs_name]
    if expect_specs_name == "default":
        expected = [s for s in expected if s.key not in dcgm.PEAK_OF]
        assert "TEMP_C" in [s.header for s in captured["specs"]]
        assert "TEMPmax_C" not in [s.header for s in captured["specs"]]
    assert captured["specs"] == list(expected)


def _two_table_config():
    from sgpu.scope import config as config_module
    return dataclasses.replace(
        config_module.get_config(),
        thresholds=config_module.Thresholds(by_metric={"CPU%": {"wasteful": 5.0}}),
        timeslice_thresholds=config_module.Thresholds(by_metric={"CPU%": {"wasteful": 8.0}}))


@pytest.mark.parametrize("argv,expected", [
    (["-j", "1"], 5.0),
    (["-j", "1", "--ts"], 8.0),
    (["-j", "1", "--ts", "30m"], 8.0),
    (["-j", "1", "--plot_ts"], 8.0),
    (["-j", "1", "--ts", "--eff"], 8.0),
    (["-j", "1", "--ts", "--stats"], 8.0),
])
def test_each_view_is_graded_by_its_own_table(monkeypatch, argv, expected):
    from sgpu.scope import config as config_module
    config_module.set_config(_two_table_config())
    captured = {}

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        captured["options"] = options

    class FakeRenderer:
        def __init__(self, context, options, **kw):
            captured["options"] = options

        def add(self, *a, **kw):
            pass

        def finish(self):
            pass

    monkeypatch.setattr(cli, "emit_timeseries", emit)
    monkeypatch.setattr(cli, "SummaryRenderer", FakeRenderer)
    monkeypatch.setattr(cli, "resolve",
                        lambda *a, **kw: select_mod.Resolved(context=[], chunks=[]))
    for stage in ("_plot_timeseries", "_eff_timeseries", "_stats_timeseries"):
        monkeypatch.setattr(cli, stage, lambda *a, **kw: None)
    main(argv)
    assert captured["options"].thresholds.edge("wasteful", "CPU%") == expected


def test_plot_ts_refuses_several_jobs(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(jobids=("100", "101")))
    with pytest.raises(SystemExit):
        main(["finished", "-D", "1", "--plot_ts"])
    err = capsys.readouterr().err
    assert "one job" in err and "100, 101" in err and "-j JOBID" in err


def test_plot_ts_and_csv_contradict(capsys):
    with pytest.raises(SystemExit):
        main(["-j", "1", "--plot_ts", "--csv"])
    assert "drop --csv" in capsys.readouterr().err


@pytest.mark.parametrize("other", ["--ts", "--per-gpu"])
def test_plot_ts_is_exclusive_with_the_other_granularities(other):
    with pytest.raises(SystemExit):
        cli.parse_argv(["--plot-ts", other])


def test_plot_ts_help_hides_what_it_rules_out(capsys):
    _, hidden = _help_for(["-j", "1", "--plot-ts"], capsys)
    assert {"--csv", "--ts", "--per-gpu"} <= set(hidden)
    assert "--nodename" not in hidden


@pytest.mark.parametrize("spec,seconds", [
    ("30s", 30), ("90m", 5400), ("1h", 3600), ("2d", 172800),
])
def test_the_ts_window_is_a_duration(spec, seconds):
    args = cli.parse_argv(["--ts", spec])
    assert cli._ts_window(args) == seconds


def test_no_window_means_the_whole_run():
    args = cli.parse_argv(["--ts"])
    assert args.ts is True and cli._ts_window(args) is None


def _reclaimed(argv):
    return cli.reclaim_jobid_after_ts(cli.parse_argv(argv))


def test_a_jobid_written_after_ts_is_still_a_jobid(capsys):
    args = _reclaimed(["--ts", "36441613"])
    assert args.jobids == ("36441613",) and args.ts is True
    assert cli._ts_window(args) is None
    assert "as a job ID" in capsys.readouterr().err


@pytest.mark.parametrize("jobid", ["36441613", "36609689_1", "100.batch"])
def test_array_tasks_and_steps_are_reclaimed_too(jobid, capsys):
    args = _reclaimed(["--ts", jobid])
    assert args.jobids == (jobid,)


@pytest.mark.parametrize("value", spelled("36441613") + spelled("36609689_1"), ids=ascii)
def test_digits_other_than_ascii_after_ts_are_no_jobid(value, capsys):
    args = _reclaimed(["--ts", value])
    assert args.jobids == () and args.ts == value
    assert capsys.readouterr().err == ""


def test_a_window_is_not_mistaken_for_a_jobid(capsys):
    args = _reclaimed(["--ts", "1h"])
    assert args.jobids == () and cli._ts_window(args) == 3600
    assert capsys.readouterr().err == ""


def test_an_unparseable_window_says_what_a_window_looks_like():
    args = cli.parse_argv(["--ts", "abc"])
    with pytest.raises(ScopeError) as exc:
        cli._ts_window(args)
    assert "duration with a unit" in str(exc.value) and "1h" in str(exc.value)


def test_plot_ts_takes_the_same_window():
    args = cli.parse_argv(["--plot_ts", "1h"])
    assert cli._ts_window(args) == 3600


def test_the_window_reaches_the_emitter(monkeypatch):
    captured = {}
    monkeypatch.setattr(cli, "emit_timeseries",
                        lambda *a, **kw: captured.setdefault("options", a[-1]))
    main(["-j", "1", "--ts", "1h"])
    assert captured["options"].window == 3600


@needs_plotext
def test_the_chart_says_which_window_it_is_showing(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows())
    main(["-j", "1", "--plot_ts", "1h"])
    assert "last 1h" in capsys.readouterr().out


def test_stats_summarizes_instead_of_writing_the_csv(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(gpus=("0",)))
    main(["-j", "1", "--ts", "--stats"])
    out = capsys.readouterr().out
    assert "JOBID,USER" not in out
    assert "MEAN" in out and "GPU%" in out


def test_stats_needs_a_timeseries(capsys):
    with pytest.raises(SystemExit):
        main(["-j", "1", "--stats"])
    assert "add --ts" in capsys.readouterr().err


@needs_plotext
def test_stats_is_redundant_with_plot_ts(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(gpus=("0",)))
    main(["-j", "1", "--plot_ts", "--stats"])
    assert "already prints" in capsys.readouterr().err


def test_stats_composes_with_the_window(monkeypatch, capsys):
    captured = {}

    def emit(*a, **kw):
        captured["options"] = a[-1]
        kw["out"].write(_TS_HEAD + _ts_rows(gpus=("0",)))

    monkeypatch.setattr(cli, "emit_timeseries", emit)
    main(["-j", "1", "--ts", "30m", "--stats"])
    assert captured["options"].window == 1800
    assert "MEAN" in capsys.readouterr().out


@pytest.mark.parametrize("argv,level", [
    (["--stats"], "gpu"),
    (["--stats", "node"], "node"),
    (["--stats", "job"], "job"),
])
def test_the_stats_level_is_the_flags_own_value(argv, level):
    assert cli.parse_argv(argv).stats == level


def test_an_unknown_stats_level_is_rejected():
    for bad in (["--stats", "socket"], ["--stats", "12345"]):
        with pytest.raises(SystemExit):
            cli.parse_argv(bad)


@pytest.mark.parametrize("argv,lead", [
    (["--stats"], "NODE:GPU"), (["--stats", "node"], "NODE"),
    (["--stats", "job"], "JOBID"),
])
def test_each_level_renders_through_the_ts_path(argv, lead, monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01", "node02"), gpus=("0", "1")))
    main(["-j", "1", "--ts"] + argv)
    assert capsys.readouterr().out.splitlines()[0].split()[0] == lead


def test_a_stats_level_still_needs_a_timeseries(capsys):
    with pytest.raises(SystemExit):
        main(["-j", "1", "--stats", "node"])
    assert "add --ts" in capsys.readouterr().err


def test_eff_groups_the_jobs(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(jobids=("100", "101"), nodes=("node01",), gpus=("0",)))
    main(["-p", "kempner", "-a", "--ts", "10m", "--eff"])
    out = capsys.readouterr().out
    assert "by best of" in out and "jobs" in out
    assert "JOBID,USER,EPOCH" not in out


def test_eff_defaults_to_the_job_as_the_unit(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01", "node02"), gpus=("0", "1")))
    main(["-j", "1", "--ts", "--eff"])
    assert "1 jobs" in capsys.readouterr().out


def test_eff_can_group_nodes_instead(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01", "node02"), gpus=("0", "1")))
    main(["-j", "1", "--ts", "--eff", "--stats", "node"])
    assert "2 nodes" in capsys.readouterr().out


def test_eff_needs_a_timeseries(capsys):
    with pytest.raises(SystemExit):
        main(["-j", "1", "--eff"])
    assert "add --ts" in capsys.readouterr().err


def test_the_good_jobs_are_listed_by_the_flags_own_value(capsys, monkeypatch):
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01",), gpus=("0",)))
    main(["-j", "1", "--ts", "--eff", "all"])
    assert "by best of" in capsys.readouterr().out


def test_an_unknown_eff_value_is_rejected(capsys):
    with pytest.raises(SystemExit):
        main(["-j", "1", "--ts", "--eff", "everything"])
    assert "takes no value, or 'all'" in capsys.readouterr().err


@pytest.mark.parametrize("argv,hidden", [
    (["running"], {"--stats", "--eff"}),
    (["--ts"], {"--csv"}),
    (["--plot-ts"], {"--stats", "--eff"}),
])
def test_the_narrowed_help_hides_the_summarizers_that_would_not_run(argv, hidden, capsys):
    _, shown = _help_for(argv, capsys)
    assert hidden <= set(shown), (hidden - set(shown), shown)


def test_csv_is_hidden_under_a_plain_ts_but_not_under_stats(capsys):
    _, plain = _help_for(["--ts"], capsys)
    assert "--csv" in set(plain)
    _, with_stats = _help_for(["--ts", "--stats"], capsys)
    assert "--csv" not in set(with_stats)


def test_stats_csv_really_does_emit_csv(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(nodes=("node01",), gpus=("0",)))
    main(["-j", "1", "--ts", "--stats", "--csv"])
    assert capsys.readouterr().out.splitlines()[0].startswith("NODE:GPU,METRIC,")


@needs_plotext
def test_eff_with_plot_ts_says_it_is_ignored(monkeypatch, capsys):
    _fake_ts(monkeypatch, _ts_rows(gpus=("0",)))
    main(["-j", "1", "--plot_ts", "--eff"])
    assert "ignoring --eff" in capsys.readouterr().err


def test_the_default_window_and_state_come_from_config(monkeypatch):
    from sgpu.scope import config as config_module
    config_module.set_config(dataclasses.replace(
        config_module.get_config(),
        defaults=config_module.Defaults(workers=8, timeout=60.0,
                                        days=7, state="all")))
    request = _request_for(["finished"], monkeypatch)
    assert request.days == 7 and request.state == "all"


def test_an_explicit_flag_still_beats_the_config(monkeypatch):
    from sgpu.scope import config as config_module
    config_module.set_config(dataclasses.replace(
        config_module.get_config(),
        defaults=config_module.Defaults(workers=8, timeout=60.0,
                                        days=7, state="all")))
    request = _request_for(["finished", "-D", "2", "-t", "failed"], monkeypatch)
    assert request.days == 2 and request.state == "failed"


def test_each_view_gets_its_configured_metric_list(monkeypatch):
    from sgpu.scope import config as config_module
    from sgpu.scope.dcgm import specs_named
    config_module.set_config(dataclasses.replace(
        config_module.get_config(),
        metrics=config_module.Metrics(
            summary=tuple(specs_named(["gpu", "sm_act", "mem", "memtot"])),
            timeseries=tuple(specs_named(["gpu", "occ"])),
            extended=tuple(specs_named(["gpu", "temp", "mem", "memtot"])))))
    captured = {}

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        captured["ts"] = [s.header for s in specs]

    class FakeRenderer:
        def __init__(self, context, options, **kw):
            captured["summary"] = [s.header for s in kw.get("specs") or []]

        def add(self, *a, **kw):
            pass

        def finish(self):
            pass

    monkeypatch.setattr(cli, "emit_timeseries", emit)
    monkeypatch.setattr(cli, "SummaryRenderer", FakeRenderer)
    monkeypatch.setattr(cli, "resolve",
                        lambda *a, **kw: select_mod.Resolved(context=[], chunks=[]))

    main(["-j", "1", "--ts"])
    assert captured["ts"] == ["GPU%", "OCC%"]
    main(["-j", "1"])
    assert "SM_ACT%" in captured["summary"] and "TENSOR%" not in captured["summary"]
    main(["-j", "1", "--all-metrics"])
    assert "TEMP_C" in captured["summary"] and "SM_ACT%" not in captured["summary"]


def test_the_series_take_the_host_metrics_of_the_timeseries_view(monkeypatch, tmp_path):
    path = tmp_path / "c.toml"
    path.write_text('[metrics]\nsummary = ["gpu", "cpu"]\n'
                    'timeseries = ["gpu", "cpu_user"]\n')
    captured = {}

    def emit(request, cfg, timeout, workers, specs, step, options, out=None, failed=None):
        captured["ts"] = [s.header for s in options.cgroup_specs]
        return {}

    def resolve(*args, **kwargs):
        captured["summary"] = [s.header for s in kwargs["host_specs"]]
        return select_mod.Resolved(context=[], chunks=[])

    monkeypatch.setattr(cli, "emit_timeseries", emit)
    monkeypatch.setattr(cli, "resolve", resolve)
    monkeypatch.setattr(cli, "_verify_series", lambda *a, **kw: None)
    for argv in (["--ts"], ["--verify"]):
        captured.clear()
        main(["-c", str(path), "-j", "1"] + argv)
        assert captured["ts"] == ["CPU_USER%"], argv
    main(["-c", str(path), "-j", "1"])
    assert captured["summary"] == ["CPU%"]


def test_a_comma_in_a_jobid_is_caught_and_points_at_gpuid(capsys):
    with pytest.raises(SystemExit):
        main(["-j", "123", "--plot_ts", "--gpu", "0,1"])
    err = capsys.readouterr().err
    assert "not a job ID" in err and "--gpuid 0,1" in err

    with pytest.raises(SystemExit):
        main(["123,456"])
    err = capsys.readouterr().err
    assert "not a job ID" in err and "--gpuid" not in err


def test_config_shows_the_endpoint_redacted(monkeypatch, capsys):
    secret = "glc_configleaktoken"
    monkeypatch.setenv("SGPU_SCOPE_PROM_URL",
                       "https://123456:%s@prom.grafana.net/api/prom" % secret)
    main(["config"])
    out = capsys.readouterr().out
    assert secret not in out
    assert "***@prom.grafana.net/api/prom" in out
    assert "$SGPU_SCOPE_PROM_URL" in out
    assert "scrape" in out


def test_config_never_prints_a_credential_with_reserved_characters(tmp_path, capsys):
    creds = tmp_path / "prom_creds"
    creds.write_text("123456:glc_sentinel/with:reserved%chars\n")
    creds.chmod(0o600)
    scope_toml = tmp_path / "scope.toml"
    scope_toml.write_text('[prometheus]\nurl = "https://prom.example.org/api/prom"\n'
                          'credentials_file = "prom_creds"\n')
    main(["config", "--config", str(scope_toml)])
    out = capsys.readouterr()
    assert "glc_sentinel" not in out.out + out.err
    assert "prometheus:  https://***@prom.example.org/api/prom" in out.out


def test_config_never_prints_the_credential_of_a_schemeless_endpoint(monkeypatch, capsys):
    monkeypatch.setenv("SGPU_SCOPE_PROM_URL", "123456:glc_sentinel/part@prom.example.org")
    main(["config"])
    out = capsys.readouterr()
    assert "glc_sentinel" not in out.out + out.err
    assert "***@prom.example.org" in out.out
    assert "not an http:// or https:// URL" in out.out


def test_force_color_is_the_mirror_of_no_color(monkeypatch):
    args = argparse.Namespace(csv=False, no_color=False)

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    assert cli._want_color(args) is False

    monkeypatch.setenv("FORCE_COLOR", "1")
    assert cli._want_color(args) is True

    monkeypatch.setenv("NO_COLOR", "1")
    assert cli._want_color(args) is False

    monkeypatch.delenv("NO_COLOR")
    assert cli._want_color(argparse.Namespace(csv=True, no_color=False)) is False
    assert cli._want_color(argparse.Namespace(csv=False, no_color=True)) is False


def test_the_startup_path_does_not_import_the_network_stack():
    import subprocess
    import sys

    code = ("import sys; import sgpu.scope.cli; "
            "print(' '.join(sorted(m for m in ('requests', 'urllib3', "
            "'importlib.metadata') if m in sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True, env=child_env.environment()).stdout.strip()
    assert out == "", "startup imports %s -- keep these off the import path" % out


def test_version_still_prints_and_pulls_the_metadata_then():
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-c", "from sgpu.scope.cli import main; main(['--version'])"],
        capture_output=True, text=True, env=child_env.environment())
    printed = (out.stdout + out.stderr).strip()
    assert printed.startswith("sgpu "), printed
    assert printed.split()[1][0].isdigit(), printed


def _probe(argv):
    from sgpu.scope.cli import _reclaim_probe_target
    args = cli.parse_argv(["probe"] + list(argv))
    _reclaim_probe_target(args)
    return args


def test_a_probe_target_beside_its_flag_is_unchanged():
    args = _probe(["--coverage", "kempner", "--full"])
    assert args.coverage == "kempner" and args.full and args.target is None


def test_a_probe_target_after_another_flag_is_handed_back():
    args = _probe(["--coverage", "--full", "kempner"])
    assert args.coverage == "kempner" and args.full and args.target is None


def test_the_two_orderings_agree():
    beside = _probe(["--coverage", "kempner", "--full"])
    after = _probe(["--coverage", "--full", "kempner"])
    assert (beside.coverage, beside.full) == (after.coverage, after.full)


def test_a_trailing_target_reaches_the_other_checks_too():
    assert _probe(["--metrics", "--full", "123"]).metrics == "123"
    assert _probe(["--toml", "--full", "123"]).toml == "123"


def test_a_target_with_no_check_names_the_checks_it_could_have_meant():
    with pytest.raises(ScopeError) as exc:
        _probe(["kempner"])
    assert "names nothing on its own" in str(exc.value)
    assert "--coverage kempner" in str(exc.value)


def test_two_bare_checks_refuse_to_guess():
    with pytest.raises(ScopeError) as exc:
        _probe(["--metrics", "--coverage", "--full", "kempner"])
    assert "could belong to" in str(exc.value)
    assert "--coverage" in str(exc.value) and "--metrics" in str(exc.value)


def test_a_bare_check_with_no_target_is_left_alone():
    args = _probe(["--coverage", "--full"])
    assert args.coverage == "" and args.target is None


def test_handle_probe_actually_reclaims_the_target(monkeypatch):
    from sgpu.scope import probe as probe_mod
    seen = {}

    def fake_run(out, cfg, config_path, timeout, **kw):
        seen.update(kw)
        return 0

    monkeypatch.setattr(probe_mod, "run", fake_run)
    main(["probe", "--coverage", "--full", "kempner"])
    assert seen["coverage"] == "kempner"
    assert seen["full"] is True


@pytest.mark.parametrize("argv", (["--init", "--metrics", "12345"],
                                  ["--metrics", "12345", "--init"]))
def test_init_takes_its_job_through_metrics(argv, monkeypatch):
    from sgpu.scope import probe as probe_mod
    seen = {}

    def fake_run(out, cfg, config_path, timeout, **kw):
        seen.update(kw)
        return 0

    monkeypatch.setattr(probe_mod, "run", fake_run)
    main(["probe"] + argv)
    assert seen["init"] is True and seen["jobid"] == "12345"


@pytest.mark.parametrize("argv", (["--init", "--full"], ["--full", "--init", "--metrics", "1"]))
def test_full_is_refused_with_init_rather_than_ignored(argv, monkeypatch, capsys):
    from sgpu.scope import probe as probe_mod

    def never(*a, **k):
        raise AssertionError("probe ran although its flags were refused")

    monkeypatch.setattr(probe_mod, "run", never)
    with pytest.raises(SystemExit):
        main(["probe"] + argv)
    err = capsys.readouterr().err
    assert "--full adds detail to --metrics and --coverage" in err
    assert "sgpu scope config --example" in err


def test_a_bare_job_after_init_names_the_form_that_takes_it():
    with pytest.raises(ScopeError) as exc:
        _probe(["--init", "12345"])
    assert "sgpu scope probe --init --metrics 12345" in str(exc.value)


def test_the_three_levels_are_mutually_exclusive():
    for pair in (["--per-job", "--per-node"], ["--per-node", "--per-gpu"],
                 ["--per-job", "--per-gpu"]):
        with pytest.raises(SystemExit):
            cli.parse_argv(pair)


def test_per_job_is_the_default_and_nameable():
    bare = cli.parse_argv([])
    named = cli.parse_argv(["--per-job"])
    assert not bare.per_node and not bare.per_gpu
    assert named.per_job and not named.per_node and not named.per_gpu


def test_per_node_narrows_the_help_like_per_gpu_does():
    from sgpu.scope.cli import _inert_dests
    args = dataclasses.replace(cli.parse_argv(["--per-node"]), explicit_mode=False)
    inert = _inert_dests(args)
    assert "ts" in inert and "plot_ts" in inert
    assert "nodename" not in inert


def test_verify_requires_named_jobs(capsys):
    with pytest.raises(SystemExit):
        main(["finished", "-D", "1", "--verify"])
    err = capsys.readouterr().err
    assert "--verify checks the jobs you name" in err
    assert "-j JOBID" in err


def test_verify_takes_a_window_through_the_same_machinery_as_ts(capsys):
    from sgpu.scope.cli import _ts_window
    assert _ts_window(_reclaimed(["--verify", "2h"])) == 7200
    reclaimed = _reclaimed(["--verify", "30012345"])
    assert reclaimed.jobids == ("30012345",) and reclaimed.verify is True
    assert "as a job ID" in capsys.readouterr().err


def _window_for(argv):
    from sgpu.scope.cli import _ts_window
    return _ts_window(_reclaimed(argv))


def test_a_bare_verify_or_eff_looks_back_over_the_verdict_window():
    three_hours = parse_duration(config.DEFAULT_VERDICT_WINDOW)
    assert _window_for(["--verify"]) == three_hours
    assert _window_for(["--ts", "--eff"]) == three_hours


def test_an_explicit_window_still_wins():
    assert _window_for(["--verify", "30m"]) == 1800
    assert _window_for(["--ts", "30m", "--eff"]) == 1800


def test_a_bare_ts_still_means_the_whole_run():
    assert _window_for(["--ts"]) is None
    assert _window_for(["--plot-ts"]) is None
    assert _window_for(["--ts", "--stats"]) is None


def test_the_help_says_which_bare_flags_fall_back_to_the_verdict_window(capsys):
    body = _flat(_help_text(["-j", "1", "--help-all"], capsys))
    default = "[defaults] verdict_window of the config (%s unless set)" % (
        config.DEFAULT_VERDICT_WINDOW)
    assert ("Takes an optional window, the last part of the run to judge: a whole number and "
            "a unit (s, m, h or d), such as 90m or 2h. Without one, the window is %s, not the "
            "whole run" % default) in body
    assert ("Takes an optional window, a whole number and a unit (s, m, h or d): '--ts 1h' is "
            "the last hour of the run. Without one, the series covers the whole run, except "
            "with --eff") in body
    assert ("Without a window, --ts --eff covers %s, not the whole run as a plain --ts does; "
            "give --ts one, such as --ts 6h, to grade another span" % default) in body


def test_the_verdict_window_is_configurable():
    from sgpu.scope.cli import _ts_window
    args = _reclaimed(["--verify"])
    cfg = dataclasses.replace(
        config.get_config(),
        defaults=dataclasses.replace(config.get_config().defaults,
                                     verdict_window="45m"))
    assert _ts_window(args, cfg) == 2700


def test_a_bad_verdict_window_is_a_config_error_at_load():
    with pytest.raises(ScopeError) as exc:
        config._duration("3 hours", "[defaults] verdict_window")
    assert "[defaults] verdict_window" in str(exc.value)


def test_verify_is_exclusive_with_the_other_granularities():
    for other in ("--ts", "--per-gpu", "--per-node", "--plot-ts"):
        with pytest.raises(SystemExit):
            cli.parse_argv(["--verify", other])


def test_verify_full_modifies_verify_rather_than_competing_with_it():
    args = cli.parse_argv(["--verify", "2h", "--full"])
    assert args.verify == "2h" and args.verify_full is True
    assert cli.parse_argv(["--verify", "--full"]).verify is True


def test_verify_full_without_verify_says_what_to_add(capsys):
    with pytest.raises(SystemExit):
        main(["running", "-j", "1", "--full"])
    err = capsys.readouterr().err
    assert "--full" in err and "add --verify" in err


def test_verify_full_is_hidden_where_it_would_have_raised():
    from sgpu.scope.cli import _inert_dests
    without = cli.parse_argv(["-j", "1"])
    with_it = cli.parse_argv(["-j", "1", "--verify"])
    assert "verify_full" in _inert_dests(without)
    assert "verify_full" not in _inert_dests(with_it)


def test_verify_grades_against_the_timeslice_bands():
    args = cli.parse_argv(["--verify"])
    assert args.verify is True
    assert bool(args.verify) and not args.ts


def _help_text(argv, capsys):
    with pytest.raises(SystemExit):
        main(argv)
    return capsys.readouterr().out


def _flat(text):
    return " ".join(text.split())


def test_h_is_the_summary_and_help_all_is_the_detail(capsys):
    brief = _help_text(["-j", "1", "-h"], capsys)
    full = _help_text(["-j", "1", "--help-all"], capsys)
    assert len(brief.splitlines()) < len(full.splitlines())
    assert "check one job before acting on it" in _flat(brief)
    assert "whether it is idle and wasteful" not in _flat(brief)
    assert "whether it is idle and wasteful" in _flat(full)


def test_no_flag_is_visible_in_h_but_missing_from_help_all(capsys):
    brief = _help_text(["running", "-h"], capsys)
    full = _help_text(["running", "--help-all"], capsys)
    for flag in re.findall(r"^  (--[a-z-]+|-[a-zA-Z])", brief, re.M):
        assert flag in full, flag


@pytest.mark.parametrize("argv", (["--help"], ["running", "-h"], ["running", "--help-all"],
                                 ["-j", "1", "--per-gpu", "-h"], ["probe", "-h"]))
def test_the_split_marker_never_reaches_a_terminal(argv, capsys):
    assert cli._HELP_SPLIT not in _help_text(argv, capsys)


def test_every_reporting_flag_belongs_to_an_axis():
    import click
    import typer.main
    root = typer.main.get_command(cli.app)
    parent = click.Context(root, info_name="sgpu scope")
    sub = root.get_command(parent, RUNNING)
    ctx = click.Context(sub, info_name=RUNNING, parent=parent)
    assert set(cli._AXIS_OF.values()) == set(cli.AXES), sorted(set(cli._AXIS_OF.values()))
    meta = {"help", "help_all", "_help_all_flag", "config_path", "jobids"}
    for param in sub.get_params(ctx):
        if param.name in meta or param.get_help_record(ctx) is None:
            continue
        axis = cli._AXIS_OF.get(param.name) or cli._AXIS_OF.get(
            cli._DEST_OF.get(param.name, param.name))
        assert axis in cli.AXES, "%s is in no axis" % param.name


def test_every_axis_says_what_question_it_answers():
    assert set(cli.AXES) == set(cli._AXIS_OF.values())
    for axis in cli.AXES:
        assert any(v == axis for v in cli._AXIS_OF.values()), axis


def test_the_advertised_axes_are_the_group_titles(capsys):
    body = _help_text(["running", "-h"], capsys)
    for axis in cli.AXES:
        assert "\n%s:\n" % axis in body, axis
        assert "[%s]" % axis in body, axis


def test_the_front_door_says_where_the_reporting_flags_are(capsys):
    body = _help_text(["--help"], capsys)
    assert "sgpu scope probe -h" in body
    assert "sgpu scope finished -h" in body
    assert "narrowed to what that command can use" in body


def test_narrowing_still_works_on_top_of_shortening(capsys):
    body = _help_text(["-j", "1", "--per-gpu", "-h"], capsys)
    assert "hiding" in body and "--help-all for the full list" in body
    assert "--days" not in body.split("hiding")[0]


def test_timeout_zero_lifts_only_the_slurm_limit_and_the_help_says_so(capsys):
    from sgpu.scope.prometheus import client_from_config
    base = config.get_config()
    cfg = dataclasses.replace(base, prometheus_url="http://prom.example.org:9090",
                              defaults=dataclasses.replace(base.defaults, timeout=45.0))
    assert cli._timeout(cli.parse_argv(["--timeout", "0"]), cfg) is None
    assert client_from_config(cfg, None).timeout == 45.0
    full = _flat(_help_text(["running", "--help-all"], capsys))
    assert "0 removes the limit on the Slurm commands only" in full
    assert "Prometheus calls then keep [defaults] timeout" in full


def test_a_negative_timeout_is_refused(capsys):
    with pytest.raises(SystemExit):
        main(["finished", "-D", "1", "-u", "bob", "--timeout", "-5"])
    assert "--timeout cannot be negative" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_a_timeout_that_is_not_finite_is_refused(value):
    with pytest.raises(ScopeError, match="--timeout must be a finite number of seconds"):
        cli._timeout(cli.parse_argv(["--timeout=%s" % value]), config.get_config())


def test_an_explicit_jobid_gets_no_floor_at_all():
    assert _request(jobids=["12345"]).min_elapsed == 0
    assert _request(jobids=["12345"], min_elapsed="2h").min_elapsed == 0


def test_a_windowed_selection_still_gets_the_floor():
    assert _request(mode=FINISHED).min_elapsed == 1800
    assert _request(mode=FINISHED, min_elapsed="2h").min_elapsed == 7200


def test_the_floor_reaches_the_finished_selection():
    from sgpu.scope.select import sacct_selection
    assert sacct_selection(_request(mode=FINISHED, min_elapsed="45m")).min_elapsed == 2700
    assert sacct_selection(_request(jobids=["7"], min_elapsed="45m")).min_elapsed == 0


def test_naming_min_elapsed_with_a_jobid_says_so(capsys):
    build_request(_args(jobids=["12345"], min_elapsed="2h"))
    assert "--min-elapsed" in capsys.readouterr().err


def test_the_floor_note_reports_both_sides():
    from sgpu.scope.report import elapsed_note
    note = elapsed_note(1800, 386, 539)
    assert "30m" in note and "386" in note and "539" in note
    assert "--min-elapsed 0s" in note, "the note does not say how to see the excluded jobs"


def test_the_floor_note_is_silent_when_there_is_no_floor():
    from sgpu.scope.report import elapsed_note
    assert elapsed_note(0, 12, 0) == ""


def test_the_floor_note_still_prints_when_nothing_was_excluded():
    from sgpu.scope.report import elapsed_note
    note = elapsed_note(1800, 12, 0)
    assert "30m" in note and "12" in note


def test_the_floor_note_stays_out_of_csv():
    from sgpu.scope import slurm
    slurm.reset_floor_tally()
    slurm.note_floor(True)
    slurm.note_floor(False)
    request = _request(mode=FINISHED)
    assert cli._floor_line(request, _args(csv=True)) == ""
    assert "Runtime floor" in cli._floor_line(request, _args(csv=False))


def test_the_timeseries_path_takes_the_same_floor(monkeypatch):
    from sgpu.scope import slurm
    from sgpu.scope.select import sacct_selection

    slurm.reset_floor_tally()
    monkeypatch.setattr(slurm, "run_capture",
                        lambda *a, **k: "100|COMPLETED|60\n101|COMPLETED|7200\n")
    selection = sacct_selection(_request(mode=FINISHED, min_elapsed="30m", ts="180m"))
    ids, _ = slurm.select_jobs(selection, None)
    assert ids == ["101"], "the series path reported a job under the floor"


def test_a_category_keeps_only_its_jobs_in_the_eff_triage(monkeypatch, capsys):
    _fake_ts_failing(monkeypatch, {})
    main(["-j", "1", "--ts", "180m", "--eff", "--category", "good"])
    out = capsys.readouterr().out
    assert "wasteful (" not in out and "; only good" in out
    main(["-j", "1", "--ts", "180m", "--eff", "--category", "bad"])
    assert "wasteful (" in capsys.readouterr().out


def test_a_category_filters_the_eff_csv_too(monkeypatch, capsys):
    _fake_ts_failing(monkeypatch, {})
    main(["-j", "1", "--ts", "180m", "--eff", "--csv", "--category", "good"])
    assert not any(line.startswith("1,") for line in capsys.readouterr().out.splitlines())


@pytest.mark.parametrize("argv,reason", [
    (["--eff", "--category", "wastefull"], "--category has no wastefull"),
    (["--category", "wasteful"], "only with --eff"),
])
def test_a_category_is_refused_when_unknown_or_without_eff(monkeypatch, capsys, argv, reason):
    _fake_ts_failing(monkeypatch, {})
    with pytest.raises(SystemExit) as exc:
        main(["-j", "1", "--ts", "180m"] + argv)
    assert exc.value.code == 1
    assert reason in capsys.readouterr().err


def test_verify_says_it_ignores_a_category(monkeypatch, capsys):
    _fake_ts_failing(monkeypatch, {})
    main(["-j", "1", "--verify", "180m", "--category", "bad"])
    assert "ignoring --category" in capsys.readouterr().err


def test_the_category_words_name_the_tiers():
    assert cli._categories("bad") == {"wasteful", "inefficient"}
    assert cli._categories("needs-improvement,NO-DATA") == {"needs improvement", "no-data"}
    assert cli._categories(None) == frozenset()


def test_the_floor_footer_counts_only_the_jobs_the_category_keeps():
    slurm.reset_floor_tally()
    for _ in range(5):
        slurm.note_floor(True)
    request = types.SimpleNamespace(min_elapsed=3600)
    options = types.SimpleNamespace(csv=False)
    assert "2 job(s) shown" in cli._floor_line(request, options, left_out=3)
    slurm.reset_floor_tally()


def test_max_time_takes_the_flag_then_the_config():
    defaults = config.Defaults(workers=8, timeout=60, max_time="20m")
    cfg = types.SimpleNamespace(defaults=defaults)
    assert cli._max_time(types.SimpleNamespace(max_time="10m"), cfg) == 600
    assert cli._max_time(types.SimpleNamespace(max_time="0s"), cfg) == 0
    assert cli._max_time(types.SimpleNamespace(max_time=None), cfg) == 1200
    cfg.defaults = dataclasses.replace(defaults, max_time="ten minutes")
    with pytest.raises(ScopeError, match=r"\[defaults\] max_time in the config file is invalid"):
        cli._max_time(types.SimpleNamespace(max_time=None), cfg)


def _note_args(**kw):
    values = {"no_dcgm": False, "all_users": False, "jobids": (), "jobids_opt": None}
    values.update(kw)
    return types.SimpleNamespace(**values)


def test_the_stopped_note_names_the_limit_what_it_left_out_and_the_way_on():
    limit = limits.TimeLimit(600)
    limit.leave_out(4)
    limit.unread_slices = 2
    limit.resume_from = "2026-10-29T00:00:00"
    limit.window_end = "2026-11-15T00:00:00"
    note = cli._stopped_note(limit, _note_args())
    assert "4 job(s) not measured" in note
    assert "2 day(s) of the window not read" in note
    assert "--max-time 10m" in note
    assert "-S 2026-10-29 -E 2026-11-15" in note
    assert "--no-dcgm" in note
    assert "--max-time 0s" in note


def test_the_stopped_note_offers_no_dcgm_hint_to_a_run_without_dcgm():
    assert "--no-dcgm" not in cli._stopped_note(limits.TimeLimit(600), _note_args(no_dcgm=True))


def test_the_stopped_note_suggests_a_narrower_selection():
    note = cli._stopped_note(limits.TimeLimit(600),
                             _note_args(no_dcgm=True, all_users=True, jobids=("1",)))
    assert "-u, -p or -A" in note
    assert "fewer job IDs" in note
    assert "-S" not in note


def test_the_cost_note_warns_when_the_projection_exceeds_the_limit(monkeypatch, capsys):
    monkeypatch.setattr(select_mod, "_projected_cost", lambda *args: (100, 100, 9000, 3600.0))
    monkeypatch.setattr(limits, "_LIMIT", limits.TimeLimit(1800))
    cfg = types.SimpleNamespace(max_queries_per_second=50)
    selection = slurm.Selection(user="alice", starttime="2026-08-04T00:00:00",
                                endtime="2026-08-11T00:00:00")
    select_mod._note_cost(["1"], {}, selection, [object()], cfg)
    assert "longer than --max-time 30m" in capsys.readouterr().err


def test_a_report_the_limit_stopped_says_so_and_exits_3(monkeypatch, capsys):
    def stopped(*a, **kw):
        limit = limits.current()
        assert limit.seconds == 600
        limit._end = limit._clock() - 1
        limit.leave_out(2)
        return select_mod.Resolved(context=[], chunks=[], folded=True)

    monkeypatch.setattr(cli, "resolve", stopped)
    with pytest.raises(SystemExit) as exc:
        main(["finished", "--no-dcgm", "-D", "1", "-u", "bob", "--max-time", "10m"])
    assert exc.value.code == 3
    assert "stopped at --max-time 10m: 2 job(s) not measured" in capsys.readouterr().err
    assert limits.current().seconds == 0


def test_a_running_report_ignores_the_limit(monkeypatch, capsys):
    seen = []

    def resolve(*a, **kw):
        seen.append(limits.current().seconds)
        return select_mod.Resolved(context=[], chunks=[], folded=True)

    monkeypatch.setattr(cli, "resolve", resolve)
    main(["running", "-u", "bob", "--max-time", "10m"])
    assert seen == [0]
    assert "--max-time" in capsys.readouterr().err
