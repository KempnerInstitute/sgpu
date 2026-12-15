import dataclasses
import io

import pytest

from sgpu.scope import config as config_module
from sgpu.scope import report as R
from sgpu.scope.cli import ReportOptions, _group_by
from sgpu.scope.models import JobMetrics, JobRow, Measure


@pytest.fixture
def cfg():
    return config_module.load_config(None)


def _options(cfg, **kw):
    base = dict(view="all", show_dcgm=True, color=False, thresholds=cfg.thresholds,
                time_weighted=False, worst_jobs=cfg.defaults.worst_jobs, long_running=7200)
    base.update(kw)
    return dataclasses.replace(R.RenderOptions(), **base)


def _job(jobid, user, partition, gpus, gpu_pct, cpu_pct=10.0):
    by_header = {"CPU%": Measure.reading(cpu_pct), "MEM%": Measure.reading(20.0),
                 "GPU%": Measure.reading(gpu_pct), "GMEM%": Measure.reading(50.0)}
    return JobRow(jobid=jobid, user=user, state="COMPLETED", nodes="1",
                  runtime="01:00:00", partition=partition, gpus=gpus, duration=3600,
                  cores=8 * gpus, memory=(64 << 30) * gpus, found=True,
                  gpu_model="nvidia_h100_80gb_hbm3",
                  metrics=JobMetrics(by_header=by_header, source="jobstats"))


def _render(cfg, rows, group_by=(), **kw):
    out = io.StringIO()
    renderer = R.SummaryRenderer([], _options(cfg, **kw), out,
                                 specs=list(cfg.metrics.summary), group_by=group_by)
    renderer.add(rows)
    renderer.finish()
    return out.getvalue()


def _pooled(cfg, rows, group_by, **kw):
    out = io.StringIO()
    renderer = R.SummaryRenderer([], _options(cfg, **kw), out,
                                 specs=list(cfg.metrics.summary), group_by=group_by)
    renderer.add(rows)
    renderer.finish()
    pooled = {key: child.pooled_row() for key, child in renderer._groups.items()}
    pooled[("Used:",)] = renderer.pooled_row()
    return pooled


def test_a_group_is_pooled_by_resource_not_averaged_over_jobs(cfg):
    rows = [_job("1", "alice", "kempner_h100", 64, 80.0),
            _job("2", "bob", "kempner_h100", 1, 5.0)]
    got = _pooled(cfg, rows, ("partition",))[("kempner_h100",)]
    assert got["GPU%"] == str(round((64 * 80 + 1 * 5) / 65))
    assert got["GPU%"] != str(round((80 + 5) / 2)), "a per-job mean crept in"


def test_one_group_holding_everything_equals_the_used_row(cfg):
    rows = [_job("1", "alice", "kempner_h100", 8, 70.0),
            _job("2", "bob", "kempner_h100", 32, 25.0)]
    pooled = _pooled(cfg, rows, ("partition",))
    assert pooled[("kempner_h100",)] == pooled[("Used:",)]


def test_time_weighting_reaches_the_groups_too(cfg):
    rows = [_job("1", "alice", "kempner_h100", 4, 90.0),
            _job("2", "bob", "kempner_h100", 4, 10.0)]
    rows[1] = dataclasses.replace(rows[1], duration=36000, runtime="10:00:00")
    got = _pooled(cfg, rows, ("partition",), time_weighted=True)
    want = round((4 * 3600 * 90 + 4 * 36000 * 10) / (4 * 3600 + 4 * 36000))
    assert got[("kempner_h100",)]["GPU%"] == str(want)
    assert got[("kempner_h100",)] == got[("Used:",)]


def test_the_groups_nest_parents_before_their_own_children(cfg):
    rows = [_job("1", "alice", "kempner_h100", 48, 81.0),
            _job("2", "bob", "kempner_h100", 16, 52.0),
            _job("3", "alice", "kempner_h200", 16, 41.0)]
    text = _render(cfg, rows, group_by=("partition", "user"))
    labels = [line.split()[0] for line in text.splitlines()
              if line.strip() and not line.startswith("-")
              and line.split()[0] in ("kempner_h100", "kempner_h200", "alice", "bob")]
    assert labels == ["kempner_h100", "alice", "bob", "kempner_h200", "alice"], labels


def test_the_group_column_is_wide_enough_for_the_widest_name(cfg):
    rows = [_job("1", "alice", "kempner_h100_priority", 8, 40.0),
            _job("2", "bob", "kempner_h100", 8, 40.0)]
    text = _render(cfg, rows, group_by=("partition",))
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = lines[0]
    assert header.startswith(R.GROUP_HEADER)
    at = len(header) - len(header[len(R.GROUP_HEADER):].lstrip())
    labels = ["kempner_h100_priority", "kempner_h100"]
    labels.append(next(ln.split()[0] for ln in lines if ln.split()[0].startswith("Used")))
    for name in labels:
        row = next(ln for ln in lines if ln.startswith(name))
        assert row[:at].rstrip() == name, "%r overflowed its field: %r" % (name, row[:at])


def test_a_job_with_no_partition_is_named_rather_than_blank(cfg):
    text = _render(cfg, [_job("1", "alice", "", 8, 40.0)], group_by=("partition",))
    assert "(none)" in text


def test_grouping_replaces_the_job_rows_and_keeps_the_sections(cfg):
    rows = [_job("100", "alice", "kempner_h100", 8, 70.0),
            _job("101", "bob", "kempner_h200", 8, 20.0)]
    grouped = _render(cfg, rows, group_by=("partition",))
    starts = [ln.split()[0] for ln in grouped.splitlines() if ln[:1] not in ("", " ", "-")]
    assert "100" not in starts and "101" not in starts, starts
    assert "Summary by metric" in grouped and "Average efficiency" in grouped

    listed = _render(cfg, rows)
    assert "100" in listed and "101" in listed


def test_csv_never_grows_a_group_row(cfg):
    rows = [_job("100", "alice", "kempner_h100", 8, 70.0),
            _job("101", "bob", "kempner_h200", 8, 20.0)]
    grouped = _render(cfg, rows, group_by=("partition",), csv=True, header=True)
    plain = _render(cfg, rows, csv=True, header=True)
    assert grouped == plain, "the grouped selection changed the CSV"
    assert "kempner_h100" in grouped


@pytest.mark.parametrize("kw,expected", [
    ({}, ()),
    ({"user": "alice"}, ()),
    ({"account": "lab", "all_users": True}, ()),
    ({"group": True}, ("partition",)),
    ({"user": "alice", "group": True}, ("partition",)),
    ({"account": "lab", "all_users": True, "group": True}, ("partition", "user")),
    ({"partition": "X", "all_users": True, "group": True}, ()),
    ({"jobids": ("123",), "group": True}, ()),
    ({"user": "alice", "partition": "X", "group": True}, ()),
    ({"account": "lab", "partition": "X", "group": True}, ("user",)),
    ({"account": "lab", "user": "alice", "group": True}, ("partition",)),
    ({"user": "alice"}, ()),
])
def test_the_keys_follow_the_flag_that_was_typed(kw, expected):
    assert _group_by(ReportOptions(**kw)) == expected


def test_the_total_row_keeps_the_label_that_names_the_weighting(cfg):
    rows = [_job("1", "alice", "kempner_h100", 8, 70.0),
            _job("2", "bob", "kempner_h200", 8, 20.0)]
    grouped = _render(cfg, rows, group_by=("partition",))
    listed = _render(cfg, rows)
    label = next(ln.split()[0] for ln in listed.splitlines() if ln.startswith("Used"))
    assert label in ("Used:", "Used/GPU-hr:", "Used/GPU:"), label
    assert any(ln.startswith(label) for ln in grouped.splitlines()), \
        "the grouped total row used a different label from the ungrouped one"


def test_the_pooled_row_is_printed_once_not_twice(cfg):
    rows = [_job("1", "alice", "kempner_h100", 8, 70.0),
            _job("2", "bob", "kempner_h200", 8, 20.0)]
    grouped = _render(cfg, rows, group_by=("partition",))
    label = next(ln.split()[0] for ln in grouped.splitlines()
                 if ln.split()[:1] and ln.split()[0].startswith("Used"))
    assert sum(1 for ln in grouped.splitlines() if ln.startswith(label)) == 1

    listed = _render(cfg, rows)
    assert sum(1 for ln in listed.splitlines() if ln.startswith(label)) == 1
