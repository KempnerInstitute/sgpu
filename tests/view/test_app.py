import pytest

pytest.importorskip("textual", reason="needs textual")

from sgpu.view import app, tree

from .conftest import NONFINITE, gpu_percent_tree


def test_every_level_produces_a_pane_so_none_is_ever_blank(sample):
    built = tree.build(*sample)
    bala = built.users[1]
    job = bala.jobs[0]
    host = job.hosts[0]
    gpu = host.gpus[0]
    sample_node = gpu.gpu_samples[0]

    for model in (built, bala, job, host, gpu, sample_node):
        lines = app.detail_lines(model, built.metrics)
        assert lines and lines != ["Nothing selected."]
        assert any(m in "\n".join(lines) for m in built.metrics)


def test_a_missing_value_shows_as_a_dash_and_never_as_zero(sample):
    built = tree.build(*sample)
    mig = built.users[0].jobs[0].hosts[0].gpus[1]

    pane = "\n".join(app.detail_lines(mig, built.metrics))
    assert "GPU%" in pane
    gpu_line = [ln for ln in pane.splitlines() if ln.strip().startswith("GPU%")][0]
    assert gpu_line.split()[-1] == "-"


def test_format_value_never_turns_missing_into_a_number():
    assert tree.format_value(tree.MISSING) == "-"
    assert tree.format_value(0.0) == "0"
    assert tree.format_value(90.0) == "90"
    assert tree.format_value(17.5) == "17.5"


def test_a_sample_pane_shows_epoch_and_time_separately(sample):
    built = tree.build(*sample)
    leaf = built.users[1].jobs[0].hosts[0].gpus[0].gpu_samples[0]
    pane = "\n".join(app.detail_lines(leaf, built.metrics))
    assert "EPOCH" in pane and "1787163601" in pane
    assert "TIME" in pane


def test_nothing_selected_is_handled(sample):
    assert app.detail_lines(None, ()) == ["Nothing selected."]


def test_nonfinite_readings_show_as_missing_in_the_detail_pane():
    built = gpu_percent_tree({"1": ["40", "NaN", "inf", "60", "-inf"], "2": list(NONFINITE)})
    mixed = built.users[0].jobs[0].hosts[0].gpus[0]
    dead = built.users[0].jobs[1].hosts[0].gpus[0]

    pane = app.detail_lines(mixed, ["GPU%"])
    assert ["GPU%", "40", "50", "60", "60"] in [line.split() for line in pane]
    assert "partial: GPU% 2/5" in pane
    assert pane[-1].endswith("40.0-60.0")

    pane = app.detail_lines(dead, ["GPU%"])
    assert ["GPU%", "-", "-", "-", "-"] in [line.split() for line in pane]
    assert pane[-1].split() == ["GPU%", "-"]

    assert app.detail_lines(mixed.gpu_samples[1], ["GPU%"])[-1].split() == ["GPU%", "-"]


def test_the_footer_reports_age_and_counts(sample):
    built = tree.build(*sample)
    fetch = _fetch_for(built, sample)
    text = app.footer_text(fetch, built)
    assert "jobs" in text and "samples" in text
    assert "fetched" in text
    assert app.footer_text(None, built) == "no data"


def _fetch_for(built, sample):
    import time

    from sgpu.view.collect import Fetch
    columns, rows = sample
    return Fetch(columns=tuple(columns), rows=tuple(rows),
                 fetched_at=int(time.time()), selection="partition kempner_h100 running")


def test_the_app_builds_its_widget_tree_without_a_terminal(sample):
    built = tree.build(*sample)
    instance = app.ViewApp(built, fetch=_fetch_for(built, sample))
    assert instance is not None
    assert built.sample_count > built.job_count


def _header(node, metrics, elapsed=None, width=0):
    lines = app.detail_lines(node, metrics, 12, elapsed, width)
    out = []
    for line in lines[2:]:
        if not line:
            break
        out.append(line)
    return out


def _fields(node, metrics, elapsed=None, width=0):
    joined = " ".join(_header(node, metrics, elapsed, width))
    return [f.strip() for f in joined.split(",") if f.strip()]


def test_the_header_fields_are_on_one_line(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]

    lines = app.detail_lines(job, built.metrics, 12)
    assert lines[0] == "job 36822372"
    assert lines[1] == ""
    assert app.FIELD_SEP in lines[2]
    assert not any(line.startswith("NODES") for line in lines)
    assert not any(line.startswith("GPUS") for line in lines)


def test_a_job_names_everything_slurm_and_the_measurements_know(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]
    facts = {"36822372": {"elapsed": "2-16:14:55", "partition": "kempner_h100"}}

    assert _fields(job, built.metrics, facts) == [
        "USER bala", "PARTITION kempner_h100", "NODES 2", "GPUS 3",
        "GPU_TYPE H100", "ELAPSED 2-16:14:55", "SPAN 01:00", "SAMPLES 8 (4 units)",
        "SAMPLED 14:20:01-14:21:01 EDT"]


def test_partition_is_omitted_when_squeue_could_not_be_asked(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]

    fields = _fields(job, built.metrics)
    assert not any(f.startswith("PARTITION") for f in fields)
    assert "GPU_TYPE H100" in fields


def test_the_gpu_type_is_the_short_name(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]

    assert _fields(job.hosts[0].gpus[0], built.metrics)[0] == "GPU_TYPE H100"
    mig = built.users[0].jobs[0].hosts[0].gpus[1]
    assert mig.gpu == "0.1"
    assert _fields(mig, built.metrics)[0] == "GPU_TYPE A100"


def test_a_mixed_job_names_both_card_types(sample):
    columns = ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL", "GPU%"]
    rows = [
        dict(zip(columns, ["1", "u", "1700000000", "", "n1", "0",
                           "NVIDIA A100-SXM4-80GB", "50.0"])),
        dict(zip(columns, ["1", "u", "1700000000", "", "n2", "0",
                           "NVIDIA H100 80GB HBM3", "60.0"])),
    ]
    built = tree.build(columns, rows)
    fields = _fields(built.users[0].jobs[0], ["GPU%"])
    assert "GPU_TYPE A100+H100" in fields


def test_the_tree_label_uses_the_short_name(sample):
    built = tree.build(*sample)
    assert built.users[1].jobs[0].hosts[0].gpus[0].label == "GPU 0 H100"
    assert built.users[0].jobs[0].hosts[0].gpus[1].label == "GPU 0.1 A100"


def test_elapsed_is_omitted_not_dashed_when_it_cannot_be_had(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]

    fields = _fields(job, built.metrics)
    assert not any(field.startswith("ELAPSED") for field in fields)
    assert "SPAN 01:00" in fields


def test_the_span_is_not_called_elapsed(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]

    facts = {"36822372": {"elapsed": "2-16:14:55", "partition": "kempner_h100"}}
    fields = _fields(job, built.metrics, facts)
    span = [f for f in fields if f.startswith("SPAN")][0]
    elapsed = [f for f in fields if f.startswith("ELAPSED")][0]
    assert span != elapsed
    assert "01:00" in span and "2-16:14:55" in elapsed


def test_a_duration_and_an_instant_do_not_share_a_name(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]
    fields = _fields(job, built.metrics)

    span = [f for f in fields if f.startswith("SPAN")][0]
    sampled = [f for f in fields if f.startswith("SAMPLED")][0]

    assert span == "SPAN 01:00"
    assert "EDT" not in span and "EST" not in span
    assert sampled.split()[-1] in ("EDT", "EST")
    assert "14:20:01" in sampled and "14:21:01" in sampled


def test_the_sampled_window_agrees_with_the_time_column(sample):
    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]
    stamps = [s.time for s in gpu.gpu_samples]

    fields = _fields(gpu, built.metrics)
    sampled = [f for f in fields if f.startswith("SAMPLED")][0]
    assert stamps[0].split("T")[1] in sampled
    assert stamps[-1].split("T")[1] in sampled


def test_a_single_scrape_shows_one_time_not_a_range(sample):
    built = tree.build(*sample)
    one = built.users[1].jobs[1]
    fields = _fields(one, built.metrics)
    sampled = [f for f in fields if f.startswith("SAMPLED")][0]
    assert "-" not in sampled.replace("SAMPLED ", "")
    assert "SPAN 00:00" in fields


def test_a_sample_pane_names_the_zone(sample):
    built = tree.build(*sample)
    leaf = built.users[1].jobs[0].hosts[0].gpus[0].gpu_samples[0]

    lines = app.detail_lines(leaf, built.metrics, 12)
    time_line = [ln for ln in lines if ln.startswith("TIME")][0]
    assert time_line.split()[-1] in ("EDT", "EST")
    assert "2026-08-19T14:20:01" in time_line


def test_every_level_gets_its_own_fields(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]

    assert _fields(built, built.metrics)[:2] == ["USERS 2", "JOBS 4"]
    assert _fields(built.users[1], built.metrics)[0] == "JOBS 3"
    assert _fields(job.hosts[0], built.metrics)[:3] == [
        "GPUS 2", "GPU_TYPE H100", "HOST ROWS 2"]
    assert _fields(job.hosts[0].gpus[0], built.metrics)[0] == "GPU_TYPE H100"
    for node in (built, built.users[1], job, job.hosts[0], job.hosts[0].gpus[0]):
        fields = _fields(node, built.metrics)
        assert any(f.startswith("SPAN") for f in fields)
        assert any(f.startswith("SAMPLES") for f in fields)
        assert any(f.startswith("SAMPLED") for f in fields)


def test_a_single_sample_keeps_its_readings_stacked(sample):
    built = tree.build(*sample)
    leaf = built.users[1].jobs[0].hosts[0].gpus[0].gpu_samples[0]

    lines = app.detail_lines(leaf, built.metrics, 12)
    assert lines[0].startswith("sample @")
    assert any(line.startswith("EPOCH") for line in lines)
    assert app.FIELD_SEP not in "\n".join(lines)


def test_durations_use_slurms_shape():
    from sgpu.view import stats
    assert stats.format_duration(None) == "-"
    assert stats.format_duration(0) == "00:00"
    assert stats.format_duration(55) == "00:55"
    assert stats.format_duration(3600) == "01:00:00"
    assert stats.format_duration(58195) == "16:09:55"
    assert stats.format_duration(231295) == "2-16:14:55"
    assert stats.format_duration(-1) == "-"


def test_the_span_is_first_to_last_scrape(sample):
    from sgpu.view import stats

    built = tree.build(*sample)
    gpu = built.users[1].jobs[0].hosts[0].gpus[0]
    assert stats.span_seconds(gpu) == 60

    one = built.users[1].jobs[1]
    assert stats.span_seconds(one) == 0


def test_the_field_line_wraps_rather_than_losing_a_field(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]
    elapsed = {"36822372": {"elapsed": "2-16:14:55", "partition": "kempner_h100"}}

    for width in (0, 80, 58, 40, 24):
        fields = _fields(job, built.metrics, elapsed, width)
        for field in ("USER bala", "PARTITION kempner_h100", "NODES 2", "GPUS 3",
                      "GPU_TYPE H100", "ELAPSED 2-16:14:55", "SAMPLES 8 (4 units)"):
            assert field in fields, (width, field, fields)
        assert any(f.startswith("SAMPLED") for f in fields), width


def test_wrapping_respects_the_width_it_is_given(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]

    facts = {"36822372": {"elapsed": "2-16:14:55", "partition": "kempner_h100"}}
    for width in (58, 40, 30):
        joined = [line for line in _header(job, built.metrics, facts, width)
                  if app.FIELD_SEP.strip() in line]
        assert joined, width
        for line in joined:
            assert len(line) <= width + len(app.FIELD_SEP), (width, line)


def test_zero_width_means_do_not_wrap(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]
    facts = {"36822372": {"elapsed": "x", "partition": "p"}}
    header = _header(job, built.metrics, facts, 0)
    assert len(header) == 1
    assert header[0].count(app.FIELD_SEP) == len(_fields(job, built.metrics, facts)) - 1


def test_a_field_longer_than_the_width_gets_its_own_line():
    out = app.wrap_fields(["SHORT 1", "A" * 40, "SHORT 2"], 12)
    assert any(line.startswith("A" * 40) for line in out)
    assert any(line.startswith("SHORT 1") for line in out)
    assert any(line.startswith("SHORT 2") for line in out)
    assert len(out) == 3


def test_wrap_fields_handles_nothing():
    assert app.wrap_fields([], 20) == []


def _job_of(columns, rows):
    return tree.build(columns, rows).users[0].jobs[0]


def _rows(gpus, scrapes, columns=None, node="n1"):
    columns = columns or ["JOBID", "USER", "EPOCH", "TIME", "NODE", "GPU", "MODEL",
                          "GPU%"]
    out = []
    for gpu in range(gpus):
        for index in range(scrapes):
            out.append(dict(zip(columns, [
                "900001", "u", str(1700000000 + 60 * index), "", node, str(gpu),
                "A100", "50.0"])))
    return columns, out


def test_a_clean_product_is_named(sample):
    job = _job_of(*_rows(4, 31))
    assert app.samples_field(job) == "SAMPLES 124 (4 x 31)"
    assert 4 * 31 == job.sample_count


def test_one_unit_gets_no_parenthesis():
    job = _job_of(*_rows(1, 11))
    assert app.samples_field(job) == "SAMPLES 11"


def test_ragged_units_are_counted_not_multiplied():
    columns, rows = _rows(2, 5)
    rows = [r for i, r in enumerate(rows) if i != 0]
    job = _job_of(columns, rows)

    field = app.samples_field(job)
    assert field == "SAMPLES 9 (2 units)"
    assert " x " not in field


def test_host_rows_count_as_a_unit(sample):
    built = tree.build(*sample)
    host = built.users[1].jobs[0].hosts[0]
    assert app.samples_field(host) == "SAMPLES 7 (3 units)"


def test_the_total_always_matches_the_node(sample):
    built = tree.build(*sample)
    job = built.users[1].jobs[0]
    for node in (built, built.users[1], job, job.hosts[0], job.hosts[0].gpus[0]):
        field = app.samples_field(node)
        assert field.split()[1] == str(node.sample_count)


def test_the_field_appears_in_the_header():
    job = _job_of(*_rows(4, 31))
    fields = _fields(job, ["GPU%"])
    assert "SAMPLES 124 (4 x 31)" in fields
