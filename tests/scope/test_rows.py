from dataclasses import replace

from sgpu.scope.rows import build_row


def test_a_finished_row_keeps_the_record_start_and_end(gpu_record):
    row = build_row(gpu_record.jobid, gpu_record)
    assert row.start == gpu_record.start
    assert row.end == gpu_record.end


def test_a_running_row_does_not_treat_the_record_end_as_a_finish(gpu_record):
    record = replace(gpu_record, state="RUNNING")
    row = build_row(record.jobid, record)
    assert row.start == record.start
    assert row.end is None


def test_a_row_without_a_record_has_neither_time():
    row = build_row("missing", None)
    assert row.start is None
    assert row.end is None
