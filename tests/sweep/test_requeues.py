import time

import pytest

from sgpu.scope.errors import ScopeError
from sgpu.sweep import requeues
from tests.digits import isdigit_spellings

NOW, HOUR, DAY = 1_794_000_000, 3600, 86400


def _at(start):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start))


def _listed(*runs):
    return "".join("%s|%s\n" % (_at(start), restarts) for start, restarts in runs)


def _sacct(answer, calls):
    def run(cmd, timeout, what, soft=False):
        calls.append((cmd, timeout, soft))
        if isinstance(answer, Exception):
            raise answer
        return answer

    return run


def test_accounting_is_asked_once_per_job_id_for_start_and_restarts():
    calls = []
    lineage = requeues.Lineage(run=_sacct(_listed((NOW - HOUR, 0), (NOW, 1)), calls), timeout=7)
    assert lineage.same_job("42_3", NOW - HOUR, NOW) is True
    assert lineage.same_job("42_3", NOW, NOW - HOUR) is True
    assert calls == [(["sacct", "-D", "-X", "-n", "-P", "-o", "Start,Restarts", "-j", "42_3"],
                      7, True)]


@pytest.mark.parametrize("restarts", isdigit_spellings("1"), ids=ascii)
def test_a_restart_count_in_digits_other_than_ascii_is_no_record(restarts):
    lineage = requeues.Lineage(run=_sacct(_listed((NOW - HOUR, 0), (NOW, restarts)), []))
    assert lineage.same_job("42", NOW - HOUR, NOW) is False


PREEMPTED = ((NOW - 3 * DAY, 15), (NOW - 2 * DAY, 16), (NOW - DAY, 17), (NOW, 18))
NODE_FAILED = ((NOW - 7 * DAY, 0), (NOW, 1))
REQUEUED_70_DAYS_ON = ((NOW - 70 * DAY, 0), (NOW, 1))
REUSED = ((NOW - 2 * DAY, 0), (NOW - DAY, 1), (NOW, 0))
REUSED_THEN_REQUEUED = ((NOW - 2 * DAY, 0), (NOW - DAY, 0), (NOW, 1))
GAP = ((NOW - 2 * DAY, 0), (NOW - DAY, 2), (NOW, 3))


@pytest.mark.parametrize("runs,earlier,same", [
    (PREEMPTED, NOW - 2 * DAY, True),
    (PREEMPTED, NOW - 3 * DAY, True),
    (PREEMPTED, NOW - 4 * DAY, False),
    (NODE_FAILED, NOW - 7 * DAY, True),
    (REQUEUED_70_DAYS_ON, NOW - 70 * DAY, True),
    (REUSED, NOW - DAY, False),
    (REUSED, NOW - 2 * DAY, False),
    (REUSED_THEN_REQUEUED, NOW - DAY, True),
    (REUSED_THEN_REQUEUED, NOW - 2 * DAY, False),
    (GAP, NOW - DAY, True),
    (GAP, NOW - 2 * DAY, False),
    (((NOW - DAY, 0),), NOW - DAY, False),
])
def test_an_earlier_run_is_the_same_job_only_in_the_later_runs_lineage(runs, earlier, same):
    lineage = requeues.Lineage(run=_sacct(_listed(*runs), []))
    assert lineage.same_job("42", earlier, NOW) is same
    assert lineage.unanswered == {}


def test_a_record_without_a_start_or_a_count_is_not_part_of_any_lineage():
    listed = "Unknown|0\n\n%s|x\n%s" % (_at(NOW - DAY), _listed((NOW - 2 * DAY, 0), (NOW, 1)))
    lineage = requeues.Lineage(run=_sacct(listed, []))
    assert lineage.same_job("42", NOW - 2 * DAY, NOW) is True
    assert lineage.same_job("42", NOW - DAY, NOW) is False


@pytest.mark.parametrize("answer,said", [
    (None, "sacct failed or gave no answer within 30s"),
    (ScopeError("command not found: sacct"), "command not found: sacct"),
])
def test_a_job_id_accounting_cannot_answer_for_is_unknown_with_the_reason(answer, said):
    lineage = requeues.Lineage(run=_sacct(answer, []))
    assert lineage.same_job("42", NOW - HOUR, NOW) is None
    assert lineage.unanswered == {"42": said}
