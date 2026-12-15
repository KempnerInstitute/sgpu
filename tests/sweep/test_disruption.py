import time

import pytest

from sgpu.sweep import disruption
from tests.digits import isdigit_spellings, year_spelled


def _epoch(text):
    return int(time.mktime(time.strptime(text, "%Y-%m-%dT%H:%M:%S")))


RESERVATIONS = (
    "ReservationName=powerwork2 StartTime=2026-10-04T17:00:00 EndTime=2026-10-05T20:00:00 "
    "Duration=1-03:00:00 Nodes=holy7c[02105,02107],holygpu7c[26106,26202] NodeCnt=370 "
    "CoreCnt=17856 Features=(null) PartitionName=(null) Flags=MAINT,SPEC_NODES TRES=cpu=17856\n"
    "ReservationName=kuang_prep StartTime=2026-10-07T09:00:00 EndTime=2026-11-11T23:59:59 "
    "Duration=35-15:59:59 Nodes=holy8a[24105,26209] NodeCnt=20 CoreCnt=2240 "
    "Features=(null) PartitionName=sapphire Flags=MAGNETIC TRES=cpu=2240\n")


def test_only_maint_reservations_are_kept():
    got = disruption.parse_reservations(RESERVATIONS)
    assert got == [{"name": "powerwork2", "start": _epoch("2026-10-04T17:00:00"),
                    "end": _epoch("2026-10-05T20:00:00")}]


def test_a_key_inside_a_reservation_comment_does_not_replace_its_own():
    answer = ("ReservationName=r StartTime=2026-10-04T17:00:00 EndTime=2026-10-05T20:00:00 "
              "Flags=MAGNETIC TRES=cpu=8 MaxStartDelay=(null) Comment=was Flags=MAINT before\n")
    assert disruption.parse_reservations(answer) == []


def test_no_reservations_is_an_empty_list():
    assert disruption.parse_reservations("No reservations in the system\n") == []


MAINT_START_UNKNOWN = "ReservationName=m Flags=MAINT StartTime=Unknown EndTime=Unknown\n"


@pytest.mark.parametrize("answer", [
    "", "\n",
    RESERVATIONS + MAINT_START_UNKNOWN,
    MAINT_START_UNKNOWN + RESERVATIONS,
    RESERVATIONS + "ReservationName=m StartTime=2026-10-04T17:00:00 EndTime=2026-10-05T20:00:00\n",
    RESERVATIONS + "ReservationName= Flags=MAINT StartTime=2026-10-04T17:00:00\n",
    RESERVATIONS + "slurm_load_reservations error: Unable to contact slurm controller\n",
], ids=["empty", "blank-line", "maint-start-unknown-last", "maint-start-unknown-first",
        "no-flags", "no-name", "not-a-record"])
def test_a_reservation_answer_that_cannot_be_read_is_no_answer(monkeypatch, answer):
    assert disruption.parse_reservations(answer) is None
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: answer)
    assert disruption.maint_reservations(None) == ([], False)


@pytest.mark.parametrize("answer, names", [
    ("No reservations in the system\n", []),
    (RESERVATIONS + "ReservationName=r Flags=MAGNETIC StartTime=Unknown\n", ["powerwork2"]),
    (RESERVATIONS + "ReservationName=r StartTime=2026-10-07T09:00:00 Flags=\n", ["powerwork2"]),
], ids=["none", "other-start-unknown", "no-flags-set"])
def test_a_readable_reservation_answer_is_an_answer(monkeypatch, answer, names):
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: answer)
    found, ok = disruption.maint_reservations(None)
    assert ok and [one["name"] for one in found] == names


EVENTS = (
    "|2026-08-31T11:08:06|Unknown|\n"
    "holygpu8a10101|2026-08-31T11:08:06|Unknown|DRAIN\n"
    "holygpu8a10102|2026-10-05T10:12:00|2026-10-05T11:40:00|DRAIN*\n"
    "holygpu8a10102|2026-10-05T11:50:00|Unknown|DOWN\n"
    "holygpu8a10201|2026-10-05T10:30:00|Unknown|DOWN$\n"
    "holygpu8a10302|2026-10-05T10:31:00|Unknown|MIXED\n"
    "holy7c02107|2026-10-05T10:00:00|Unknown|DOWN$\n")


def test_events_count_partition_nodes_that_went_out_of_service_in_the_window():
    nodes = {"holygpu8a10101", "holygpu8a10102", "holygpu8a10201", "holygpu8a10302"}
    got = disruption.parse_events(EVENTS, nodes, _epoch("2026-10-05T09:49:00"))
    assert got == ["holygpu8a10102", "holygpu8a10201"]


@pytest.mark.parametrize("state", ["DRAIN", "DOWN*", "DOWN", "DRAIN*", "INVAL", "drain$",
                                   "FAIL", "FAILG*"])
def test_an_event_state_slurm_prints_is_read_and_counted(state):
    since = _epoch("2026-10-05T09:49:00")
    record = "holygpu8a10201|2026-10-05T10:30:00|Unknown|%s\n" % state
    assert disruption.parse_events(record, set(EVENT_NODES), since) == ["holygpu8a10201"]


@pytest.mark.parametrize("start", year_spelled("2026-10-05T10:30:00"), ids=ascii)
def test_an_event_start_in_digits_other_than_ascii_makes_the_answer_unreadable(start):
    since = _epoch("2026-10-05T09:49:00")
    record = "holygpu8a10201|%s|Unknown|DOWN\n" % start
    assert disruption.parse_events(record, set(EVENT_NODES), since) is None


@pytest.mark.parametrize("state", ["MIXED", "IDLE", "MIX-", "ALLOC+", "RESV", "PLND"])
def test_an_event_in_service_is_read_and_not_counted(state):
    since = _epoch("2026-10-05T09:49:00")
    record = "holygpu8a10201|2026-10-05T10:30:00|Unknown|%s\n" % state
    assert disruption.parse_events(record, set(EVENT_NODES), since) == []


def test_a_failed_query_is_not_zero_nodes_down(monkeypatch):
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: None)
    assert disruption.partition_disruption("gpu", 0, 1, None) == (0, 0, False)
    assert disruption.maint_reservations(None) == ([], False)


EVENT_NODES = ("holygpu8a10101", "holygpu8a10102", "holygpu8a10201", "holygpu8a10302")


def _answering(events, nodes=EVENT_NODES):
    answers = {"sinfo": "".join(name + "\n" for name in nodes), "sacctmgr": events}
    return lambda cmd, *a, **k: answers[cmd[0]]


@pytest.mark.parametrize("record", [
    "holygpu8a10201|Unknown|Unknown|DOWN",
    "holygpu8a10201|2026-10-05 10:30:00|Unknown|DOWN",
    "holygpu8a10201|2026-10-05T10:30:00|Unknown",
    "holygpu8a10201",
    "holygpu8a10201|2026-10-05T10:30:00|Unknown|",
    "holygpu8a10201|2026-10-05T10:30:00|Unknown|DOWN|DOWN",
    "holygpu8a10201|2026-10-05T10:30:00|Unknown|MYSTERY",
    "holygpu8a10201|2026-10-05T10:30:00|Unknown|DOWNX*",
    "holygpu8a10201|2026-10-05T10:30:00|Unknown|DRAIN?",
    "holygpu8a10201|2026-08-31T10:30:00|Unknown|MYSTERY",
], ids=["start-unknown", "start-not-a-date", "no-state-field", "name-only", "state-empty",
        "extra-field", "state-unknown", "state-unknown-with-flag", "flag-unknown",
        "state-unknown-before-the-window"])
@pytest.mark.parametrize("before", ["", EVENTS], ids=["alone", "among-valid-records"])
def test_an_event_of_a_partition_node_that_cannot_be_read_is_no_answer(monkeypatch, record,
                                                                       before):
    since = _epoch("2026-10-05T09:49:00")
    assert disruption.parse_events(before + record + "\n", set(EVENT_NODES), since) is None
    monkeypatch.setattr(disruption, "run_capture", _answering(before + record + "\n"))
    assert disruption.partition_disruption("gpu", since, since + 3 * 3600, None) == (0, 4, False)


def test_an_unknown_start_of_the_only_node_is_not_a_checked_partition(monkeypatch):
    monkeypatch.setattr(disruption, "run_capture",
                        _answering("n1|Unknown|Unknown|DOWN\n", nodes=("n1",)))
    assert disruption.partition_disruption("gpu", 0, 1, None) == (0, 1, False)


@pytest.mark.parametrize("events,down", [
    ("", 0), ("\n", 0),
    ("|2026-08-31T11:08:06|Unknown|\n", 0),
    (EVENTS + "holy7c02107|Unknown|Unknown|DOWN\nholy7c02107\n|Unknown||\n", 2),
    (EVENTS + "holy7c02107|2026-10-05T10:30:00|Unknown|MYSTERY\n", 2),
], ids=["empty", "blank-line", "cluster-record-only", "unreadable-records-of-other-nodes",
        "unknown-state-of-another-node"])
def test_records_about_no_partition_node_leave_the_answer_readable(monkeypatch, events, down):
    since = _epoch("2026-10-05T09:49:00")
    monkeypatch.setattr(disruption, "run_capture", _answering(events))
    assert disruption.partition_disruption("gpu", since, since + 3 * 3600, None) == (down, 4, True)


def test_the_snapshot_carries_what_the_gate_reads(monkeypatch):
    answers = {"scontrol": RESERVATIONS, "sinfo": "holygpu8a10102\nholygpu8a10201\n",
               "sacctmgr": EVENTS, "sdiag": SDIAG}
    monkeypatch.setattr(disruption, "run_capture",
                        lambda cmd, *a, **k: answers[cmd[0]])
    got = disruption.snapshot("gpu", 3 * 3600, None, now=_epoch("2026-10-05T12:49:00"))
    assert got["reservation_ok"] and got["disruption_ok"]
    assert got["partition_nodes"] == 2 and got["disrupted_nodes"] == 2
    assert [r["name"] for r in got["maint_reservations"]] == ["powerwork2"]
    assert got["window_end"] == _epoch("2026-10-05T12:49:00")


def test_node_states_that_mean_trouble_now():
    states = disruption.parse_node_states(
        "a|idle|none\nb|mix|none\nc|down*|Not responding\nd|drain|NHC\ne|drng|x\n"
        "f|alloc*|none\ng|maint|none\nh|unk*|none\ni|mix-|none\nj|idle$|none\n")
    assert sorted(n for n, s in states.items() if disruption.is_bad_state(s)) == [
        "c", "d", "e", "f", "g", "h", "j"]


def test_sinfo_reason_none_is_no_reason():
    got = disruption.parse_sinfo_reasons(
        "a|mix|none\nb|mix|NHC: GPU fell off the bus\nc|down*|Not responding\n")
    assert got == {"b": ["reason: NHC: GPU fell off the bus"],
                   "c": ["state down*", "reason: Not responding"]}


SCONTROL_NODES = (
    "NodeName=a State=MIXED BootTime=2026-10-19T12:43:50 SlurmdStartTime=2026-10-21T13:11:01\n"
    "NodeName=b State=IDLE+DRAIN BootTime=2026-10-19T12:43:50 SlurmdStartTime=2026-10-21T13:11:01 "
    "Reason=NHC:\n"
    "NodeName=c State=ALLOCATED+NOT_RESPONDING BootTime=2026-10-19T12:43:50 "
    "SlurmdStartTime=2026-10-21T13:11:01\n"
    "NodeName=d State=MIXED BootTime=2026-10-23T09:00:00 SlurmdStartTime=2026-10-23T09:05:00\n"
    "NodeName=other State=DOWN\n")


def test_scontrol_flags_reasons_and_restarts_inside_the_window():
    since = _epoch("2026-10-23T08:00:00")
    got = disruption.parse_scontrol_nodes(SCONTROL_NODES, {"a", "b", "c", "d"}, since)
    assert set(got) == {"b", "c", "d"}
    assert got["b"] == ["flags DRAIN"]
    assert got["c"] == ["flags NOT_RESPONDING"]
    assert any(x.startswith("BootTime") for x in got["d"])


def test_a_key_inside_a_node_reason_or_comment_does_not_replace_its_own():
    answer = ("NodeName=b State=IDLE+DRAIN BootTime=2026-10-19T12:43:50 "
              "SlurmdStartTime=2026-10-21T13:11:01 Reason=moved from NodeName=x State=IDLE "
              "[root@2026-10-22T10:00:00] Comment=planned BootTime=2026-10-23T09:00:00\n")
    since = _epoch("2026-10-23T08:00:00")
    assert disruption.parse_scontrol_nodes(answer, {"b"}, since) == {"b": ["flags DRAIN"]}


def test_restarts_are_ignored_without_a_window():
    got = disruption.parse_scontrol_nodes(SCONTROL_NODES, {"d"}, None)
    assert got == {}


def test_node_problems_merges_both_sources(monkeypatch):
    answers = {"sinfo": "a|mix|none\nb|mix|none\nc|down*|x\n", "scontrol": SCONTROL_NODES}
    monkeypatch.setattr(disruption, "run_capture", lambda cmd, *a, **k: answers[cmd[0]])
    got, total, ok = disruption.node_problems("gpu", None, _epoch("2026-10-23T08:00:00"))
    assert ok and total == 3
    assert set(got) == {"b", "c"}
    assert got["c"][0] == "state down*" and "flags NOT_RESPONDING" in got["c"]


def test_unanswered_sinfo_is_not_zero_bad_nodes(monkeypatch):
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: None)
    assert disruption.node_problems("gpu", None) == ({}, 0, False)


def test_scontrol_failing_leaves_the_answer_marked_incomplete(monkeypatch):
    monkeypatch.setattr(disruption, "run_capture",
                        lambda cmd, *a, **k: "a|mix|none\n" if cmd[0] == "sinfo" else None)
    assert disruption.node_problems("gpu", None)[2] is False


SINCE = _epoch("2026-10-23T08:00:00")


@pytest.mark.parametrize("detail, since", [
    ("", None), ("\n", None), ("Node a not found\n", None),
    ("NodeName=a\nNodeName=b\n", None),
    ("NodeName=a State=\nNodeName=b State=(null)\n", None),
    ("NodeName=a State=MIXED+\nNodeName=b State=+DRAIN\n", None),
    ("NodeName=a State=MIXED\nNodeName=b State=MIXED BootTime=None SlurmdStartTime=None\n",
     SINCE),
    ("NodeName=a State=MIXED BootTime=2026-10-19T12:43:50\n"
     "NodeName=b State=MIXED SlurmdStartTime=2026-10-21T13:11:01\n", SINCE),
], ids=["empty", "blank-line", "no-record", "names-only", "state-empty", "state-malformed",
        "restart-times-unreadable", "restart-times-missing"])
def test_a_scontrol_answer_that_describes_no_node_is_no_answer(monkeypatch, detail, since):
    answers = {"sinfo": "a|mix|none\nb|mix|none\n", "scontrol": detail}
    monkeypatch.setattr(disruption, "run_capture", lambda cmd, *a, **k: answers[cmd[0]])
    assert disruption.node_problems("gpu", None, since) == ({}, 2, False)


@pytest.mark.parametrize("record, said", [
    ("", "gave no record of it"),
    ("NodeName=z\n", "gave no usable State, BootTime or SlurmdStartTime for it"),
    ("NodeName=z State=ALLOCATED+ BootTime=2026-10-19T12:43:50 "
     "SlurmdStartTime=2026-10-21T13:11:01\n", "gave no usable State for it"),
    ("NodeName=z State=MIXED BootTime=2026-10-19T12:43:50\n",
     "gave no usable SlurmdStartTime for it"),
    ("NodeName=z State= BootTime=None SlurmdStartTime=2026-10-21T13:11:01\n",
     "gave no usable State or BootTime for it"),
], ids=["no-record", "name-only", "state-malformed", "slurmd-start-missing",
        "state-and-boot-unreadable"])
def test_a_listed_node_scontrol_does_not_describe_is_a_problem_node(monkeypatch, record, said):
    answers = {"sinfo": "a|mix|none\nz|mix|none\n", "scontrol": SCONTROL_NODES + record}
    monkeypatch.setattr(disruption, "run_capture", lambda cmd, *a, **k: answers[cmd[0]])
    problems, total, answered = disruption.node_problems("gpu", None, SINCE)
    assert answered and total == 2 and set(problems) == {"z"}
    assert problems["z"] == ["scontrol show node %s, so its state is not known" % said]


OLD_RESTARTS = "BootTime=2026-10-19T12:43:50 SlurmdStartTime=2026-10-21T13:11:01"


@pytest.mark.parametrize("state", ["mystery", "mystery*", "mixed_up", "planned2", "idlex-"])
def test_a_sinfo_state_slurm_does_not_define_is_a_problem_node(monkeypatch, state):
    answers = {"sinfo": "a|mix|none\nn1|%s|none\n" % state,
               "scontrol": SCONTROL_NODES + "NodeName=n1 State=MIXED %s\n" % OLD_RESTARTS}
    monkeypatch.setattr(disruption, "run_capture", lambda cmd, *a, **k: answers[cmd[0]])
    problems, total, answered = disruption.node_problems("gpu", None, SINCE)
    assert answered and total == 2
    assert problems == {"n1": [disruption.UNKNOWN_STATE % state]}


@pytest.mark.parametrize("state", ["MYSTERY", "MIXED+MYSTERY", "MYSTERY*",
                                   "MIXED+PLANNED+NEW_FLAG", "IDLE+DRAIN+MAINT_WINDOW"])
def test_a_scontrol_state_word_slurm_does_not_define_leaves_the_state_unknown(monkeypatch,
                                                                              state):
    answers = {"sinfo": "a|mix|none\nz|mix|none\n",
               "scontrol": SCONTROL_NODES + "NodeName=z State=%s %s\n" % (state, OLD_RESTARTS)}
    monkeypatch.setattr(disruption, "run_capture", lambda cmd, *a, **k: answers[cmd[0]])
    problems, total, answered = disruption.node_problems("gpu", None, SINCE)
    assert answered and total == 2 and set(problems) == {"z"}
    assert problems["z"][-1] == ("scontrol show node gave no usable State for it, so its state "
                                 "is not known")


def test_a_node_described_only_in_words_sgpu_does_not_know_is_no_answer(monkeypatch):
    answers = {"sinfo": "n1|mystery|none\n",
               "scontrol": "NodeName=n1 State=MYSTERY %s\n" % OLD_RESTARTS}
    monkeypatch.setattr(disruption, "run_capture", lambda cmd, *a, **k: answers[cmd[0]])
    problems, total, answered = disruption.node_problems("gpu", None, SINCE)
    assert (total, answered) == (1, False)
    assert problems == {"n1": [disruption.UNKNOWN_STATE % "mystery"]}


@pytest.mark.parametrize("state", [
    "completing", "down", "drained", "mixed", "mixed-", "comp", "drain", "mix", "mix-", "idle~",
    "alloc+", "ALLOCATED+", "plnd", "resv", "futr", "drng*", "blocked", "powering_up"])
def test_slurm_node_states_in_either_sinfo_form_are_known(state):
    assert disruption.known_state(state)
    reasons = disruption.parse_sinfo_reasons("n1|%s|none\n" % state).get("n1", [])
    assert disruption.UNKNOWN_STATE % state not in reasons


@pytest.mark.parametrize("state, flags", [
    ("MIXED+PLANNED", None), ("IDLE+CLOUD+POWERED_DOWN", None), ("MIXED+DYNAMIC_NORM", None),
    ("ALLOCATED+COMPLETING", None), ("IDLE+RESERVED", None),
    ("IDLE+MAINTENANCE", "flags MAINTENANCE"), ("ERROR", "flags ERROR"),
    ("DOWN*+DRAIN", "flags DOWN*+DRAIN"), ("IDLE*", "flags IDLE*"),
], ids=["planned", "powered-down", "dynamic", "completing", "reserved", "maintenance", "error",
        "down-not-responding", "idle-not-responding"])
def test_known_scontrol_states_are_read_and_their_bad_flags_named(state, flags):
    record = "NodeName=z State=%s %s\n" % (state, OLD_RESTARTS)
    assert disruption.described(record, {"z"}, SINCE) == {"z"}
    got = disruption.parse_scontrol_nodes(record, {"z"}, SINCE)
    assert got == ({} if flags is None else {"z": [flags]})


def test_node_states_names_every_node_sinfo_listed(monkeypatch):
    answers = {"sinfo": "a|mix|none\nb|mix|none\nc|down*|x\n", "scontrol": SCONTROL_NODES}
    monkeypatch.setattr(disruption, "run_capture", lambda cmd, *a, **k: answers[cmd[0]])
    found = disruption.node_states("gpu", None)
    assert found.listed == {"a", "b", "c"} and found.answered


SDIAG = (
    "Server thread count:  36\nAgent queue size:     12\n\nMain schedule statistics (microseconds):\n"
    "\tLast cycle:   341361\n\tMean cycle:   453929\n\nBackfilling stats\n\tLast cycle:   99999999\n")


def test_sdiag_reads_the_main_scheduler_not_backfill():
    assert disruption.parse_sdiag(SDIAG) == {"agent_queue": 12, "last_cycle_us": 341361}


@pytest.mark.parametrize("value", isdigit_spellings("12"), ids=ascii)
def test_an_sdiag_figure_in_digits_other_than_ascii_is_no_figure(value):
    text = "Agent queue size: %s\nLast cycle: %s\n" % (value, value)
    assert disruption.parse_sdiag(text) == {"agent_queue": None, "last_cycle_us": None}


def test_scheduler_load_without_sdiag_is_not_ok(monkeypatch):
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: None)
    assert disruption.scheduler_load(None)["sched_ok"] is False
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: SDIAG)
    assert disruption.scheduler_load(None) == {
        "sched_ok": True, "sched_agent_queue": 12, "sched_last_cycle_us": 341361}


def test_slurm_ping(monkeypatch):
    monkeypatch.setattr(disruption, "run_capture",
                        lambda *a, **k: "Slurmctld(primary) at x is UP\n")
    assert disruption.slurm_latency(None)[1] is True
    monkeypatch.setattr(disruption, "run_capture",
                        lambda *a, **k: "Slurmctld(primary) at x is DOWN\n")
    assert disruption.slurm_latency(None)[1] is False
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: None)
    assert disruption.slurm_latency(None)[1] is False


@pytest.mark.parametrize("answer, up", [
    ("Slurmctld(primary) at x is UP\nSlurmctld(backup) at y is UP\n", True),
    ("Slurmctld(primary) at x is UP\nSlurmctld(backup) at y is DOWN\n", False),
    ("", False),
    ("\n", False),
    ("Slurmctld(primary) at x is UP\nscontrol: error: Invalid user for SlurmUser\n", False),
    ("slurm_ping error: Unable to contact slurm controller\n", False),
    ("Slurmctld(primary) at x is\n", False),
], ids=["both-up", "backup-down", "empty", "blank-line", "extra-line", "error-only",
        "no-state"])
def test_only_a_ping_that_shows_every_controller_up_passes(monkeypatch, answer, up):
    monkeypatch.setattr(disruption, "run_capture", lambda *a, **k: answer)
    assert disruption.slurm_latency(None)[1] is up


def test_a_snapshot_says_when_reservations_and_ping_could_not_be_read(monkeypatch, capsys):
    def answer(cmd, *a, **k):
        if cmd[:2] == ["scontrol", "ping"]:
            return ""
        if "reservation" in cmd:
            return RESERVATIONS + MAINT_START_UNKNOWN
        return {"sinfo": "holygpu8a10102\n", "sacctmgr": EVENTS, "sdiag": SDIAG,
                "scontrol": ""}[cmd[0]]

    monkeypatch.setattr(disruption, "run_capture", answer)
    got = disruption.snapshot("gpu", 3 * 3600, None, now=_epoch("2026-10-05T12:49:00"))
    assert (got["reservation_ok"], got["maint_reservations"], got["slurm_ok"]) == (False, [],
                                                                                   False)
    assert ("sweep: gpu: scontrol show reservation failed or gave an answer that could not be "
            "read; the gate will refuse") in capsys.readouterr().err
