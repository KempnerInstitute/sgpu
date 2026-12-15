from sgpu.store import verify


def test_a_matching_pair_is_reported_as_agreement():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": 10.0}, 160: {"SM_ACT%": 20.0}}},
                         {"GPU-a": {100: {"SM_ACT%": 10.0}, 160: {"SM_ACT%": 20.0}}})
    assert got.compared == 2 and got.differing == 0
    assert got.only_live == 0 and got.only_stored == 0


def test_a_differing_value_at_a_shared_stamp_is_the_failure_that_matters():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": 10.0}}},
                         {"GPU-a": {100: {"SM_ACT%": 99.0}}})
    assert got.differing == 1
    assert got.worst and got.worst[0] == "GPU-a"


def test_float32_rounding_is_not_counted_as_a_difference():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": 0.1 + 0.2}}},
                         {"GPU-a": {100: {"SM_ACT%": 0.30000001192092896}}})
    assert got.differing == 0


def test_a_stamp_only_the_live_fetch_has_is_counted_apart_from_a_disagreement():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": 1.0}, 160: {"SM_ACT%": 2.0}}},
                         {"GPU-a": {100: {"SM_ACT%": 1.0}}})
    assert got.differing == 0 and got.only_live == 1


def test_a_stamp_only_the_store_has_is_counted_and_is_not_allowed():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": 1.0}}},
                         {"GPU-a": {100: {"SM_ACT%": 1.0}, 160: {"SM_ACT%": 2.0}}})
    assert got.only_stored == 1


def test_a_nan_on_either_side_is_a_gap_and_not_a_value():
    got = verify.compare({"GPU-a": {100: {"SM_ACT%": float("nan")}}},
                         {"GPU-a": {100: {"SM_ACT%": float("nan")}}})
    assert got.compared == 0 and got.differing == 0


def test_figures_are_compared_by_header():
    got = verify.compare_figures({"SM_ACT%": 40.0, "GPU%": 90.0},
                                 {"SM_ACT%": 40.0, "GPU%": 91.0})
    assert got.compared == 2 and got.differing == 1


def test_a_verdict_is_agreement_only_when_nothing_differed_and_nothing_was_invented():
    assert verify.Result(compared=10, differing=0, only_live=3, only_stored=0).agrees
    assert not verify.Result(compared=10, differing=1, only_live=0, only_stored=0).agrees
    assert not verify.Result(compared=10, differing=0, only_live=0, only_stored=1).agrees


def test_nothing_compared_is_not_agreement():
    assert not verify.Result(compared=0, differing=0, only_live=0, only_stored=0).agrees
