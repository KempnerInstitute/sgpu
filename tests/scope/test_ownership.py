import pytest

from sgpu.scope.ownership import NO_VAL, job_id, note_malformed
from tests.digits import spelled

MALFORMED = ["+Inf", "-Inf", "Inf", "NaN", "nan", "123.5", "1.2345e+01", "-123", "-0",
             str(NO_VAL), "1e30", "1" + "0" * 400, "1e-3", "junk", "", " ", "123_4", "0x7b",
             "12 34", "123abc", None, True, [], float("inf"), float("nan"), 123.5, -1, NO_VAL,
             10 ** 400, 1e30]


@pytest.mark.parametrize("value", MALFORMED, ids=repr)
def test_a_value_that_is_no_whole_job_id_below_no_val_is_malformed(value):
    assert job_id(value) is None


@pytest.mark.parametrize("value", ["34853925", "3.4853925e+07", "3.4853925E7", "34853925.0",
                                   "34853925.", " 34853925 ", "+34853925", "034853925",
                                   34853925, 34853925.0])
def test_every_form_prometheus_writes_a_job_id_in_reads_as_that_job(value):
    assert job_id(value) == 34853925


@pytest.mark.parametrize("value", spelled("34853925") + spelled("3.4853925e+07"), ids=ascii)
def test_a_job_id_in_digits_other_than_ascii_is_malformed(value):
    assert job_id(value) is None


def test_the_largest_job_id_is_one_below_no_val():
    assert job_id(str(NO_VAL - 1)) == NO_VAL - 1
    assert job_id(NO_VAL - 1) == NO_VAL - 1


@pytest.mark.parametrize("value", ["0", "0.0", "+0", "0e5", 0, 0.0])
def test_zero_names_no_job_rather_than_a_malformed_one(value):
    assert job_id(value) == 0


def test_malformed_cards_are_noted_once_with_a_count_and_the_first_card(capsys):
    note_malformed("nvidia_gpu_jobId", ["GPU-b", "GPU-c"])
    err = capsys.readouterr().err
    assert err.count("note:") == 1
    assert "2 GPU card(s) named no valid Slurm job id in nvidia_gpu_jobId, such as GPU-b" in err


def test_no_malformed_card_prints_nothing(capsys):
    note_malformed("nvidia_gpu_jobId", [])
    assert capsys.readouterr().err == ""
