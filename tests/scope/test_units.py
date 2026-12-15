import pytest

from sgpu.scope import units


@pytest.mark.parametrize("header,unit", [
    ("GPU%", "percent"),
    ("NVLINK_MBs", "MB/s"),
    ("POWER_W", "W"),
    ("TEMP_C", "Celsius"),
    ("SMCLK_MHz", "MHz"),
    ("FB_USED_GB", "GiB"),
    ("ENERGY_kWh", "kWh"),
    ("CPU-MEM", "GiB"),
    ("GPU-MEM", "GiB"),
    ("unknown", ""),
])
def test_unit_of_a_column_header(header, unit):
    assert units.unit_of(header) == unit


def test_every_catalog_cgroup_derived_and_jobstats_header_has_a_unit():
    from sgpu.scope import cpu, dcgm, jobstats

    catalog = dcgm.catalog()
    headers = [
        *catalog.headers,
        *(spec.header for spec in cpu.CGROUP_METRICS),
        *(spec.header for spec in dcgm.applicable_derived(list(catalog.all_specs))),
        *jobstats.UNIT_HEADERS,
    ]
    for header in headers:
        assert units.unit_of(header), header


def test_alloc_reads_what_slurm_granted_out_of_one_tres_string():
    got = units.alloc_of("billing=48,cpu=48,gres/gpu=4,mem=512G,node=2")
    assert got.cpus == 48
    assert got.gpus == 4
    assert got.nodes == 2
    assert got.mem_bytes == 512 * 1024 ** 3


def test_a_typed_gpu_request_is_summed_when_there_is_no_untyped_total():
    assert units.alloc_of("cpu=8,gres/gpu:h100=2,gres/gpu:a100=1").gpus == 3


def test_an_untyped_total_wins_over_the_typed_spelling():
    assert units.alloc_of("gres/gpu=4,gres/gpu:h100=4").gpus == 4


def test_a_blank_or_absent_tres_is_zeros_rather_than_a_raise():
    assert units.alloc_of("") == units.Alloc()
    assert units.alloc_of(None) == units.Alloc()
    assert units.alloc_of("billing=1").cpus == 0


@pytest.mark.parametrize("value", ["inf", "nan", "1.5", "-2", "1_6", "1e30", "junk"])
def test_a_count_that_is_no_whole_number_is_unknown_and_never_raises(value):
    got = units.alloc_of("cpu={0},node={0},gres/gpu={0},mem=8G".format(value))
    assert got == units.Alloc(cpus=0, mem_bytes=8 * 1024 ** 3, nodes=0, gpus=0)


def test_a_typed_gpu_count_that_is_no_whole_number_leaves_the_sum_unknown():
    assert units.alloc_of("gres/gpu:h100=1.5,gres/gpu:a100=2").gpus == 0
    assert units.alloc_of("gres/gpu=inf,gres/gpu:h100=2").gpus == 2


def test_a_memory_size_too_large_for_a_float_is_unknown_and_never_raises():
    assert units.alloc_of("cpu=4,mem=" + "9" * 400).mem_bytes == 0


def test_a_duration_under_the_cpu_key_does_not_become_a_cpu_count():
    """`cpu` is a count in AllocTRES and a duration in TRESUsageInTot."""
    assert units.alloc_of("cpu=00:16:35").cpus == 0


def test_the_two_unbounded_limits_are_none_rather_than_a_parse_failure():
    for text in ("UNLIMITED", "Partition_Limit", "partition_limit"):
        assert units.timelimit_seconds(text) is None, text


def test_a_real_limit_is_seconds():
    assert units.timelimit_seconds("1-00:00:00") == 86400
    assert units.timelimit_seconds("02:30:00") == 9000
    assert units.timelimit_seconds("30:00") == 1800


def test_an_unreadable_limit_is_none_not_zero():
    assert units.timelimit_seconds("") is None
    assert units.timelimit_seconds("nonsense") is None
