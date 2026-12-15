import math
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import (
    NamedTuple,
)

from .. import _epoch, _whole
from . import config, limits, source
from .ownership import job_id, note_malformed
from .prometheus import Fetch, PrometheusClient, failure, scraped_within, warn_unknown
from .slurm import JobRecord, expand_nodelist


@dataclass(frozen=True)
class MetricSpec:
    key: str
    header: str
    metric: str
    scale: float
    decimals: int
    group: str
    reducer: str = "avg"
    agg: str = "mean"
    uuid_label: str = "UUID"
    show: bool = True
    roles: frozenset[str] = frozenset()
    slug: str = ""
    tag: str = ""
    family: str = "dcgm"
    provides: str = ""
    zero_missing: bool = False

    def __post_init__(self) -> None:
        expected = "uuid" if self.family == "nvml" else "UUID"
        if self.uuid_label != expected:
            raise ValueError(
                "%s: family %r uses the %r label, not %r"
                % (self.key, self.family, expected, self.uuid_label))

    @property
    def column(self) -> str:
        return self.provides or self.header

    @property
    def label(self) -> str:
        return self.slug or self.header.rstrip("%")

    @property
    def share_tag(self) -> str:
        return self.tag or self.label.lower()


METRICS: list[MetricSpec] = [
    MetricSpec("duty", "GPU%", "nvidia_gpu_duty_cycle", 1, 0, "default", uuid_label="uuid",
               family="nvml", roles=frozenset({"worst"})),
    MetricSpec("duty_dcgm", "GPU%", "DCGM_FI_DEV_GPU_UTIL", 1, 0, "default",
               provides="GPU%", roles=frozenset({"worst"})),
    MetricSpec("smact", "SM_ACT%", "DCGM_FI_PROF_SM_ACTIVE", 100, 1, "default",
               roles=frozenset({"worst"}), slug="SM"),
    MetricSpec("tensor", "TENSOR%", "DCGM_FI_PROF_PIPE_TENSOR_ACTIVE", 100, 1, "default"),
    MetricSpec("dram", "DRAM%", "DCGM_FI_PROF_DRAM_ACTIVE", 100, 1, "default"),
    MetricSpec("power", "POWER_W", "DCGM_FI_DEV_POWER_USAGE", 1, 0, "default",
               roles=frozenset({"worst"}), slug="POWER", tag="pw"),
    MetricSpec("power_nvml", "POWER_W", "nvidia_gpu_power_usage_milliwatts", 1e-3, 0,
               "default", uuid_label="uuid", family="nvml", provides="POWER_W",
               roles=frozenset({"worst"}), slug="POWER", tag="pw"),
    MetricSpec("occ", "OCC%", "DCGM_FI_PROF_SM_OCCUPANCY", 100, 1, "all"),
    MetricSpec("engine", "ENGINE%", "DCGM_FI_PROF_GR_ENGINE_ACTIVE", 100, 1, "all"),
    MetricSpec("hmma", "HMMA%", "DCGM_FI_PROF_PIPE_TENSOR_HMMA_ACTIVE", 100, 1, "all"),
    MetricSpec("imma", "IMMA%", "DCGM_FI_PROF_PIPE_TENSOR_IMMA_ACTIVE", 100, 1, "all"),
    MetricSpec("dfma", "DFMA%", "DCGM_FI_PROF_PIPE_TENSOR_DFMA_ACTIVE", 100, 1, "all"),
    MetricSpec("fp16", "FP16%", "DCGM_FI_PROF_PIPE_FP16_ACTIVE", 100, 1, "all"),
    MetricSpec("fp32", "FP32%", "DCGM_FI_PROF_PIPE_FP32_ACTIVE", 100, 1, "all"),
    MetricSpec("fp64", "FP64%", "DCGM_FI_PROF_PIPE_FP64_ACTIVE", 100, 1, "all"),
    MetricSpec("memcp", "MEMCP%", "DCGM_FI_DEV_MEM_COPY_UTIL", 1, 0, "all"),
    MetricSpec("pwrmax", "PWRmax_W", "DCGM_FI_DEV_POWER_USAGE", 1, 0, "all", reducer="max", agg="max"),
    MetricSpec("energy", "ENERGY_kWh", "DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION", 1 / 3.6e9, 3, "all",
               reducer="delta", agg="sum"),
    MetricSpec("fbused", "FB_USED_GB", "DCGM_FI_DEV_FB_USED", 1 / 1024, 1, "all"),
    MetricSpec("fbfree", "FB_FREE_GB", "DCGM_FI_DEV_FB_FREE", 1 / 1024, 1, "all"),
    MetricSpec("fbrsvd", "FB_RSVD_GB", "DCGM_FI_DEV_FB_RESERVED", 1 / 1024, 1, "all"),
    MetricSpec("pcietx", "PCIE_TX_MBs", "DCGM_FI_PROF_PCIE_TX_BYTES", 1e-6, 1, "all"),
    MetricSpec("pcierx", "PCIE_RX_MBs", "DCGM_FI_PROF_PCIE_RX_BYTES", 1e-6, 1, "all"),
    MetricSpec("nvlink", "NVLINK_MBs", "DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL", 1.048576, 1, "all"),
    MetricSpec("smclk", "SMCLK_MHz", "DCGM_FI_DEV_SM_CLOCK", 1, 0, "all"),
    MetricSpec("memclk", "MEMCLK_MHz", "DCGM_FI_DEV_MEM_CLOCK", 1, 0, "all"),
    MetricSpec("temp", "TEMP_C", "DCGM_FI_DEV_GPU_TEMP", 1, 0, "all"),
    MetricSpec("temp_nvml", "TEMP_C", "nvidia_gpu_temperature_celsius", 1, 0, "all",
               uuid_label="uuid", family="nvml", provides="TEMP_C"),
    MetricSpec("tempmax", "TEMPmax_C", "DCGM_FI_DEV_GPU_TEMP", 1, 0, "all", reducer="max", agg="max"),
    MetricSpec("tempmax_nvml", "TEMPmax_C", "nvidia_gpu_temperature_celsius", 1, 0, "all",
               reducer="max", agg="max", uuid_label="uuid", family="nvml", provides="TEMPmax_C"),
    MetricSpec("memtemp", "MEMTEMP_C", "DCGM_FI_DEV_MEMORY_TEMP", 1, 0, "all", zero_missing=True),
    MetricSpec("enc", "ENC%", "DCGM_FI_DEV_ENC_UTIL", 1, 0, "all"),
    MetricSpec("dec", "DEC%", "DCGM_FI_DEV_DEC_UTIL", 1, 0, "all"),
    MetricSpec("mem", "GMEM_GB", "nvidia_gpu_memory_used_bytes", 1 / 1024 ** 3, 1, "default",
               reducer="max", agg="sum", uuid_label="uuid", family="nvml",
               roles=frozenset({"memory"})),
    MetricSpec("memtot", "GMEM_TOTAL_GB", "nvidia_gpu_memory_total_bytes", 1 / 1024 ** 3, 1,
               "default", reducer="max", agg="sum", uuid_label="uuid", family="nvml",
               show=False),
]


PEAK_OF: dict[str, str] = {"tempmax": "temp", "tempmax_nvml": "temp_nvml"}


class JobGpuData(NamedTuple):
    """A job's GPU figures overall, by card and by node.

    ``failed`` gives, by header, why the query of a metric failed: its figures are unknown,
    not absent.
    """

    overall: dict = {}
    per_gpu: dict = {}
    per_node: dict = {}
    failed: dict = {}


class Derived(NamedTuple):
    key: str
    header: str
    decimals: int
    deps: tuple[str, ...]
    fn: Callable[[dict[str, float | None]], float | None]
    source: str
    roles: frozenset[str] = frozenset()


def _gmem_percent(values: dict[str, float | None]) -> float | None:
    used, total = values.get("mem"), values.get("memtot")
    if used is None or not total:
        return None
    return used / total * 100


DERIVED_COLUMNS: list[Derived] = [
    Derived("gmempct", "GMEM%", 1, ("mem", "memtot"), _gmem_percent,
            "GMEM_GB / nvidia_gpu_memory_total", roles=frozenset({"memory"})),
]


def applicable_derived(specs: list[MetricSpec]) -> list[Derived]:
    fetched = {spec.key for spec in specs}
    return [d for d in DERIVED_COLUMNS if fetched.issuperset(d.deps)]


def derived_failures(specs: list[MetricSpec], failed: dict[str, str]) -> None:
    """Name under a derived column the failure of a metric it is worked out from."""
    headers = {spec.key: spec.header for spec in specs}
    for column in applicable_derived(specs):
        lost = [failed[headers[key]] for key in column.deps if headers[key] in failed]
        if lost:
            failed[column.header] = lost[0]


def columns_for(specs: list[MetricSpec]) -> list[tuple[str, str, int]]:
    cols = [(s.key, s.header, s.decimals) for s in specs if s.show]
    for derived in applicable_derived(specs):
        from_deps = [i for i, (key, _h, _d) in enumerate(cols) if key in derived.deps]
        cols.insert(max(from_deps) + 1 if from_deps else len(cols),
                    (derived.key, derived.header, derived.decimals))
    return cols


def values_by_key(specs: list[MetricSpec], by_header: dict[str, float]
                  ) -> dict[str, float | None]:
    return {spec.key: by_header.get(spec.header) for spec in specs}


_KEY_SPEC_COLUMNS = ("GPU%", "SM_ACT%", "TENSOR%", "DRAM%", "POWER_W")
_SUMMARY_ALSO_COLUMNS = ("TEMP_C", "TEMPmax_C")


@dataclass(frozen=True)
class GpuCatalog:
    metrics: tuple[MetricSpec, ...]
    preference: tuple[str, ...]
    resolved: source.Resolution
    spec_by_header: Mapping[str, MetricSpec]
    all_specs: tuple[MetricSpec, ...]
    default_specs: tuple[MetricSpec, ...]
    key_specs: tuple[MetricSpec, ...]
    jobstats_backed_keys: tuple[str, ...]
    gpu_summary_specs: tuple[MetricSpec, ...]
    headers: tuple[str, ...]
    aliases: Mapping[str, MetricSpec]
    names: tuple[str, ...]
    order: Mapping[str, int]


class NameClash(ValueError):
    """Two metrics of the catalog answer to one name."""

    def __init__(self, name: str, first: MetricSpec, second: MetricSpec) -> None:
        super().__init__("metric name %r is claimed by both %s and %s"
                         % (name, first.header, second.header))
        self.name, self.first, self.second = name, first, second


def _alias_table(metrics: Sequence[MetricSpec],
                 resolved: source.Resolution) -> dict[str, MetricSpec]:
    table: dict[str, MetricSpec] = {}
    for spec in metrics:
        if table.setdefault(spec.key, spec) is not spec:
            raise NameClash(spec.key, table[spec.key], spec)
    for spec in resolved.specs:
        lower = spec.header.lower()
        for alias in (lower, lower.rstrip("%")):
            claimed = table.get(alias)
            if claimed is not None and claimed is not spec and claimed.column != spec.column:
                raise NameClash(alias, claimed, spec)
            table[alias] = spec
    return table


def _build(metrics: Sequence[MetricSpec],
           preference: Sequence[str]) -> GpuCatalog:
    metrics = tuple(metrics)
    preference = tuple(preference)
    resolved = source.resolve(metrics, preference, source.JOBSTATS_COLUMNS)
    default_specs = tuple(s for s in resolved.specs if s.group == "default")
    backed_keys = tuple(s.key for s in resolved.specs
                        if s.column in resolved.from_jobstats)
    summary_specs = tuple(s for s in default_specs
                          if s.column not in resolved.from_jobstats)
    return GpuCatalog(
        metrics=metrics,
        preference=preference,
        resolved=resolved,
        spec_by_header={spec.header: spec for spec in resolved.specs},
        all_specs=tuple(resolved.specs),
        default_specs=default_specs,
        key_specs=tuple(s for s in default_specs if s.column in _KEY_SPEC_COLUMNS),
        jobstats_backed_keys=backed_keys,
        gpu_summary_specs=summary_specs,
        headers=tuple(spec.header for spec in summary_specs),
        aliases=_alias_table(metrics, resolved),
        names=tuple(spec.header.lower()[:-1] if spec.header.endswith("%") else spec.key
                    for spec in resolved.specs),
        order={spec.key: i for i, spec in enumerate(metrics)},
    )


_ACTIVE: GpuCatalog = _build(METRICS, source.DEFAULT_PREFERENCE)


def catalog() -> GpuCatalog:
    return _ACTIVE


def default_view(view: str, family: str | None = None) -> list[MetricSpec]:
    active = catalog()
    pool = {"summary": tuple(s for s in active.all_specs
                             if s in active.default_specs or s.column in _SUMMARY_ALSO_COLUMNS),
            "timeseries": active.key_specs, "extended": active.all_specs}[view]
    family = family or active.resolved.leading_exporter()
    own = [spec for spec in pool if spec.family == family]
    return own or list(pool)


def set_preference(preference: tuple[str, ...]) -> None:
    global _ACTIVE
    _ACTIVE = _build(_ACTIVE.metrics, preference)


def register(extra: list[MetricSpec], preference: tuple[str, ...]) -> None:
    global _ACTIVE
    _ACTIVE = _build(source.merged_metrics(METRICS, extra, _inherit), preference)


def _inherit(builtin: MetricSpec, override: MetricSpec | None) -> MetricSpec:
    if override is None:
        return builtin
    return replace(override, group=builtin.group, roles=builtin.roles,
                   show=builtin.show, slug=builtin.slug, tag=builtin.tag,
                   provides=builtin.provides, zero_missing=builtin.zero_missing)


def scaled(spec: MetricSpec, raw: float | None) -> float | None:
    """Scale a reading, treating sensorless zero values as missing."""
    if raw is None or (spec.zero_missing and raw == 0):
        return None
    return raw * spec.scale


def spec_named(name: str) -> MetricSpec | None:
    return catalog().aliases.get(str(name).strip().lower())


def specs_named(names, running: bool = False) -> list[MetricSpec]:
    order = catalog().order
    found = {}
    for name in names:
        spec = spec_named(name)
        if spec is None or (running and spec.reducer == "delta"):
            continue
        found.setdefault(spec.column, spec)
    return [spec for spec in sorted(found.values(), key=lambda s: order[s.key])]

DESCRIPTIONS: dict[str, str] = {
    "GPU%": "NVML's duty cycle: the fraction of the run during which at least one kernel was "
            "executing on the GPU, the same number jobstats reports. Says the GPU was occupied "
            "in time, NOT how intensely: a 1-thread kernel and a full-GPU kernel both read ~100%. "
            "For a finished job this comes from the stored summary, so every view agrees. NVML stops "
            "reporting it once MIG is enabled, so it is \"-\" on a MIG node.",
    "SM_ACT%": "Fraction of time at least one warp was resident on an SM, averaged across all "
               "SMs. Distinguishes 'one SM busy' from 'all SMs busy'; low while GPU% is high "
               "means the GPU was barely loaded (parked / underfed). Measured cluster-wide it runs "
               "~20 points BELOW GPU% on 93% of active GPUs, so do not read it as "
               "\"GPU utilization\"; the gap between the two is the diagnostic signal.",
    "OCC%": "SM occupancy: the fraction of warp slots that were filled, averaged over SMs and "
            "time (active warps / the hardware max per SM). Low occupancy means kernels under-fill "
            "the GPU: small launches, or register / shared-memory limits.",
    "TENSOR%": "Fraction of time the tensor-core pipe was active. High only for mixed-precision "
               "matmul-heavy work (fp16/bf16/tf32 training or inference); ~0 means the tensor cores "
               "sat idle.",
    "DRAM%": "Fraction of time the device-memory (HBM) interface was busy moving data, a "
             "memory-bandwidth duty cycle. High while SM_ACT% is low suggests the job is "
             "memory-bound, not compute-bound.",
    "POWER_W": "Mean board power draw over the run, in watts. Compare to the GPU's TDP (~700 W for "
               "H100/H200, ~400 W for A100); near-idle watts mean the GPU was not really working.",
    "ENGINE%": "Fraction of time the graphics/compute engine had work in flight, DCGM's "
               "finer-grained analogue of GPU%. Tracks it closely over a job-length window "
               "(median |delta| 1.2, r=0.99 at 1h), so it is a usable stand-in; the two disagree "
               "far more on a single scrape, as they are scraped independently.",
    "HMMA%": "Tensor-core activity for half-precision matrix ops (fp16/bf16). A precision breakdown "
             "of TENSOR%.",
    "IMMA%": "Tensor-core activity for integer matrix ops (int8). Precision breakdown of TENSOR%: "
             "nonzero for quantized / int8 inference.",
    "DFMA%": "Tensor-core activity for double-precision matrix ops (fp64). Precision breakdown of "
             "TENSOR%: relevant to fp64 HPC on tensor cores.",
    "FP16%": "Fraction of time the (non-tensor) fp16 floating-point pipe was active.",
    "FP32%": "Fraction of time the (non-tensor) fp32 floating-point pipe was active, the default "
             "precision for much numerical code.",
    "FP64%": "Fraction of time the fp64 (double-precision) pipe was active. High for "
             "double-precision HPC (CFD, MD, dense linear algebra).",
    "MEMCP%": "Percent of time the memory-copy engine was moving data (nvidia-smi's 'Memory' "
              "utilization). Not the same as DRAM bandwidth.",
    "PWRmax_W": "Peak board power seen during the run, in watts (vs POWER_W, the mean).",
    "ENERGY_kWh": "Total energy the GPU consumed over the run, in kWh (from the monotonic energy "
                  "counter, end minus start). Useful for cost / efficiency accounting.",
    "FB_USED_GB": "Mean GPU (framebuffer) memory in use over the run, in GiB. Complements jobstats' "
                  "GMEM%, which is the PEAK: a job that loads a model then idles shows high peak but a "
                  "lower mean.",
    "FB_FREE_GB": "Mean free GPU memory over the run, in GiB.",
    "FB_RSVD_GB": "Mean GPU memory reserved by the driver/system over the run, in GiB (not available to "
                  "your job).",
    "PCIE_TX_MBs": "Mean PCIe transmit throughput (GPU -> host), in MB/s. A bottleneck if the GPU waits "
                   "on host transfers. (DCGM rate; treat the absolute value as approximate.)",
    "PCIE_RX_MBs": "Mean PCIe receive throughput (host -> GPU), in MB/s, e.g. input batches streamed to "
                   "the GPU. (DCGM rate; absolute value approximate.)",
    "NVLINK_MBs": "Mean NVLink throughput, received plus sent, in MB/s. "
                  "~0 for single-GPU jobs; nonzero indicates "
                  "multi-GPU communication (e.g. NCCL all-reduce). (DCGM rate; absolute approximate.)",
    "SMCLK_MHz": "Mean SM (core) clock frequency, in MHz. A low mean alongside high temperature / power "
                 "can indicate throttling.",
    "MEMCLK_MHz": "Mean memory clock frequency, in MHz.",
    "TEMP_C": "Mean GPU core temperature, in degrees Celsius.",
    "TEMPmax_C": "Peak GPU core temperature seen during the run, in degrees Celsius (vs TEMP_C, the mean).",
    "MEMTEMP_C": "Mean GPU memory (HBM) temperature, in degrees Celsius. "
                 "GPUs with no memory sensor (GDDR cards) show \"-\".",
    "ENC%": "Mean hardware video-encoder (NVENC) utilization. Usually 0 unless encoding video.",
    "DEC%": "Mean hardware video-decoder (NVDEC) utilization. Usually 0 unless decoding video.",
    "GMEM_GB": "GPU framebuffer memory in use, in GiB, from the NVML exporter. Peaked rather than "
               "averaged, so it is jobstats' \"GPU memory usage per node - maximum used/total\". "
               "For a finished job this comes from the stored summary, so every view agrees.",
    "GMEM_TOTAL_GB": "Total framebuffer memory on the GPU, in GiB. Fetched only to derive GMEM%; on "
                     "a MIG instance this is the slice's share, not the physical card's.",
    "GMEM%": "GMEM_GB as a percent of that GPU's total memory, the per-GPU form of the summary "
             "view's GMEM%. Named GMEM% rather than MEM% because a bare MEM% means HOST memory "
             "elsewhere. On a MIG row the total is the slice's, so the percentage is per slice.",
}

def format_number(value: float | None, decimals: int, missing: str = "-") -> str:
    """``value`` to ``decimals`` places, or ``missing`` when it is not a finite number."""
    if value is None or not math.isfinite(value):
        return missing
    if decimals:
        return ("{:.%df}" % decimals).format(value)
    return str(int(round(value)))


def format_value(spec: MetricSpec, value: float | None) -> str:
    return format_number(value, spec.decimals)


def format_by_header(header: str, value: float | None) -> str:
    return format_value(catalog().spec_by_header[header], value)


def gpu_minor_key(minor) -> tuple:
    """A sort key for a GPU id that compares with any other: 3 after 0.1, 0.1 after 0.

    Plain minor numbers and MIG ids such as 0.1 sort by their numbers, part by part; any other
    id sorts after them by its text. One key shape for every id lets a whole card and a MIG
    slice on one node be listed together.
    """
    parts = str(minor).split(".")
    if all(_whole.is_digits(part) for part in parts):
        return (0, tuple(int(part) for part in parts), "")
    return (1, (), str(minor))


def job_model(per_gpu: dict) -> str:
    models = {v.get(MODEL_KEY, "") for v in per_gpu.values() if isinstance(v, dict)}
    models.discard("")
    return models.pop() if len(models) == 1 else ""


MODEL_KEY = "__model__"


def _reduce(selector: str, reducer: str, duration: int, instant: bool = False) -> str:
    if instant and reducer != "delta":
        return selector
    if reducer == "avg":
        return "avg_over_time((%s)[%ds:])" % (selector, duration)
    if reducer == "max":
        return "max_over_time((%s)[%ds:])" % (selector, duration)
    return "(max_over_time((%s)[%ds:]) - min_over_time((%s)[%ds:]))" % (
        selector, duration, selector, duration)


def scraped(selector: str, seconds: int | None) -> str:
    """``selector`` only at steps whose newest raw sample was scraped within the last ``seconds``.

    A range query answers each step with the newest sample of the last five minutes, so a
    series that stopped reporting goes on repeating its last value. Asking that the raw
    sample's own time be strictly within each step leaves a missed scrape as a gap, keeps no
    sample older than the step, and lets no scrape stand for two steps, whether the backend's
    range windows are open or closed at their start (see :func:`scraped_within`). With
    ``seconds`` None the selector is returned as it is.
    """
    if seconds is None:
        return selector
    return "(%s and %s)" % (selector, scraped_within(selector, seconds))


def ownership_series(uuid_label: str, raw_jobid,
                     uuids: Sequence[str] = ()) -> list[tuple[str, str, str]]:
    """The series :func:`ownership_clip` reads to give a card to ``raw_jobid``, none when it
    has no clip.

    Each is the label that names its card, its selector, and the comparison its value must
    pass, "" when its selector alone names the job: the job join, and, for DCGM series where a
    site names ``[site] gpu_job_label``, that label on ``gpu_job_label_series`` too.
    """
    if not raw_jobid or uuid_label not in ("uuid", "UUID"):
        return []
    cards = '{uuid=~"^(%s)$"}' % "|".join(uuids) if uuids else ""
    out = [("uuid", config.gpu_join() + cards, " == %s" % raw_jobid)]
    label = config.gpu_job_label()
    if uuid_label == "UUID" and label:
        out.append(("UUID", '%s{%s="%s"%s}' % (
            config.gpu_job_label_series(), label, raw_jobid,
            ',UUID=~"^(%s)$"' % "|".join(uuids) if uuids else ""), ""))
    return out


def ownership_clip(uuid_label: str, raw_jobid, uuids: Sequence[str] = (),
                   fresh: int | None = None) -> str | None:
    """A clause that keeps a card's samples only while the job join names ``raw_jobid``.

    With ``fresh`` the join must also have been scraped within that many seconds of each step,
    so a join that stopped reporting does not go on attributing the card to the job.
    """
    owned = [scraped(selector, fresh) + test
             for _label, selector, test in ownership_series(uuid_label, raw_jobid, uuids)]
    if not owned:
        return None
    if uuid_label == "uuid":
        return owned[0]
    joined = 'label_replace(%s, "UUID", "$1", "uuid", "(.*)")' % owned[0]
    if len(owned) > 1:
        joined = "(%s or %s)" % (joined, owned[1])
    return "on(UUID) %s" % joined


def ownership_sources() -> list[tuple[str, str]]:
    """Each configured way a card is given to a job, as its name and a selector of the cards.

    Collection reads both: the job join, and, where a site names ``[site] gpu_job_label``, that
    label on the DCGM series ``gpu_job_label_series`` names, which discovery and the ownership
    clip fall back to when the join names nothing.
    """
    out = []
    join = config.gpu_join()
    if join:
        out.append((repr(join), join))
    label = config.gpu_job_label()
    if label:
        series = config.gpu_job_label_series()
        out.append(("the %s label on %s" % (label, series), '%s{%s!=""}' % (series, label)))
    return out


def window_query(spec: MetricSpec, uuids: list[str], duration: int,
                 clip: str | None = None, instant: bool = False) -> str:
    regex = "^(" + "|".join(uuids) + ")$"
    selector = '%s{%s=~"%s"}' % (spec.metric, spec.uuid_label, regex)
    if clip:
        selector = "%s and %s" % (selector, clip)
    return _reduce(selector, spec.reducer, duration, instant)


NAME_LABEL = "jsname"


def group_key(spec: MetricSpec) -> tuple[str, str]:
    return (spec.reducer, spec.uuid_label)


def grouped_window_query(reducer: str, uuid_label: str, metrics: list[str],
                         uuids: list[str], duration: int,
                         instant: bool = False, clip: str | None = None) -> str:
    names = "^(" + "|".join(sorted(set(metrics))) + ")$"
    regex = "^(" + "|".join(uuids) + ")$"
    inner = '{__name__=~"%s",%s=~"%s"}' % (names, uuid_label, regex)
    if clip:
        inner = "(%s and %s)" % (inner, clip)
    selector = ('label_replace(%s,"%s","$1","__name__","(.*)")'
                % (inner, NAME_LABEL))
    return _reduce(selector, reducer, duration, instant)


def _store_value(per_uuid: dict[str, dict], spec: MetricSpec, series: dict) -> bool:
    """Stores ``series``' reading for its card, and says whether it did.

    An unknown reading (see :func:`sgpu._whole.sample`) is not stored, as a reading that never
    arrived.
    """
    labels = series["metric"]
    uuid = (labels.get(spec.uuid_label) or labels.get("uuid") or labels.get("UUID"))
    if uuid not in per_uuid:
        return False
    try:
        reading = _whole.sample(series["value"][1])
    except (KeyError, IndexError, TypeError):
        return False
    value = scaled(spec, reading)
    if value is None:
        return False
    per_uuid[uuid][spec.header] = value
    return True


def _collect_per_spec(per_uuid, specs, uuids, duration, at, client, timeout,
                      instant: bool = False, raw_jobid=None,
                      failed: dict[str, str] | None = None) -> None:
    for spec in specs:
        clip = ownership_clip(spec.uuid_label, raw_jobid, uuids)
        try:
            found = client.query(window_query(spec, uuids, duration, clip=clip,
                                              instant=instant),
                                 at, timeout)
        except Exception as exc:
            if failed is not None:
                failed[spec.header] = "the %s summary query failed: %s" % (spec.header,
                                                                           failure(exc))
            continue
        for series in found:
            _store_value(per_uuid, spec, series)


def collect_window(per_uuid: dict[str, dict], specs: list[MetricSpec], uuids: list[str],
                   duration: int, at, client: PrometheusClient,
                   timeout: float | None, instant: bool = False,
                   raw_jobid=None, failed: dict[str, str] | None = None) -> None:
    """Each card's figure of each metric over the window, into ``per_uuid``.

    Metrics that share a reducer are asked in one query, and one by one when it stores
    nothing. A metric whose own query fails adds why to ``failed``, when given, under its
    header.
    """
    groups: dict[tuple[str, str], list[MetricSpec]] = {}
    for spec in specs:
        groups.setdefault(group_key(spec), []).append(spec)

    for (reducer, uuid_label), members in groups.items():
        if len(members) == 1:
            _collect_per_spec(per_uuid, members, uuids, duration, at, client, timeout,
                              instant, raw_jobid, failed)
            continue
        by_metric: dict[str, list[MetricSpec]] = {}
        for spec in members:
            by_metric.setdefault(spec.metric, []).append(spec)
        query = grouped_window_query(reducer, uuid_label, list(by_metric), uuids,
                                     duration, instant,
                                     clip=ownership_clip(uuid_label, raw_jobid, uuids))
        try:
            found = client.query(query, at, timeout)
        except Exception:
            found = []
        stored = 0
        for series in found:
            for spec in by_metric.get(series["metric"].get(NAME_LABEL), ()):
                stored += _store_value(per_uuid, spec, series)
        if not stored:
            _collect_per_spec(per_uuid, members, uuids, duration, at, client, timeout,
                              instant, raw_jobid, failed)


def _jobid_query(record: JobRecord, any_cluster: bool = False) -> str:
    cluster = "" if any_cluster else config.cluster_matcher(record.cluster)
    return ("max_over_time(timestamp(%s{%s} == %s)[%ds:])"
            % (config.gpu_join(), cluster, record.jobid_raw, record.duration))


def gpu_from_series(metric: dict) -> dict | None:
    uuid = metric.get("UUID") or metric.get("uuid")
    if not uuid:
        return None
    return {"uuid": uuid,
            "node": config.host_of(metric),
            "minor": str(metric.get("gpu", metric.get("minor_number", "?"))),
            "model": metric.get("modelName", metric.get("name", ""))}


def _sorted_gpus(gpus: list[dict]) -> list[dict]:
    return sorted(gpus, key=lambda g: (g["node"], gpu_minor_key(g["minor"])))


DISCOVERY_BUCKET_SECONDS = 3600


LOOKBACK_SECONDS = 300


def _last_claim(series: dict) -> float:
    try:
        claimed = _whole.sample(series["value"][1])
    except (KeyError, IndexError, TypeError):
        claimed = None
    return math.inf if claimed is None else claimed


def _held_at(record: JobRecord, at: int, client: PrometheusClient,
             timeout: float | None) -> set:
    cluster = config.cluster_matcher(record.cluster)
    try:
        rows = client.query("%s{%s} == %s" % (config.gpu_join(), cluster, record.jobid_raw),
                            at, timeout)
    except Exception:
        return set()
    return {g["uuid"] for g in (gpu_from_series(r.get("metric", {})) for r in rows) if g}


def drop_carryover(claims: list[tuple[dict, float]], record: JobRecord,
                   client: PrometheusClient, timeout: float | None) -> list[dict]:
    """Drop a card that claims this run only inside the lookback, having already claimed the raw id at start.

    A run shorter than the lookback keeps every card, since they cannot be told apart."""
    gpus = [g for g, _last in claims]
    if not record.start:
        return gpus
    cutoff = record.start + LOOKBACK_SECONDS + int(getattr(client, "sampling_period", 60) or 60)
    early = {g["uuid"] for g, last in claims if last <= cutoff}
    if not early or early == {g["uuid"] for g in gpus}:
        return gpus
    carried = early & _held_at(record, record.start, client, timeout)
    return [g for g in gpus if g["uuid"] not in carried]


def on_record_nodes(gpus: list[dict], record: JobRecord,
                    timeout: float | None) -> list[dict]:
    """The cards on the record's nodes; scontrol, when the node list needs it, gets ``timeout``."""
    allowed = {config.short_host(n) for n in expand_nodelist(record.nodelist, timeout)}
    if not allowed:
        return gpus
    return [g for g in gpus if config.short_host(g["node"]) in allowed]


def _wanted_records(records: dict[str, JobRecord], jobids: list[str]) -> list[JobRecord]:
    return [records[jid] for jid in jobids
            if jid in records and records[jid].gpus
            and records[jid].jobid_raw and records[jid].duration
            and job_id(records[jid].jobid_raw)]


def _busy_spans(records: Sequence[JobRecord]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for lo, hi in sorted((r.end - (r.duration or 0), r.end) for r in records):
        if spans and lo <= spans[-1][1] + DISCOVERY_BUCKET_SECONDS:
            spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
        else:
            spans.append((lo, hi))
    return spans


def _discovery_buckets(spans: Sequence[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    for lo, hi in spans:
        at = lo
        while at < hi:
            upto = min(at + DISCOVERY_BUCKET_SECONDS, hi)
            yield at, upto
            at = upto


def batch_discovery_pays(records: dict[str, JobRecord], jobids: list[str]) -> bool:
    """True when the hourly scan of the jobs asks fewer queries than one discovery per job."""
    wanted = _wanted_records(records, jobids)
    return bool(wanted) and sum(1 for _ in _discovery_buckets(_busy_spans(wanted))) < len(wanted)


def discover_gpus_batch(records: dict[str, JobRecord], jobids: list[str],
                        client: PrometheusClient,
                        timeout: float | None) -> dict[str, list[dict]]:
    wanted = _wanted_records(records, jobids)
    if not wanted:
        return {}
    by_raw: dict[int, list[JobRecord]] = {}
    for record in wanted:
        raw = job_id(record.jobid_raw)
        if raw:
            by_raw.setdefault(raw, []).append(record)
    if not by_raw:
        return {}

    step = max(1, int(getattr(client, "sampling_period", 60) or 60))
    client = Fetch(client)
    selector = "%s{%s}" % (config.gpu_join(), config.cluster_matcher(wanted[0].cluster))
    found: dict[str, list[dict]] = {}
    malformed: set[str] = set()
    for at, upto in _discovery_buckets(_busy_spans(wanted)):
        try:
            series = client.query_range(selector, at, upto, step, timeout)
        except Exception:
            series = []
        seen: dict[int, list[tuple[dict, int]]] = {}
        for one in series:
            gpu = gpu_from_series(one.get("metric", {}))
            if not gpu:
                continue
            for stamp, value in one.get("values", ()):
                raw, moment = job_id(value), _epoch.instant(stamp)
                if raw is None:
                    malformed.add(gpu["uuid"])
                elif raw in by_raw and moment is not None:
                    seen.setdefault(raw, []).append((gpu, moment))
        for raw, hits in seen.items():
            for record in by_raw[raw]:
                start = record.end - record.duration
                claims = found.setdefault(record.jobid, {})
                for gpu, stamp in hits:
                    if start <= stamp <= record.end:
                        last = claims.get(gpu["uuid"], (gpu, stamp))[1]
                        claims[gpu["uuid"]] = (gpu, max(last, stamp))
    note_malformed(config.gpu_join(), sorted(malformed))
    kept = {}
    for jid, claims in found.items():
        gpus = on_record_nodes([g for g, _t in claims.values()], records[jid], timeout)
        on_nodes = {g["uuid"] for g in gpus}
        kept[jid] = drop_carryover([c for u, c in claims.items() if u in on_nodes],
                                   records[jid], client, timeout)
    return {jid: _sorted_gpus(gpus) for jid, gpus in kept.items() if gpus}


class DiscoveryFailed(Exception):
    """No card was found and a discovery query failed, so the job's cards are unknown, not none."""


def discover_gpus(record: JobRecord, client: PrometheusClient,
                  timeout: float | None, strict: bool = False) -> list[dict]:
    """The job's cards: those its GPU-to-job join names, else those its job label names.

    A query that fails reads as no answer. With ``strict``, finding no card after one failed
    raises DiscoveryFailed instead of returning none, since the cards are then unknown.
    """
    if not (record.gpus and record.jobid_raw and record.duration):
        return []
    found, failure = _asked(client, _jobid_query(record), record.end, timeout)
    claims = [(g, _last_claim(s)) for g, s in ((gpu_from_series(s["metric"]), s)
                                                for s in found) if g]
    if claims:
        on_nodes = {g["uuid"] for g in on_record_nodes([g for g, _t in claims], record, timeout)}
        return _sorted_gpus(drop_carryover([c for c in claims if c[0]["uuid"] in on_nodes],
                                           record, client, timeout))
    labelled, label_failure = _labelled_gpus(record, client, timeout)
    failure = failure or label_failure
    gpus = _sorted_gpus(on_record_nodes(labelled, record, timeout))
    if strict and failure is not None and not gpus:
        raise DiscoveryFailed(str(failure) or type(failure).__name__) from failure
    return gpus


def cluster_mismatch(record: JobRecord, client: PrometheusClient,
                     timeout: float | None) -> str:
    """Why discovery found no card for the run when the cluster matcher hid them, else "".

    Asks the join again with no matcher and keeps the cards on the record's own nodes. Empty
    when no matcher applies, when the record names no node, when the query fails, or when
    the join names the run on none of its nodes' cards.
    """
    matcher = config.cluster_matcher(record.cluster)
    if not (matcher and record.gpus and record.jobid_raw and record.duration):
        return ""
    nodes = {config.short_host(n) for n in expand_nodelist(record.nodelist, timeout)}
    if not nodes:
        return ""
    try:
        found = client.query(_jobid_query(record, any_cluster=True), record.end, timeout)
    except Exception:
        return ""
    cards = [g for g in (gpu_from_series(s.get("metric", {})) for s in found)
             if g and config.short_host(g["node"]) in nodes]
    if not cards:
        return ""
    return ("the GPU join names it on %d card(s) of its nodes, none with %s. Set [site] "
            "cluster_label to the label that carries the Slurm cluster on %s, or to \"\" for "
            "an exporter that serves one cluster" % (len(cards), matcher, config.gpu_join()))


def _asked(client: PrometheusClient, query: str, at,
           timeout: float | None) -> tuple[list[dict], Exception | None]:
    """The answer to ``query``, or no series and the failure when the query fails."""
    try:
        return client.query(query, at, timeout), None
    except Exception as exc:
        return [], exc


def _labelled_gpus(record: JobRecord, client: PrometheusClient,
                   timeout: float | None) -> tuple[list[dict], Exception | None]:
    """The cards the job label names, and the failure of the query when it fails."""
    label = config.gpu_job_label()
    if not label:
        return [], None
    query = 'max_over_time((%s{%s="%s"})[%ds:])' % (
        config.gpu_job_label_series(), label, record.jobid_raw, record.duration)
    rows, failure = _asked(client, query, record.end, timeout)
    return [g for g in (gpu_from_series(r["metric"]) for r in rows) if g], failure


def dcgm_for_job(record: JobRecord, specs: list[MetricSpec], client: PrometheusClient,
                 timeout: float | None,
                 gpus_found: list[dict] | None = None,
                 nodename: str | None = None, gpu_ids=(),
                 average: bool = False) -> JobGpuData:
    """The job's figures, asked as one fetch (see :class:`Fetch`).

    A metric whose query failed, and that no stored figure stands in for, is named under
    ``failed``.
    """
    if not (record.gpus and record.jobid_raw and record.duration):
        return JobGpuData()
    client = Fetch(client)
    if gpus_found is None:
        gpus_found = discover_gpus(record, client, timeout)
    if nodename:
        gpus_found = [g for g in gpus_found if g["node"] == nodename]
    if gpu_ids:
        wanted = {str(x) for x in gpu_ids}
        gpus_found = [g for g in gpus_found if str(g["minor"]) in wanted]
    gpus = [(g["node"], g["minor"], g["uuid"]) for g in gpus_found]
    uuids = [g["uuid"] for g in gpus_found]
    models = {g["uuid"]: g["model"] for g in gpus_found}
    if not uuids:
        return JobGpuData()

    per_uuid: dict[str, dict] = {uuid: {} for uuid in uuids}
    failed: dict[str, str] = {}
    collect_window(per_uuid, specs, uuids, record.duration, record.end, client, timeout,
                   instant=record.unfinished and not average,
                   raw_jobid=record.jobid_raw, failed=failed)

    per_gpu = {}
    for node, minor, uuid in gpus:
        values = per_uuid.get(uuid, {})
        values[MODEL_KEY] = models.get(uuid, "")
        per_gpu[(node, minor)] = values
    overall = pool_uuids(per_uuid, specs, uuids)
    by_node: dict[str, list[str]] = {}
    for node, _minor, uuid in gpus:
        by_node.setdefault(node, []).append(uuid)
    per_node = {node: pool_uuids(per_uuid, specs, uuids_here)
                for node, uuids_here in by_node.items()}
    _prefer_stored(record, specs, per_gpu, per_node, overall)
    _add_derived(specs, [*per_gpu.values(), *per_node.values(), overall])
    derived_failures(specs, failed)
    return JobGpuData(overall, per_gpu, per_node,
                      {header: why for header, why in failed.items() if header not in overall})


def pool_and_derive(per_uuid: dict[str, dict], specs: list[MetricSpec],
                    uuids: list[str]) -> dict[str, float]:
    pooled = pool_uuids(per_uuid, specs, uuids)
    _add_derived(specs, [pooled])
    return pooled


def _combined(values: Sequence[float], agg: str) -> float:
    """Several cards' figures as one, by ``agg``: their sum, their highest or their mean."""
    return (sum(values) if agg == "sum" else max(values) if agg == "max"
            else sum(values) / len(values))


def pool_uuids(per_uuid: dict[str, dict], specs: list[MetricSpec],
               uuids: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for spec in specs:
        values = [per_uuid[u][spec.header] for u in uuids
                  if u in per_uuid and spec.header in per_uuid[u]]
        if values:
            out[spec.header] = _combined(values, spec.agg)
    return out


def stored_per_gpu(record: JobRecord, field: str) -> dict[tuple[str, str], float]:
    """Each card's ``field`` in the job's stored summary.

    A value that is not a number, or is NaN or an infinity, is unknown and is left out.
    """
    found: dict[tuple[str, str], float] = {}
    for node, info in (record.stats or {}).get("nodes", {}).items():
        for minor, value in (info.get(field) or {}).items():
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number):
                found[(node, str(minor))] = number
    return found


def _prefer_stored(record: JobRecord, specs: list[MetricSpec],
                   per_gpu: dict[tuple[str, str], dict], per_node: dict[str, dict],
                   overall: dict[str, float]) -> None:
    """The stored summary's figures in place of Prometheus's, where the catalog prefers it.

    A card takes its own stored figure, and a node and the job pool the stored figures of
    their cards by the metric's own ``agg``, so each level of a column comes from the same
    source and means the same whichever source served it.
    """
    from_jobstats = catalog().resolved.from_jobstats
    by_column = {spec.column: spec for spec in specs}
    for column, field in source.JOBSTATS_COLUMNS.items():
        if column not in from_jobstats:
            continue
        spec = by_column.get(column)
        if spec is None:
            continue
        stored = stored_per_gpu(record, field)
        if not stored:
            continue
        on_node: dict[str, list[float]] = {}
        for node_minor, value in stored.items():
            if node_minor in per_gpu:
                per_gpu[node_minor][spec.header] = value * spec.scale
            on_node.setdefault(node_minor[0], []).append(value)
        for node, values in on_node.items():
            if node in per_node:
                per_node[node][spec.header] = _combined(values, spec.agg) * spec.scale
        overall[spec.header] = _combined(list(stored.values()), spec.agg) * spec.scale


def _add_derived(specs: list[MetricSpec], rows: Sequence[dict]) -> None:
    derived = applicable_derived(specs)
    if not derived:
        return
    for values in rows:
        keyed = values_by_key(specs, values)
        for column in derived:
            computed = column.fn(keyed)
            if computed is not None:
                values[column.header] = computed


def compute_dcgm(records: dict[str, JobRecord], jobids: list[str],
                 specs: list[MetricSpec], client: PrometheusClient,
                 timeout: float | None, workers: int,
                 nodename: str | None = None,
                 gpu_ids=(), average: bool = False) -> dict[str, JobGpuData]:
    gpu_jobs = [jid for jid in jobids if jid in records and records[jid].gpus]
    if not gpu_jobs:
        return {}

    workers = max(1, min(workers, len(gpu_jobs)))
    discovered = (discover_gpus_batch(records, gpu_jobs, client, timeout)
                  if batch_discovery_pays(records, gpu_jobs) else {})
    narrow = {"nodename": nodename, "gpu_ids": gpu_ids, "average": average}
    limit = limits.current()

    def measured(jid: str) -> JobGpuData:
        if limit.expired():
            limit.cut_job(jid)
            return JobGpuData()
        try:
            return dcgm_for_job(records[jid], specs, client, timeout,
                                gpus_found=discovered.get(jid), **narrow)
        finally:
            if limit.expired():
                limit.cut_job(jid)
            limits.progress().update(measured=1)

    results: dict[str, JobGpuData] = {}
    if workers == 1:
        results = {jid: measured(jid) for jid in gpu_jobs}
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(measured, jid): jid for jid in gpu_jobs}
            for future, jid in futures.items():
                try:
                    results[jid] = future.result()
                except Exception:
                    results[jid] = JobGpuData()
    for jid, found in results.items():
        if jid not in limit.cut:
            warn_unknown(jid, found.failed)
    if not (nodename or gpu_ids):
        _note_cluster_mismatch(records, results, client, timeout)
    return results


def _note_cluster_mismatch(records: dict[str, JobRecord], results: dict[str, JobGpuData],
                           client: PrometheusClient, timeout: float | None) -> None:
    """One note when the cluster matcher hid the cards of a finished job that found none.

    Asks only about finished jobs whose discovery found no card, at most once each, and
    stops at the first one the matcher explains.
    """
    empty = [jid for jid, data in results.items()
             if not data.per_gpu and not records[jid].unfinished]
    for jid in empty:
        why = cluster_mismatch(records[jid], client, timeout)
        if why:
            print("note: no GPU card was found for %d finished job(s).\n      For job %s, %s."
                  % (len(empty), jid, why), file=sys.stderr)
            return
