
from . import config
from .jobstats import store_as
from .prometheus import PrometheusClient, query_value

FIELDS: tuple[tuple[str, str, str], ...] = (
    ("gpu_utilization", "nvidia_gpu_duty_cycle", "avg"),
    ("gpu_used_memory", "nvidia_gpu_memory_used_bytes", "max"),
    ("gpu_total_memory", "nvidia_gpu_memory_total_bytes", "max"),
)

SUMMARY_FIELDS = {"GPU%": ("gpu_utilization",),
                  "GMEM%": ("gpu_used_memory", "gpu_total_memory")}


def window_query(metric: str, reducer: str, raw_jobid: str, duration: int,
                 instant: bool = False) -> str:
    selector = "(%s and %s == %s)" % (metric, config.gpu_join(), raw_jobid)
    if instant:
        return selector
    return "%s_over_time(%s[%ds:])" % (reducer, selector, duration)


def per_gpu_stats(raw_jobid: str, duration: int, at, client: PrometheusClient,
                  timeout: float | None = None,
                  instant: bool = False,
                  failed: dict[str, str] | None = None) -> dict[str, dict]:
    """Each host's figures by field and card. A query that fails adds why to ``failed``, when
    given, under its field."""
    nodes: dict[str, dict] = {}
    for field, metric, reducer in FIELDS:
        query = window_query(metric, reducer, raw_jobid, duration, instant)
        lost: list[str] = []
        for labels, value in query_value(client, query, at, timeout, lost):
            if value is None:
                continue
            minor = str(labels.get("minor_number", "?"))
            nodes.setdefault(config.host_of(labels), {}).setdefault(
                field, {})[minor] = store_as(field, value)
        if lost and failed is not None:
            failed[field] = "the %s query failed: %s" % (metric, lost[0])
    return nodes
