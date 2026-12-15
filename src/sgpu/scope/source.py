from collections.abc import Iterable, Sequence
from typing import NamedTuple

from sgpu import _cliutil

from .errors import ScopeError

SOURCES: tuple[str, ...] = ("jobstats", "dcgm", "nvml")
HOST_SOURCES: tuple[str, ...] = ("jobstats", "cgroup", "slurm")
DEFAULT_PREFERENCE: tuple[str, ...] = SOURCES
DEFAULT_HOST_PREFERENCE: tuple[str, ...] = HOST_SOURCES

EXPORTERS: tuple[str, ...] = ("dcgm", "nvml", "cgroup", "slurm")

JOBSTATS_COLUMNS: dict[str, str] = {
    "GPU%": "gpu_utilization",
    "GMEM_GB": "gpu_used_memory",
    "GMEM_TOTAL_GB": "gpu_total_memory",
}

JOBSTATS_HOST_COLUMNS: tuple[str, ...] = ("CPU%", "MEM%")

RETIRED_SOURCES: dict[str, str] = {"blob": "jobstats"}


class Resolution(NamedTuple):
    specs: tuple = ()
    from_jobstats: frozenset[str] = frozenset()
    preference: tuple[str, ...] = DEFAULT_PREFERENCE

    def source_of(self, header: str) -> str:
        if header in self.from_jobstats:
            return "jobstats"
        for spec in self.specs:
            if spec.column == header:
                return spec.family
        return "?"

    def leading_exporter(self) -> str:
        for name in self.preference:
            if name in EXPORTERS:
                return name
        return EXPORTERS[0]


    def by_source(self) -> list[tuple[str, tuple[str, ...]]]:
        groups: dict[str, list[str]] = {}
        for spec in self.specs:
            name = "jobstats" if spec.column in self.from_jobstats else spec.family
            groups.setdefault(name, []).append(spec.column)
        return [(name, tuple(groups[name])) for name in self.preference if name in groups]


def parse_preference(value, where: str = "[gpu] source",
                     allowed: Sequence[str] = SOURCES) -> tuple[str, ...]:
    if isinstance(value, str):
        names = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple)):
        names = [str(part).strip() for part in value]
    else:
        raise ScopeError("%s must be a source name or a list of them, not %s"
                            % (where, _cliutil.shown(value)))
    names = [name.lower() for name in names if name]
    if not names:
        raise ScopeError("%s names no sources; it takes %s"
                            % (where, ", ".join(allowed)))
    retired = [name for name in names if name in RETIRED_SOURCES]
    if retired:
        raise ScopeError("%s: %s is no longer a source name; use %s"
                            % (where, ", ".join(sorted(set(retired))),
                               ", ".join(sorted({RETIRED_SOURCES[n] for n in retired}))))
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise ScopeError("%s has no source %s; it takes %s"
                            % (where, ", ".join(_cliutil.redact_value(n) for n in sorted(set(unknown))),
                               ", ".join(allowed)))
    seen: list[str] = []
    for name in names:
        if name not in seen:
            seen.append(name)
    return tuple(seen) + tuple(name for name in allowed if name not in seen)


def merged_metrics(builtins: Sequence, extra: Sequence, inherit) -> tuple:
    by_key = {spec.key: spec for spec in extra}
    merged = [inherit(builtin, by_key.pop(builtin.key, None)) for builtin in builtins]
    return tuple(merged + [spec for spec in extra if spec.key in by_key])


def _rank(preference: Sequence[str]) -> dict[str, int]:
    return {name: i for i, name in enumerate(preference)}


def resolve(specs: Iterable, preference: Sequence[str] = DEFAULT_PREFERENCE,
            jobstats_columns: Iterable[str] = ()) -> Resolution:
    order = tuple(preference)
    rank = _rank(order)
    servable = set(jobstats_columns)
    catalog = list(specs)
    position = {spec.key: i for i, spec in enumerate(catalog)}

    candidates: dict[str, list] = {}
    for spec in catalog:
        candidates.setdefault(spec.column, []).append(spec)

    chosen: list = []
    from_jobstats: list[str] = []
    for column, options in candidates.items():
        best = min(options, key=lambda s: (rank.get(s.family, len(order)),
                                           EXPORTERS.index(s.family)
                                           if s.family in EXPORTERS else len(EXPORTERS)))
        if column in servable and rank.get("jobstats", len(order)) < rank.get(
                best.family, len(order)):
            from_jobstats.append(column)
        chosen.append(best)

    chosen.sort(key=lambda s: position.get(s.key, len(position)))
    return Resolution(specs=tuple(chosen), from_jobstats=frozenset(from_jobstats),
                      preference=order)
