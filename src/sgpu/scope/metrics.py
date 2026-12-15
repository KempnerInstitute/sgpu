from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from . import cpu, dcgm

WORST = "worst"
MEMORY = "memory"


@dataclass(frozen=True)
class Catalog:
    specs: tuple
    by_header: Mapping[str, object]
    position: Mapping[str, int]


def _build(gpu, host) -> Catalog:
    specs = tuple(gpu.all_specs) + tuple(dcgm.DERIVED_COLUMNS) + tuple(host.metrics)
    return Catalog(
        specs=specs,
        by_header={spec.header: spec for spec in specs},
        position={spec.header: i for i, spec in enumerate(specs)},
    )


_CACHE = (None, None, None)


def catalog() -> Catalog:
    global _CACHE
    gpu, host = dcgm.catalog(), cpu.catalog()
    if _CACHE[0] is not gpu or _CACHE[1] is not host:
        _CACHE = (gpu, host, _build(gpu, host))
    return _CACHE[2]


def spec_for(header: str) -> object | None:
    return catalog().by_header.get(header)


def with_role(role: str) -> list:
    return [spec for spec in catalog().specs
            if role in getattr(spec, "roles", frozenset())]


def headers_with_role(role: str) -> tuple[str, ...]:
    return tuple(spec.header for spec in with_role(role))


def has_role(header: str, role: str) -> bool:
    spec = spec_for(header)
    return bool(spec is not None and role in getattr(spec, "roles", frozenset()))


def label(header: str) -> str:
    spec = spec_for(header)
    return spec.label if spec is not None else header.rstrip("%")


def share_tag(header: str) -> str:
    spec = spec_for(header)
    return spec.share_tag if spec is not None else header.rstrip("%").lower()


def votable(headers: Sequence[str]) -> list[str]:
    return [h for h in headers if h.endswith("%") and not has_role(h, MEMORY)]


HOST_FAMILIES = frozenset({"cgroup", "slurm"})


def on_gpu(header: str) -> bool:
    spec = spec_for(header)
    return spec is not None and getattr(spec, "family", "") not in HOST_FAMILIES


def in_catalog_order(headers) -> list[str]:
    position = catalog().position
    known = [h for h in headers if h in position]
    unknown = [h for h in headers if h not in position]
    return sorted(known, key=position.__getitem__) + unknown
