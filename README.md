<p align="center">
  <img src="docs/assets/logo.svg" alt="sgpu logo: a GPU chip with a utilization chart on its die" width="180">
</p>

<p align="center">
  <a href="https://github.com/KempnerInstitute/sgpu/actions/workflows/ci.yml"><img src="https://github.com/KempnerInstitute/sgpu/actions/workflows/ci.yml/badge.svg" height="16" alt="CI"></a>
  <a href="https://codecov.io/gh/KempnerInstitute/sgpu"><img src="https://codecov.io/gh/KempnerInstitute/sgpu/graph/badge.svg" height="16" alt="codecov"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" height="16" alt="License: MIT"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10+-blue.svg" height="16" alt="Python 3.10+"></a>
  <a href="https://slurm.schedmd.com/"><img src="https://img.shields.io/badge/scheduler-Slurm-2a7ab0.svg" height="16" alt="Scheduler: Slurm"></a>
  <a href="https://github.com/NVIDIA/dcgm-exporter"><img src="https://img.shields.io/badge/telemetry-DCGM%20%7C%20NVML-76b900.svg" height="16" alt="Telemetry: DCGM and NVML"></a>
  <a href="docs/mcp.md"><img src="https://img.shields.io/badge/agent--ready-MCP-4c8eda.svg" height="16" alt="Agent-ready: MCP"></a>
  <a href="#documentation"><img src="https://img.shields.io/badge/docs-in%20repo-0a7bbd.svg" height="16" alt="Docs in repo"></a>
  <a href="https://github.com/KempnerInstitute/sgpu/releases/tag/v0.1.1"><img src="https://img.shields.io/badge/release-v0.1.1-14154c.svg" height="16" alt="Release v0.1.1"></a>
  <a href="https://pypi.org/project/sgpu-tools/"><img src="https://img.shields.io/pypi/v/sgpu-tools.svg" height="16" alt="PyPI: sgpu-tools"></a>
</p>

# sgpu

Allocated GPUs can sit idle. On a shared Slurm cluster, users and operators cannot easily see
when this happens.

sgpu turns Slurm job records and Prometheus GPU telemetry into per-job efficiency reports,
per-scrape series, a finished-job archive, and terminal or HTML views. It supports DCGM and
NVML exporters. Operators can find idle GPU jobs
and notify owners.

Harvard's Kempner Institute developed sgpu for the Kempner AI cluster within FAS Research
Computing. Configure partitions, paths, endpoints, labels and thresholds for your cluster; see
[docs/configuration.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/configuration.md).

<p>
  <img src="docs/figures/scope-timeseries.svg" alt="One job's GPU metrics per scrape on a shared axis, with minimum, mean, maximum and last value beneath" width="800">
</p>

One job's metrics, one axis. GPU% averages 98.5, SM_ACT% 34.6 and TENSOR% 3.1. Here, 
kernels keep the card busy but barely use its tensor cores.

<p>
  <img src="docs/figures/scope-efficiency.svg" alt="Average efficiency bars across the last fifteen finished jobs" width="640">
</p>

Filled bars show use; gray shows idle.

| Command | What it does | Guide |
|---|---|---|
| `sgpu scope` | measure jobs: GPU, CPU, memory, efficiency, per-scrape series | [docs/scope/user.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/scope/user.md) |
| `sgpu sweep` | find idle GPU jobs; record, and notify only when armed | [docs/sweep/admin.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/sweep/admin.md) |
| `sgpu view` | browse measurements as a terminal tree | [docs/view/user.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/view/user.md) |
| `sgpu store` | collect finished jobs and their series into a local archive | [docs/deployment.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/deployment.md#store-collector) |
| `sgpu report` | one HTML page with the averaged table and the series | none yet |
| `sgpu mcp` | serve read-only job reports to an MCP client over stdio | [docs/mcp.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/mcp.md) |

`pip` installs joined forms too: `sgpu-scope finished -D 2` equals `sgpu scope finished -D 2`.

```
sgpu scope 76978909              what one job is doing now
sgpu scope finished -D 2         your jobs that finished in the last two days
sgpu scope 76978909 --verify     whether the job is idle, and why
sgpu view -j 76978909            the same measurements as a tree
sgpu report -j 76978909          an HTML page, written to 76978909.html
```

## Requirements

- Linux and Python 3.10 to 3.14.
- Slurm clients: `sacct` and `squeue` for all tools; `sinfo` for `sgpu store`;
  `sinfo`, `scontrol`, `sdiag`, `sacctmgr` and `squeue --json` for sweeps.
  Multi-node sweep confirmation requires Slurm built with JSON support.
- A Prometheus HTTP API with per-GPU DCGM or NVML metrics and a GPU-to-job mapping,
  such as jobstats `nvidia_gpu_jobId`. A cgroup exporter adds CPU and memory figures.
- Optional extras: `plot` (terminal charts), `view` (interactive tree), `report` (HTML charts),
  and `mcp` (read-only `sgpu mcp`; see
  [docs/mcp.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/mcp.md)).

See [docs/scope/admin.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/scope/admin.md)
for prerequisites, metric labels and setup.

## Installation

sgpu is published on PyPI as
[sgpu-tools](https://pypi.org/project/sgpu-tools/). The PyPI name `sgpu` belongs to an
unrelated project. The commands and the Python package are still named `sgpu`.

Install it in a virtual environment:

```bash
python3 -m venv ~/sgpu-env
~/sgpu-env/bin/pip install "sgpu-tools[plot,view,report]"
~/sgpu-env/bin/sgpu --version
```

Omit `[plot,view,report]` for a minimal install. The wheel and sdist are also attached to the
[GitHub release](https://github.com/KempnerInstitute/sgpu/releases/tag/v0.1.1), or use the
tagged source:

```bash
~/sgpu-env/bin/pip install "sgpu-tools[plot,view,report] @ git+https://github.com/KempnerInstitute/sgpu@v0.1.1"
```

## Getting started

Check telemetry, sweep readiness, or the view's responding endpoint and configuration:

```bash
sgpu scope probe
sgpu sweep preflight
sgpu view preflight
```

Run preflight on the sweep host. See
[What `probe` reports](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/scope/admin.md#what-probe-reports)
and [docs/sweep/admin.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/sweep/admin.md).

With jobstats, sgpu reads the endpoint from `config.py` beside `jobstats`; it needs no
configuration file and handles no token. Otherwise, `sgpu scope probe --init` writes detected
settings. [examples/](https://github.com/KempnerInstitute/sgpu/tree/v0.1.1/examples) has
generic and Kempner profiles.

## Idle GPU sweeps and cancellation

`sgpu sweep` requires a Slurm operator, administrator, or user named in configuration.

- `sgpu sweep run` without a stage measures and prints but writes nothing.
- `--kill` records would-be cancellations. sgpu 0.1.1 does not cancel jobs:
  `--kill execute` (`sgpu sweep run --kill execute`) exits with status 2 before any Slurm
  command. `sgpu sweep kill-jobs --execute` is also refused.
- `--email` composes notices; only `--email test` or `--email execute` sends them.

Default `[sweep] idle_gpus = "all"` requires every allocated GPU to be idle together.
`idle_gpus = "any"` can confirm partly idle jobs: each qualifying GPU's means must first vote
wasteful, its unbroken idle run must exceed `min_idle` on remeasurement, and the idle-GPU-only
second verdict must be wasteful. Whole-job refusals apply to both policies.
`"any"` confirmation skips CPU use; cancellation remeasurement retains the CPU check.

Idle runs must reach a fresh sample without gaps. The first-to-last fresh-scrape span,
minus one scrape interval for timestamp skew, must strictly exceed the configured duration.
Missing, stale or invalid samples are unknown, never idle. A health gate blocks rounds with
untrustworthy measurements.

Disabled cancellation code requires `scancel` and Slurm operator rights. It rechecks job
identity, allocation, running state and the nonempty `[kill.only]` allowlist, then remeasures.
It targets exactly one job or array element and records the outcome. Tests used faked Slurm;
live testing awaits a later release. See
[docs/sweep/admin.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/sweep/admin.md).

With `[sweep] cpu_jobs = true`, sgpu judges CPU-only jobs on `CPU%`. Operators set warnings and
kill labels for cpu (`cpu-wasteful`), gpu (`gpu-wasteful`) and cpu-and-gpu (`wasteful`) classes.
See [Job classes](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/sweep/admin.md#job-classes).

## Documentation

| Document | Contents |
|---|---|
| [docs/scope/user.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/scope/user.md) | commands, reports and charts |
| [docs/scope/admin.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/scope/admin.md) | prerequisites and cluster setup |
| [docs/scope/reference.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/scope/reference.md) | flags and columns |
| [docs/scope/metrics.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/scope/metrics.md) | metric sources |
| [docs/sweep/admin.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/sweep/admin.md) | sweep policy, safety gates, rounds and store |
| [docs/view/user.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/view/user.md) | terminal tree |
| [docs/mcp.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/mcp.md) | MCP tools, connection and ownership rules |
| [docs/skills/sgpu-jobs/SKILL.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/skills/sgpu-jobs/SKILL.md) | agent skill for `sgpu scope`, `sgpu view` and `sgpu report`; copy `sgpu-jobs` into your coding agent's skills folder |
| [docs/configuration.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/configuration.md) | configuration files and keys |
| [docs/deployment.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/deployment.md) | scheduled rounds, archive collector and container |
| [docs/store-schema.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/store-schema.md) | SQLite archive and sweep store |

## Limitations

- Testing covered only the Kempner AI cluster: Slurm 26.05, DCGM through Prometheus with jobstats.
  Configure other clusters and start with dry rounds
  ([docs/sweep/admin.md](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/docs/sweep/admin.md)).
- sgpu 0.1.1 does not cancel jobs (see
  [Idle GPU sweeps and cancellation](#idle-gpu-sweeps-and-cancellation)).
- Cancellation code refuses MIG slices, shared GPUs (`gres/shard`, `gres/mps`),
  heterogeneous-job components, incomplete telemetry for allocated GPUs on any node,
  multi-node jobs without per-node GPU counts from `squeue --json`, and Slurm installations
  without `squeue --json`.
- Linux only.

A later release enables cancellation after a live test.

## Citation

If you use sgpu in your research, please cite it. The citation metadata is in
[CITATION.cff](CITATION.cff); GitHub's "Cite this repository" button gives it in APA and
BibTeX form.

```bibtex
@software{sgpu,
  author  = {{Kempner Institute for the Study of Natural and Artificial Intelligence at Harvard University}},
  title   = {sgpu: Slurm GPU telemetry for job efficiency, idle GPU detection, and measurement archiving},
  version = {0.1.1},
  year    = {2026},
  url     = {https://github.com/KempnerInstitute/sgpu},
  license = {MIT}
}
```

The `sgpu scope` command grew out of
[jobscope](https://github.com/KempnerInstitute/jobscope)
([PyPI](https://pypi.org/project/jobscope/)).

## License

MIT. Copyright (c) 2026 Kempner Institute, Harvard University. See
[LICENSE](https://github.com/KempnerInstitute/sgpu/blob/v0.1.1/LICENSE).
