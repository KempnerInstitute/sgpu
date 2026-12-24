# Administering `sgpu scope`

For whoever sets sgpu up on a cluster: what the cluster must provide, which combinations have
been tested, how to point sgpu at Prometheus and the exporters' labels, and the reasoning behind
the grading settings. `sgpu sweep`, `sgpu view`, `sgpu store` and `sgpu report` all measure
through `sgpu scope`, so this page applies to them too.

Users need none of this: [user.md](user.md) is the day-to-day guide and
[reference.md](reference.md) the full command reference. Every configuration key is in the
[configuration reference](../configuration.md), scheduled rounds and the collector are in the
[deployment guide](../deployment.md), and operating sweeps is in [../sweep/admin.md](../sweep/admin.md).

- [Prerequisites](#prerequisites)
- [Supported and unsupported combinations](#supported-and-unsupported-combinations)
- [Setting up a site](#setting-up-a-site)
- [Pointing sgpu at Prometheus](#pointing-sgpu-at-prometheus)
- [What `probe` reports](#what-probe-reports)
- [Grading: thresholds, verdicts and power floors](#grading-thresholds-verdicts-and-power-floors)
- [The finished-job archive](#the-finished-job-archive)
- [How the code fits together](#how-the-code-fits-together)

## Prerequisites

### On the host that runs sgpu

- Linux.
- Python 3.10 to 3.14.
- The Slurm client commands, configured for the cluster, and network access to the Prometheus
  HTTP API.

Each tool calls these Slurm commands:

| tool | Slurm commands |
|---|---|
| `sgpu scope`, `sgpu view`, `sgpu report` | `sacct` (finished jobs, allocations, the jobstats summary), `squeue` (running jobs), `scontrol show hostnames` (node lists it cannot expand itself); `sgpu scope probe` also uses `sinfo` and `scontrol show config` |
| `sgpu store` | `sacct`, and `sinfo` to match partition patterns |
| `sgpu sweep` | `squeue`, `sacct`, `sinfo`, `scontrol` (`ping`, `show node`, `show reservation`, `show hostnames`), `sacctmgr` (`show event` for the health gate, `show user` for the operator check) and `sdiag`; `squeue --json` (Slurm built with JSON output support) for the GPUs on each node of a job it verifies, without which it confirms no job that runs on several nodes |
| `sgpu sweep run --kill execute` | refused in sgpu 0.1.1, which does not cancel jobs; a later release adds `scancel`, run by a Slurm operator, after revalidating every job with `squeue --json` |

sgpu reads the timestamps these commands print in Slurm's standard form, such as
`2026-07-24T09:00:00`, so it runs each command it reads a timestamp from with
`SLURM_TIME_FORMAT=standard`, whatever the calling shell sets; with a value such as `relative`
no running job would have a start time. The calling shell keeps its own value. `squeue --json`
gives its times as numbers, which `SLURM_TIME_FORMAT` does not change.

### Python packages

The base install needs `typer`, `click` and `requests` (and `tomli` on Python 3.10). Three
optional extras add libraries that only some commands need:

| extra | adds | needed for |
|---|---|---|
| `plot` | `plotext`, `rich` | terminal charts: `--plot-ts`, `--plot-ts-overlay`, `sgpu scope plot` |
| `view` | `textual`, `textual-plotext`, `plotext` | the interactive tree of `sgpu view` |
| `report` | `bokeh` | the charts of `sgpu report` |

A host that only runs sweeps or the collector needs none of them. Installation is described in
the [README](../../README.md#installation).

### GPU telemetry in Prometheus (required for every GPU column)

- An NVIDIA driver on the GPU nodes, and at least one GPU exporter scraped into Prometheus:
  - the DCGM exporter, whose `DCGM_FI_*` series carry the labels `UUID`, `gpu` and `modelName`
    and the host label. It serves `SM_ACT%`, `TENSOR%`, `DRAM%`, `POWER_W` and the extended
    profiling catalog, and can serve `GPU%` from `DCGM_FI_DEV_GPU_UTIL`;
  - an NVML exporter, whose `nvidia_gpu_*` series carry `uuid`, `minor_number` and `name` and the
    host label. It serves `GPU%` (`nvidia_gpu_duty_cycle`), GPU memory, power and temperature.
- A job-to-GPU join series, `[site] gpu_job_join` (default `nvidia_gpu_jobId`): one series per
  GPU whose value is the raw Slurm job id holding the card, labeled `uuid`, `minor_number`, the
  host label and `name`. The NVML exporter that jobstats uses publishes it. Unless the DCGM
  exporter labels its series with the job id (below), GPU series carry no job label, so every GPU
  column of every tool depends on this join, and `sgpu sweep preflight` refuses to run when
  neither it nor the job label below returns a series.
- A cluster label on the join series, `[site] cluster_label` (default `slurm_cluster`), when one
  Prometheus serves several clusters. For a finished job, discovery asks the join only for
  series whose label equals the cluster that `sacct` reports. An exporter that serves one
  cluster and has no such label needs `cluster_label = ""`, which drops the filter; the
  generic example profile sets it. With a label the series do not carry, no finished job
  finds its GPUs: a finished-job report prints a note that names `[site] cluster_label`,
  and `sgpu store collect` fails each such run with a message that names it and leaves the
  run due instead of archiving it without samples.
- Optionally, a second mapping: when the DCGM exporter labels its series with the job id (for
  example `hpc_job`), `[site] gpu_job_label` names that label and `[site] gpu_job_label_series`
  (default `DCGM_FI_PROF_SM_ACTIVE`) the series that carries it. It answers for jobs the join
  misses, and `sgpu scope probe` says when such a label is published but not configured.
- The host label, `[site] host_label` (default `host`), names the node on every series; a
  `:port` suffix is ignored. A stock Prometheus usually calls it `instance`.

### Optional sources

- A cgroup exporter, for `CPU%` and `MEM%` of running jobs from Prometheus. sgpu reads the
  series `cgroup_cpus`, `cgroup_cpu_total_seconds`, `cgroup_memory_rss_bytes` and
  `cgroup_memory_total_bytes` (and, for the extended columns, `cgroup_cpu_user_seconds`,
  `cgroup_cpu_system_seconds`, `cgroup_memory_cache_bytes` and `cgroup_memory_used_bytes`),
  matched by the job id label `[site] jobid_label` (default `jobid`) and the selector
  `[site] cgroup_selector` (default `step='',task=''`, the job-level cgroup). Without it, `CPU%`
  and `MEM%` come from the jobstats summary or Slurm's accounting fields, as `[host] source`
  orders them.
- jobstats. Its summary in each finished job's `AdminComment` gives `CPU%`, `MEM%`, `GPU%` and
  `GMEM%` at no query cost, and its `config.py` is where sgpu finds the Prometheus endpoint when
  none is configured. Without jobstats, set `[prometheus] url` and either pass `--no-jobstats` or
  list the exporters ahead of `jobstats` in `[gpu] source` and `[host] source`
  (see [configuration](../configuration.md#gpu-and-host)).

The labels and the join series are set in `[site]`, and a metric column can be pointed at a
different series with a `[metrics.FAMILY.NAME]` table
(see [Metric definitions](../configuration.md#metric-definitions)). The series that rebuild a
running job's summary have fixed names: the four `cgroup_*` series above and
`nvidia_gpu_duty_cycle`, `nvidia_gpu_memory_used_bytes` and `nvidia_gpu_memory_total_bytes`. A
wrong label does not fail; it finds no data, which is why `sgpu scope probe` checks each one
against the live server.

## Supported and unsupported combinations

- sgpu has been tested on the Kempner AI cluster only: Slurm with jobstats, the DCGM and NVML
  exporters and a cgroup exporter, all read through Prometheus. Another cluster needs its own
  configuration (see [Setting up a site](#setting-up-a-site)) and should start with dry runs.
- cgroup v1 and v2: sgpu reads no cgroup files and has no code specific to either version. It
  reads the cgroup exporter's series from Prometheus, so what matters is that the exporter
  publishes the series and labels listed above.
- MIG: instances are reported. `--per-gpu` and `--ts` show one row per instance (`MIG 0.1`), the
  DCGM columns read `-` on an instance row, `GPU%` is not available, and the per-GPU rows of a
  finished job's summary merge instances that share a parent card. The kill stage never cancels a
  job whose allocation is MIG slices, or whose series come from a MIG instance: its idle time
  counts as unknown. See [metrics.md](metrics.md#8-mig).
- Shared GPUs: a job holding `gres/shard` or `gres/mps` has unknown idle time, so it is never
  confirmed or canceled.
- Heterogeneous jobs: the kill stage refuses to cancel a component of a heterogeneous job.
- Slurm without `squeue --json`: reports and sweeps work, but the kill stage cannot revalidate a
  job before canceling it, so it cancels nothing. Without the GPUs per node that it gives, the
  sweep confirms no job that runs on several nodes; see
  [Which GPUs belong to a job](../sweep/admin.md#which-gpus-belong-to-a-job).
- Several clusters behind one Prometheus: the running view's join query is not scoped to a
  cluster, so job ids from two clusters could collide.

## Setting up a site

Three commands set up a site, in this order: `probe` shows what this cluster exposes and whether
sgpu scope can read it, `probe --init` writes a configuration from what it found, and `config`
shows what resolved and from which file.

```bash
sgpu scope probe
sgpu scope probe --init
sgpu scope config
```

`probe` checks Slurm, jobstats, the configuration file, Prometheus and the labels, each
independently, so it is useful precisely when nothing works yet. Apart from `--init` it writes
nothing. A check whose query fails says unknown and gives the reason, rather than reporting no
data: for example the server kind, how far back its data goes, or the second job join.

`--init` writes only where no file exists yet: to the file named by `-c` or `$SGPU_SCOPE_CONFIG`,
else to `configfiles/scope.local.toml` in a source checkout, else to `~/.config/sgpu/scope.toml`. When a
file is already there it prints the configuration instead. Everything it writes is measured:

| setting | how |
|---|---|
| `[prometheus] sampling_period` | the spacing of raw samples |
| `[site] host_label`, `jobid_label`, `gpu_job_join` | confirmed against live series: the configured label, else the first other usual name the series carry; a label nothing answered for is left out; when a label query fails, the key is left out and no later name is tried in its place, which standard error says |
| `[site] cluster_label` | the configured label, else `slurm_cluster`, when the join series carry it; `""` when they carry none, which standard error says; left out when the join did not answer |
| `[gpu] source` | `["jobstats", "nvml", "dcgm"]` when the probed job has NVML series and no DCGM series, so `GPU%` and `POWER_W` come from NVML, which standard error says; left out otherwise, and when the query for the DCGM series or the GPU discovery failed |
| `[metrics] summary`, `timeseries` | the views in force, or the built-in NVML views when it writes `[gpu] source`, narrowed to the series this server carries, measured on a recent finished GPU job, or on the job that `--init --metrics JOBID` names; a view this server carries none of is left out, so its built-in list applies, and standard error says so; a family whose query or GPU discovery failed is not narrowed, so its metrics stay |
| `[eff.floor.power]` | a floor per GPU model; see [Choosing a power floor](#choosing-a-power-floor) |

It writes no URL, because a URL can carry a credential, and no thresholds, because a band edge is
a policy choice rather than a property of the cluster. The file holds settings only, without
comments. Standard error names each value it could not detect, each metric it dropped, and the
evidence for each power floor. Every other key keeps its built-in default:
`sgpu scope config --example` prints them all, and the
[configuration reference](../configuration.md) describes each one. `--full` is refused with
`--init`, which writes detected values only.

A query that fails, a timeout for example, is not taken as a family the server lacks. This holds
for a family's own series query and for the GPU discovery that the NVML and DCGM queries need: a
discovery that fails leaves both GPU families unknown, while one that answers with no card still
counts as a server without GPU series. `--init` then writes the rest of the configuration, infers
nothing from an unknown family, and names it on standard error. The file it writes is no
different, for that family, from the built-in defaults, so a transient failure cannot leave a
wrong preference or a narrowed view behind.
Run `--init` again once Prometheus answers: because the file now exists, it prints the measured
configuration to compare with it.

Before it writes the file, or prints the configuration because a file is already there,
`--init` loads the generated configuration on its own with the loader every command uses. When
the loader refuses it, `--init` writes nothing, prints the configuration on standard output and
the loader's error on standard error, and exits 1.

Then start from one of the example profiles in [examples/](../../examples/):

- `examples/kempner-fas/scope.toml` is the Kempner AI cluster: no URL and no credential in any
  file, `site_prom_config_path = "/usr/local/bin"` to read the endpoint from the jobstats
  `config.py` there, the default labels, and three archive locations.
- `examples/generic/scope.toml` sets `[prometheus] url`, writes every label and default out so
  each can be changed in place, and lists two archive locations.

[Supplying another cluster's values](../configuration.md#supplying-another-clusters-values) walks
through the files in order.

### Where the configuration lives

The search order is in the [configuration reference](../configuration.md#sgpu-scope). Two points
matter when several people administer one site:

- A file is read whole and never merged. A `scope.local.toml` beside a `scope.toml` replaces it
  completely, so an edit to `scope.toml` changes nothing while the local file exists.
  `sgpu scope config` prints the file that answered.
- A source checkout is recognized by its exact layout (`src/sgpu/...` beside a `pyproject.toml`
  or `.git`), never by searching upward for a `.git` directory, so a stray `.git` in a shared
  directory cannot make sgpu read a file somebody else controls. The repository does not track
  `configfiles/`, so a site's values stay out of version control. An installed copy has no
  checkout; point `SGPU_SCOPE_CONFIG` at the site file, for example from an environment module.

## Pointing sgpu at Prometheus

The endpoint is the first of:

1. `$SGPU_SCOPE_PROM_URL`;
2. `[prometheus] url`, with the credential from `[prometheus] credentials_file` spliced in;
3. the jobstats `config.py` in `[prometheus] site_prom_config_path`;
4. the jobstats `config.py` beside a `jobstats` executable on `PATH`.

sgpu parses that `config.py` without running it and uses only plain literal assignments of
`PROM_SERVER` and `SAMPLING_PERIOD`; a value the file computes is ignored. Discovery still
trusts `PATH` to name the site's `jobstats`, so on a host where `PATH` is not under your
control, set `site_prom_config_path` or `url` instead.

On the Kempner AI cluster the jobstats `config.py` answers, so users need no configuration and
never handle a URL or a token. Elsewhere, keep the credential out of the configuration file, in a
file that holds `USER:TOKEN` on one line and that only its owner can read (`chmod 600`):

```toml
[prometheus]
url = "https://prometheus.example.org"
credentials_file = "secrets/prom_creds"
```

A relative `credentials_file` resolves against the directory of `scope.toml`, so it stays
correct under a scheduler. A file with any permission for group or other is refused. The file
holds the credential exactly as issued; sgpu percent-encodes it, so a token with `/` or `%`
needs no escaping. Wherever sgpu prints the
endpoint (`sgpu scope config`, `sgpu scope probe`, error messages), the credential is masked as
`https://***@host/path`. The full rules are in
[Credential files](../configuration.md#credential-files).

## What `probe` reports

`--metrics` shows every metric this server carries for a real job, `--toml` shows the same as a
`[metrics]` block to append, and `--coverage` shows which nodes publish the series behind each
column:

```bash
sgpu scope probe --metrics [JOBID]
sgpu scope probe --toml [JOBID]
sgpu scope probe --coverage PARTITION
```

`--metrics` lists each series of a recent finished GPU job (or the job named) by family, with the
short name the configuration uses, marked `ok` (in the catalog and present), `new` (present, not
in the catalog) or `absent` (in the catalog, missing on this server). A family whose query failed,
or whose GPU discovery failed, is shown as unknown, with the reason, rather than with every series
absent. A count that Prometheus answers with anything but a whole number from 0 up, such as `NaN`,
`+Inf` or `12.5`, is a failed query too, here and in every count the probe prints. Run it before
editing
`[metrics]` or `[thresholds]`: a metric sgpu names but the server lacks would otherwise stay
blank.

`--toml` turns that listing into configuration: a `[metrics.FAMILY.NAME]` table for each series
sgpu does not name yet, so appending standard output to the file in use is the only step.
Standard output carries only those tables, without comments; the diagnosis goes to standard
error. It names the built-in metrics it left out (`--metrics` lists their names) and the series
that are not metrics, such as `cgroup_cpus`, the denominator of the CPU percentages. Two things
it does not guess: a cgroup count has no allocation to divide by and is left out, and an
unfamiliar GPU metric gets `scale = 1` with a note on standard error to check it. The
[Metric definitions](../configuration.md#metric-definitions) reference describes each key.

The `slurm` and `jobstats` columns come from `sacct` rather than Prometheus, so no
`[metrics]` table defines one; adding to them is a code change. `[host] source = slurm` reads
these:

| name | from `sacct` |
|---|---|
| `slurm-cpu` | `TotalCPU / CPUTime`, what `seff` reports |
| `slurm-cpu_user` | `UserCPU / CPUTime` |
| `slurm-cpu_sys` | `SystemCPU / CPUTime` |
| `slurm-mem` | `TRESUsageInTot` mem (summed RSS, not `MaxRSS`) over the whole allocation: `AllocTRES` mem, else `ReqMem` times `NCPUS` for a `c` suffix or `NNodes` for an `n` suffix |
| `slurm-gpuutil` | `TRESUsageInTot` `gres/gpuutil`, summed across cards and divided by the count |
| `slurm-gpumem` | `TRESUsageInTot` `gres/gpumem`, per card in the same way |
| `slurm-disk` | `TRESUsageInTot` `fs/disk` |
| `slurm-energy` | `ConsumedEnergyRaw`; needs `AcctGatherEnergyType` |
| `jobstats-*` | the `JS1:` summary in `AdminComment`; absent where jobstats does not run |

`--coverage PARTITION` counts, for every series that can serve a column, how many of the
partition's nodes publish it, marks with `*` the series serving each column now, and names every
node with an unexplained gap. Down or drained nodes are not counted and GPU series are compared
only with nodes that have GPUs. Two kinds of gap are listed apart, as expected: cgroup series on a
node running no job, and `GPU%` on a MIG node, where neither exporter reports a whole-device duty
cycle. The partition takes a comma list and shell-style wildcards (`gpu*`).

The job join row counts the hosts whose `[site] gpu_job_join` series answer, and the second job
join row, when `[site] gpu_job_label` names a label, the hosts whose
`[site] gpu_job_label_series` carries it. When the join names no card or does not answer and a
label is named, the join row names that label as the remaining job-to-card mapping, and the
label row fails only when the label covers no host either.

A series whose query fails is marked `query failed` rather than counted. When it serves a column,
that column's coverage is unknown, not complete. The same holds when the job join query fails, or
the second job join query when `[site] gpu_job_label` names a label, since every GPU column
depends on them. The report then names each such query and its reason under `unknown`, does not
say that every node is covered, and `--coverage` exits 1, for a partition and cluster-wide alike.
Three things leave the exit status at 0: a failed query of an unmarked series, a failed search
for an unused `hpc_job` label when no label is named (that search is advice), and any gap the
report names.

`--no-dcgm` and `--no-jobstats` are the two levers for comparing or sparing the sources.
`--no-dcgm` reads nothing from Prometheus and reports only what the jobstats summary carried,
which makes a wide selection of finished jobs cheap. A running job has no stored summary until it
ends, so running mode refuses `--no-dcgm`, and a named running job keeps blank utilization
columns. A per-scrape series always comes from telemetry, so `--ts`, `--plot-ts` and `--verify`
refuse it too. `--no-jobstats` reads `CPU%`, `MEM%`, `GPU%` and `GMEM%` from
Prometheus even for finished jobs, which is slower and is what a site without jobstats runs on.
The two are refused together. To compare exporters, run the same report with `--gpu-source nvml`
and with `--gpu-source dcgm`.

## Grading: thresholds, verdicts and power floors

The keys are in the [configuration reference](../configuration.md#thresholds); the tiers and the
report are in [reference.md](reference.md#thresholds). What matters when choosing values:

- The bands flag pathological jobs, not merely inefficient ones. With the default `inefficient`
  edge of 10, a job at 21% is green while leaving four fifths of its allocation unused. That is
  intended, because a report where most jobs are red gets ignored, but it means the colors are
  not an efficiency score. For efficiency read the `USED` column.
- Two tables, nothing inherited. `[thresholds.summary]` grades one average over a job's whole
  runtime; `[thresholds.timeslice]` grades samples pooled inside a window, which is what `--ts`,
  `--eff`, `--verify` and the sweep use. A configuration that sets one and not the other gets a
  note. `[thresholds] edges` seeds both.
- Edges are per metric, because a GPU job legitimately holds CPU cores it does not use. The one
  built-in calibration is a `CPU%` wasteful edge of 5, which applies only while the view's
  default wasteful edge is the built-in 2; when you change that edge, name `cpu` in the same
  table to keep it.

How metrics become one verdict (`[eff]`):

- `vote`: a job takes the best tier among its voting metrics, so one busy measure is enough to
  call it not idle, and a vote can only raise a verdict. Unset, every graded percentage that is
  not a capacity reading votes; name the list to keep `--all-metrics` from widening the ballot.
- `ceiling`: the highest tier a metric may vote for. `CPU%` is capped at `inefficient`: a busy
  host is not evidence the GPUs were needed, so busy CPUs lift a GPU-idle job off `wasteful` but
  never call it healthy. The ceiling applies only while another metric can vote.
- `floor`: a metric below its floor lowers the verdict to `inefficient` at most. It can never
  raise a verdict, and never makes a job `wasteful`.

### Choosing a power floor

Idle draw is a property of the hardware, so one number cannot serve a mixed fleet: an idle RTX
PRO 6000 draws more than a working V100. The floor belongs between what a model draws idle and
what it draws working.

`sgpu scope probe --init` measures this from the DCGM series over the last hour: for each model it
takes the 90th percentile of power on GPUs whose SM activity is zero and the 10th percentile on
GPUs whose SM activity is above zero, and puts the floor halfway between them, rounded to 10 W.
With no busy samples it uses the idle figure plus 15%, rounded the same way. When the two overlap it leaves
the model out and gives the reason on standard error, because a wrong floor is worse than none: it silently caps healthy
jobs at `inefficient`. When either percentile query fails it writes no per-model floor and says the
query failed, because a floor from one percentile alone would be a guess. For example, an H100
model whose idle p90 is 121 W and whose busy p10 is
141 W gets a floor of 130 W:

```toml
[eff.floor.power]
default = 100
"NVIDIA H100 80GB HBM3" = 130
```

Keys are the model strings the exporter reports (`modelName` on DCGM series, `name` on NVML
series), matched exactly, so copy them verbatim; the `MODEL` column of
`sgpu scope JOBID --ts --csv` shows the string for a job's cards. A bare `[eff.floor]` with
nothing under it means no floors at all.

Measured on the Kempner AI cluster, for illustration only; these are not defaults:

| model | idle p90 | busy p10 | floor |
|---|---|---|---|
| NVIDIA RTX PRO 6000 Blackwell | 288 W | 373 W | 330 |
| NVIDIA H100 80GB HBM3 | 121 W | 141 W | 130 |
| NVIDIA H200 | 117 W | 122 W | 120 |
| NVIDIA A100-SXM4-80GB | 98 W | 99 W | 100 |
| NVIDIA A100-SXM4-40GB | 55 W | 121 W | 90 |

## The finished-job archive

`sgpu store` collects finished jobs and their series into SQLite shards, and `sgpu scope`,
`sgpu view` and `sgpu report` read a job from there before asking Prometheus (`--no-store`
forces the online measurement). The locations are listed in `[store]` of `scope.toml`, and the
collector's settings in `store.toml`; both are in the
[configuration reference](../configuration.md#store), and scheduling the collector and its
backups is in the [deployment guide](../deployment.md#store-collector).

- Locations are read in the order listed. One that does not answer within `[store] timeout`
  (5 seconds by default) is skipped for the rest of the process, so a stalled filesystem costs
  one timeout, and the report's provenance line names the copy that answered.
- A location with `access = "read"` is never collected into; `sgpu store backup` fills it.
- SQLite needs a filesystem whose locks work. List filesystems that cannot be trusted to lock in
  `SGPU_NOLOCK_PATHS` (there is no default); a store under one of them is opened without locking,
  which is safe only for reading or with a single writer. On the Kempner AI cluster that is
  `/n/netscratch`, and the archive's primary copy lives on a Lustre lab share.
  `bin/store/fslatency.sh` helps tell a lock problem from a slow filesystem (see the
  [deployment guide](../deployment.md#store-collector)).

## How the code fits together

<p>
  The module tiers of sgpu scope, and the imports allowed between them<br>
  <img src="../figures/architecture.svg" alt="The module tiers of sgpu scope: sources, collectors, policy, render and leaves" width="800">
</p>

Two sources come in (Slurm and Prometheus) and one set of columns goes out.
`tests/scope/test_layering.py` asserts the rules between the tiers: no collector imports the
render layer, no render module queries Prometheus or names the scheduler's records or the storage
format, `job_eff` renders nothing, and the leaf modules (`errors`, `models`, `units`) import
nothing from the package. The practical consequence for a site is that which exporter answers is
configuration, not a code path: `[gpu] source` and `[host] source` choose between jobstats, DCGM,
NVML, cgroup and Slurm for the same columns, and nothing after collection knows which one
answered.
