# Using `sgpu scope`: measuring a job

`sgpu scope` reports how Slurm jobs used what they were allocated: CPU, memory, GPU
utilization and the GPU profiling metrics. For a finished job it starts from the summary that
jobstats stores in the job's sacct `AdminComment`, where a site runs jobstats, and adds the GPU
metrics it reads from Prometheus; for a running job it reads Prometheus. It prints tables, CSV
or terminal charts.

On a cluster with a jobstats installation, such as the Kempner AI cluster, there is nothing to
configure: the Prometheus endpoint comes from the `config.py` beside the `jobstats` command on
your `PATH`, so you never handle a URL or a token. Elsewhere an administrator sets it up once;
see [admin.md](admin.md).

```
sgpu scope                       your jobs running right now, one row each
sgpu scope 76978909              one job, running or finished
sgpu scope finished -D 2         your jobs that finished in the last two days
sgpu scope -p kempner_h100 -a    everyone's running jobs on one partition
sgpu scope 76978909 --per-gpu    one row per GPU instead of per job
sgpu scope 76978909 --plot-ts    the series as a terminal chart
sgpu scope 76978909 --verify     whether it is idle and wasteful, and why
```

Flags and job IDs go in any order, and no mode word is needed: a past-window flag (`-D`, `-N`,
`-S`, `-E`, `-t`) means `finished`, named job IDs are reported whether they are running or
finished, and anything else means `running`.

Slurm reuses job IDs once its counter wraps. When an ID names more than one job,
`sgpu scope JOBID` reports the newest and notes on standard error how to see each of the others
with `--start`, which takes a UTC instant or a date: `sgpu scope 76978909 --start 2026-03-04`.

## Reading a report

Every selection prints a table, then a report block under it:

```
JOBID        USER      STATE      NODE  CPU%  MEM%  #GPU  GPU%  GMEM%  SM_ACT%  TENSOR%  DRAM%  POWER_W  RUNTIME   PARTITION     GPU_TYPE
76770231     alice     COMPLETED  2     6     28    8     28    70     6.0      3.3      2.6    149      01:29:10  kempner_h100  H100
```

<p>
  <code>sgpu scope finished -N 15</code>: the efficiency block of the report<br>
  <img src="../figures/scope-efficiency.svg" alt="Average efficiency bars, filled for used and gray for idle, across fifteen jobs" width="640">
</p>

Filled is used and gray is idle, averaged over each job's whole runtime and pooled by
resource-time. Each bar is tinted by the band its value falls in: red at or below the
`inefficient` edge (10% by default), yellow up to the `improvement` edge (20%), green above.
Nothing in this capture landed in the middle band.

Green is not "efficient". The bands flag pathological jobs, and a green job can still waste
most of what it was given. For efficiency read the `USED` column of `Summary by metric`, which
is the resource-time that did work over the resource-time allocated. The full argument is in
[reference.md](reference.md#reading-it-green-is-not-efficient).

The block has three sections: `1. Problem jobs` (who and what, worst first) directly under the
table, then `2. Summary by metric` (per-metric `USED` and band counts) and
`3. Average efficiency` (the bars above). Under the metric table is a short note saying what the
numbers are and where the bands are cut; `--explain` prints the full legend, and
`[report] legend` sets which you get by default. A single job gets the metric table and the
bars, followed by its verdict. [onejob.txt](onejob.txt) and [summary.txt](summary.txt) are full
captures of the two cases.

## Charts

```
sgpu scope 76978909 --plot-ts            one panel per metric
sgpu scope 76978909 --plot-ts-overlay    all of them on one axis
```

<p>
  <code>sgpu scope -j 40971534_0 --plot-ts-overlay</code><br>
  <img src="../figures/scope-timeseries.svg" alt="One job's metrics per scrape on a shared axis, with minimum, mean, maximum and last value beneath" width="800">
</p>

`GPU%` averages 98.5 here while `SM_ACT%` averages 34.6 and `TENSOR%` 3.1: a card kept busy by
kernels that barely use the tensor cores. `POWER_W` is absent because watts cannot share an axis
with percentages; `--plot-ts` gives it a panel of its own.

`sgpu scope plot` charts a CSV you already have: `--csv` output piped in, or `-f FILE`. Its
layouts, markers and chart kinds are in [reference.md](reference.md#plotting).

## The help narrows itself

`sgpu scope -h` shows only the flags your invocation can use, and says what it hid. For
`sgpu scope 76978909 -h`:

```
hiding 15 option(s) these flags rule out: --account, --all-users, --days,
--eff, --endtime, --full, --group, --lastn, --min-elapsed, --partition,
--starttime, --state, --stats, --step, --user.

Pass --help-all for the full list.
```

A flag is hidden when this command would reject it or silently ignore it: a named job ID is the
whole selection, so no window or filter can narrow it further. `--help-all` shows everything.

The flags fall into five groups, and `-h` groups them the same way: which jobs (selection and
filters), granularity (per job, node, GPU, or per scrape), columns (which measurements, from
which source), when (what interval a value covers), and output (table, CSV, chart, color).

## Commands

`sgpu-scope` is the same command as `sgpu scope`.

| | |
|---|---|
| `running` | jobs running right now (the default) |
| `finished` | finished jobs; the default window is the last day |
| `plot` | render `--csv` output as a terminal chart |
| `describe` | the columns and metrics this cluster exposes |
| `config` | the resolved configuration, its path, or `--example` |
| `probe` | what this cluster exposes, and whether `sgpu scope` can read it |

`probe` is what to run when something looks wrong: it checks Slurm, jobstats, the endpoint and
the label conventions together, and says which of them answered.

## Older spellings

Commands and flags from earlier internal versions are refused with a message naming the
replacement, rather than being taken for a job ID or ignored:

| was | now |
|---|---|
| `summary -D 3` | `finished -D 3` |
| `detail JOBID` | `JOBID --per-gpu` |
| `dcgm JOBID` | `JOBID --all-metrics` |
| `live -a` | `-a` (`running` is the default) |
| `doctor` | `probe` |
| `--dcgm`, `--ext` | `--all-metrics` (or `--gpu-source dcgm` to pick the source) |
| `--no-blob` | `--no-jobstats` |
| `--stats-per-node`, `--stats-per-job` | `--stats node`, `--stats job` |
| `--all-categories` | `--eff all` |
| `--avg` | `--runtime-avg` |
| `--validate` | `--gpu-source nvml` against `--gpu-source dcgm`, and the `SWING` column of `--verify --full` |

`--plot_ts` and `--plot_ts_overlay` are accepted as spellings of `--plot-ts` and
`--plot-ts-overlay`, and `--node` of `--nodename`.

## Configuration

Optional. `sgpu scope config` prints what resolved and from which file, `--path` prints only the
path, and `--example` prints a template. The search order and every key are in the
[configuration reference](../configuration.md#sgpu-scope).

## Deeper reference

| | |
|---|---|
| [reference.md](reference.md) | every column and flag in full |
| [metrics.md](metrics.md) | where each number comes from, and how to read it |
| [admin.md](admin.md) | setting it up on a cluster: prerequisites, Prometheus, labels, thresholds |
