# How sgpu scope gathers its metrics

Where each number comes from, how it is reduced over time and across GPUs, and which source wins
when two could answer. Read this when a number looks wrong, when two views disagree, or before
adding a metric.

What the report prints and how to read it is in [reference.md](reference.md); setting up a site
is in [admin.md](admin.md).

1. [Two sources, one preference order](#1-two-sources-one-preference-order)
2. [The two exporters](#2-the-two-exporters)
3. [Finding a job's GPUs](#3-finding-a-jobs-gpus)
4. [Reduction: time, then GPUs](#4-reduction-time-then-gpus)
5. [Reconstructing the summary for a running job](#5-reconstructing-the-summary-for-a-running-job)
6. [Why a recomputed window can disagree](#6-why-a-recomputed-window-can-disagree)
7. [Reading the columns correctly](#7-reading-the-columns-correctly)
8. [MIG](#8-mig)
9. [Verifying a number by hand](#9-verifying-a-number-by-hand)
10. [Known limits](#10-known-limits)

## 1. Two sources, one preference order

Everything sgpu scope prints comes from one of two places.

| source | reached by | covers |
|---|---|---|
| the jobstats summary | `sacct` `AdminComment`, one bulk `sacct` call, no Prometheus | `CPU%`, `MEM%`, `GPU%`, `GMEM%` of finished jobs |
| Prometheus | the DCGM, NVML and cgroup exporters, through the HTTP query API | everything else, and all live data |

The summary is what jobstats stores when a job ends: `JS1:` followed by base64-encoded, gzipped
JSON holding, per node, `total_time` (CPU-seconds), `cpus`, `used_memory`, `total_memory` and the
per-GPU maps `gpu_utilization`, `gpu_used_memory` and `gpu_total_memory`, plus a top-level
`total_time` (elapsed wall seconds).

```json
{ "total_time": 12161,
  "nodes": { "holygpu8a10302": {
      "cpus": 16, "total_time": 12970.9,
      "used_memory": 2530840576, "total_memory": 137438953472,
      "gpu_utilization":  {"3": 93.1},
      "gpu_used_memory":  {"3": 19776995328},
      "gpu_total_memory": {"3": 150754820096} } } }
```

The GPU maps are keyed by the GPU's minor number, as a string.

A summary is read only in this shape. Other keys are ignored, and a figure that is `NaN` or an
infinity is unknown rather than a reading. A summary that does not decode, or that has another
shape (`nodes` that is not an object of node objects, a figure that is not a number, a GPU map
that is not an object of numbers), is left out for that job as if it were absent, and one line on
standard error names the job and the problem. The other jobs in the selection are not affected.

### Preference order

One source of truth per number, chosen by job state, with the default source order:

| job state | `CPU%`, `MEM%` | `GPU%`, `GMEM%`, `GMEM_GB` | other GPU columns |
|---|---|---|---|
| finished, summary present | the jobstats summary | the jobstats summary | Prometheus |
| finished, summary absent or `JS1:Short` | Slurm accounting; blank when it has no figures | blank | Prometheus |
| running | Prometheus, shaped as a summary ([section 5](#5-reconstructing-the-summary-for-a-running-job)) | Prometheus, shaped as a summary | Prometheus |

When a finished job has no jobstats summary, `CPU%` and `MEM%` come from Slurm's accounting
totals, as `[host] source = slurm` reads them (see
[admin.md](admin.md#what-probe-reports)): `TotalCPU / CPUTime` and the summed RSS over the
allocation. Every `[host] source` order includes `slurm`, because a source left out is
appended, so only `--nodename` skips this fill: accounting is not per node. Slurm accounting
gives no `GPU%`, `GMEM%` or `GMEM_GB`, so those stay blank.

A finished job's utilization is not recomputed when the summary exists. The summary is what was
recorded, so every view reports the same number, and recomputing it would bring back the boundary
disagreement described in [section 6](#6-why-a-recomputed-window-can-disagree).

A site can change this per column with `[gpu] source` and `[host] source`, and one report can with
`--gpu-source` and `--no-jobstats`; see [admin.md](admin.md#optional-sources). The value that the
order selects is the one the row shows and the one the totals, the efficiency grade and the
problem-job lists use.

### One column set, one renderer

Every per-job report renders one row per job, so a job reads the same either side of its end.
Reports differ only in how jobs are selected (`sacct` or `squeue`) and how wide the profiling
block is. Two details let the running side pass for the finished side:

- Running-job records carry a summary rebuilt from Prometheus in the shape jobstats would have
  written ([section 5](#5-reconstructing-the-summary-for-a-running-job)).
- The `cgroup_*` queries for running jobs are batched across every selected job: four queries in
  total rather than four per job, which for 8,000 running jobs would be 32,000.

`GMEM%` is derived (`GMEM_GB / GMEM_TOTAL_GB`) rather than queried, and `GMEM_TOTAL_GB` is fetched
only to feed it. When the jobstats summary serves `GPU%` and the GPU memory columns, they are not
also queried from an exporter: one number, one column. The `Source:` line of the report header
says which source served each column.

## 2. The two exporters

| exporter | series prefix | GPU UUID label | GPU number label | model label |
|---|---|---|---|---|
| NVML exporter | `nvidia_gpu_*` | lowercase `uuid` | `minor_number` | `name` |
| dcgm-exporter | `DCGM_FI_*` | uppercase `UUID` | `gpu`, a different index | `modelName` |

Three consequences, all of which the code works around:

- The label case differs. `DCGM_FI_PROF_SM_ACTIVE{UUID=...}` matches; `{uuid=...}` returns
  nothing.
- A plain PromQL `and` cannot join across them, because `and` matches on the full label set and
  the label names differ. The ownership clip ([section 4](#the-ownership-clip)) copies the join
  series' `uuid` label to `UUID` and joins with `and on(UUID)`.
- Only NVML knows Slurm's GPU number. The DCGM `gpu` label is not the minor number, so everything
  is joined on the UUID.

Host CPU and memory come from a third set, `cgroup_*`, which unlike the GPU series carries a job
id label (`[site] jobid_label`, default `jobid`).

## 3. Finding a job's GPUs

### The job ID is a metric value, not a label

The join series (`[site] gpu_job_join`, default `nvidia_gpu_jobId`) reports the owning job as its
sample value, so there is no label to filter on:

```
nvidia_gpu_jobId{uuid="GPU-bab5106b-...", minor_number="0", host="holygpu8a10302"}  3.4853925e+07
```

It is exposed in scientific notation, so sgpu reads the value as a number in ASCII digits and
takes it as a job id only when it is finite, whole, above 0 and below Slurm's `NO_VAL`; an idle
card's 0 names no job. Any other value, such as `NaN`, `+Inf`, `123.5`, a negative number or
full-width digits, gives the card to no job
instead of truncating it to one. Discovery prints one note on standard error that counts those
cards and names the first by its UUID, and `sgpu scope probe --coverage` prints a `warn` line.
The job id labels, `[site] gpu_job_label` and `[site] jobid_label`, are parsed by the same rule.

Two strategies follow, and the difference matters:

- Finished jobs. A selection reads the join series with range queries, one per hour of the
  selection's span however many jobs there are, and keeps for each job the cards that named its
  raw id between its start and end, on the job's own nodes. These queries, and the per-job query
  for a job the range missed, read only the join series whose `[site] cluster_label` (default
  `slurm_cluster`) equals the cluster `sacct` reports; `cluster_label = ""` reads them all.
- Running jobs. One instant query reads the whole join series and filters it in sgpu. Not an
  optimization: a single GPU can host a dozen jobs in a day, so any windowed lookup would hand the
  same GPU to every job that touched it. A card claiming a job that Slurm places on another node is
  ignored, with a note. Jobs the join misses are looked up through `[site] gpu_job_label` when it
  is set.

### Raw versus display job IDs

Every Prometheus series keys on the raw per-element job ID, which differs from the ID users type
for array jobs:

```
sacct -j 74843528_6 -o JobID,JobIDRaw
74843528_6  | 74843629      <- what Prometheus stores
```

| squeue format | meaning | array element | plain job |
|---|---|---|---|
| `%i` | display ID | `74843528_6` | `74622920` |
| `%A` | raw per-element ID | `74843629` | `74622920` |
| `%F` | array parent | `74843528` | `74622920` |

Using the display ID, or stripping it to the array parent, matches nothing. This applies to
`cgroup_*` too, despite its job id label: element `76410890_2` appears as `jobid="76410916"`.

### GPU identity: UUID, not minor number

The minor number is not unique per schedulable GPU: two nodes each have a minor 0, and on a MIG
node every instance inherits its parent card's minor number and ordinal. Only the UUID is unique,
and its prefix says what the device is: `GPU-...` for a whole card, `MIG-...` for an instance.
The running view keys rows by UUID and labels them `GPU 0` or `MIG 0.1`.

## 4. Reduction: time, then GPUs

Two reductions apply to every Prometheus-derived number, and mixing them up is the most common
source of a surprising value.

### Over time

| reducer | PromQL | used for |
|---|---|---|
| `avg` | `avg_over_time(...)` | utilization, power and the other rates |
| `max` | `max_over_time(...)` | GPU memory (`GMEM_GB`, `GMEM_TOTAL_GB`), `PWRmax_W` and `TEMPmax_C` |
| `delta` | `max_over_time(...) - min_over_time(...)` | `ENERGY_kWh`, a counter |

Utilization is averaged and GPU memory is peaked, as in jobstats, whose report labels GPU memory
as maximum used over total. Averaging a peak, or peaking an average, silently changes the
meaning.

The window is the job's runtime, `[start, end]`. For a running job that is its runtime so far,
which is the default (`--runtime-avg` says so explicitly). `--instant` reads the newest scrape
instead and drops the reduction, except for `delta`, which keeps its window because one sample of
a counter has no difference to report.

The choice is made per job, not per selection, so a set of named jobs holding both states reports
each on its own rule. The header's `Sampled:` line says which you are looking at. `CPU%` and
`MEM%` are not affected: they are cumulative whatever the window.

### The ownership clip

Every GPU series is intersected with the job's ownership of the card, through the join series:

```promql
avg_over_time((nvidia_gpu_duty_cycle{uuid=~"..."} and nvidia_gpu_jobId{uuid=~"..."} == 74843629)[7200s:])
avg_over_time((DCGM_FI_PROF_SM_ACTIVE{UUID=~"..."} and on(UUID) label_replace(nvidia_gpu_jobId{uuid=~"..."} == 74843629, "UUID", "$1", "uuid", "(.*)"))[7200s:])
```

This is not an optimization. A card's NVML series is split by the job that held it, so one card
carries one series per job that has ever held it: measured on one A100 over two hours, ten
`nvidia_gpu_duty_cycle` series for a single UUID, with means from 0 to 100. Selecting by UUID alone
returns all of them. Nor is it only a long-window problem: the exporter keeps publishing the
previous owner's series for a scrape or two after that job ends, so even a window exactly as long
as the job's runtime can contain a foreign series. Without the clip, one job running at 73%
reported `GPU% 0`.

When `[site] gpu_job_label` is set, a DCGM series labeled with the job id also counts as
ownership, so a card the join series misses can still be clipped to the job.

### Across a job's GPUs

Within a job, the jobstats summary gives `GPU%` as the mean over the GPUs it lists, so a 4-GPU job
with one idle card reads 75%, and `GMEM%` as summed used over summed total, which weights cards by
capacity. For columns read from an exporter, each metric's `agg` combines the cards: the mean for
utilization, the sum for `ENERGY_kWh` and the GPU memory columns and the maximum for
`PWRmax_W` and `TEMPmax_C`.
So `GPU%`, `GMEM_GB` and `GMEM%` mean the same whichever source serves them, and a node pools
its own cards by the same rule.

Aggregation runs over UUIDs, not over node and minor number pairs, so MIG siblings are not
dropped from a job-level mean.

Across jobs there is deliberately no mean. Utilization is bimodal (jobs cluster near 0% or near
100%), so the average lands where few jobs are and describes none of them. Measured on one
partition over one day, 385 GPU jobs split 302 at 75 to 100% against 11 at 0 to 5%; the per-job
mean read 82% while the partition was 66% idle.

### The pooled row

What is printed instead is a pooled ratio: used resource-time over allocated resource-time. Being
a ratio of totals rather than a center, it stays meaningful whatever the shape of the
distribution. Each column is pooled over the resource it measures:

| column | weight |
|---|---|
| `GPU%`, `GMEM%`, the DCGM mean metrics | GPU-seconds (`#GPU` times elapsed) |
| `CPU%` | core-seconds (allocated cores times elapsed) |
| `MEM%` | byte-seconds (allocated memory times elapsed) |

Weighting `CPU%` by core-seconds is exact, not merely reasonable: per job `CPU%` is
`100 * cpu_seconds / (elapsed * cores)`, so summing numerator and denominator across the selection
is the same as averaging the per-job values with weight `elapsed * cores`.

Including elapsed time keeps a swarm of short jobs from drowning out a long one: 100 five-minute
jobs idling at 0% and one two-day job at 100% average 1% per job, but the long job is 85% of the
GPU-hours.

Time weighting applies only where each value spans its job's runtime. Under `--instant` the
weights are bare resource counts, because multiplying one scrape by two days of elapsed time would
claim that the instant represents those two days. That is also what turns the row's label from
`Used/GPU-hr:` into `Used/GPU:`.

### Which jobs contribute

| the job | contributes to the pooled GPU figure? |
|---|---|
| no GPU allocated | no: there is no `GPU%` to pool, and counting it would dilute |
| GPU allocated, sat idle | yes, as 0: this is the case worth finding |
| GPU allocated, no samples | no: absence of data is not evidence of 0% use |
| 4 allocated, 2 reported | the mean of the 2 that reported |

The last two lean the same way on purpose: sgpu never invents a zero for a GPU it has no
measurement of, because a retention gap would then read as waste that was never observed. The cost
is that such jobs leave the figure, which is why the `Jobs:` line prints the job counts.

The same rule holds inside a jobstats summary. `CPU%` needs CPU time and cores, `MEM%` needs memory
used and allocated, `GPU%` needs each GPU's utilization, and `GMEM%` needs each GPU's memory used
and total. A figure is a reading only when every node and GPU the summary lists holds the values it
is worked out from. When one is missing, as after a failed query, the figure is unmeasured: its cell
prints `-` for the job and for that node or GPU, and the job leaves that figure's pooled row,
tally and problem lists, so a gap cannot make a job look wasteful. A node that lists only GPU
values, such as one next to the `(slurm)` entry that holds a job's host totals from Slurm
accounting, is not part of `CPU%` or `MEM%`. Unless `[host] source` puts `slurm` first, Slurm
accounting fills `CPU%` and `MEM%` only for a summary that lists no host value at all: a node that
lists one, even only its memory allocation, keeps the summary's figures, so a missing value leaves
them unmeasured instead of adding the job's Slurm totals beside it. A value stored as 0 is still a
reading of 0%.

A job votes in the tallies when it has summary data: a stored jobstats summary, or `CPU%` and
`MEM%` filled from Slurm's accounting when that summary is missing. A job filled from accounting
votes in every tally that it has a value for, the DCGM ones included, but not in `GPU%` or
`GMEM%`, so `SM_ACT%` can count more jobs than `GPU%`. A job with no usable summary data at all,
neither a jobstats summary nor accounting figures, is left out of every tally and counted as
`no-jobstats=N`: it has Prometheus numbers but no `CPU%`, `MEM%`, `GPU%` or `GMEM%`, and letting
it vote in the DCGM tallies alone would put more jobs behind `SM_ACT%` than behind `GPU%`. It
stays in the listing, since it ran. So `no-jobstats` counts the jobs missing all summary data,
not every job missing its jobstats summary. Neither is a CPU-only job: a CPU-only job's summary
exists and carries no GPU data.

A job whose elapsed time is unknown cannot be placed on the resource-hour scale at all, so it is
left out of the row and counted as `no-runtime=N`.

A query that fails (refused, timed out, lost on the way or answered with a malformed result)
leaves its figure unmeasured, `-`, as a metric the site does not have would, but it is never
read as absent. Each such failure is a warning on stderr that names the job, the metric and the
cause. A job whose failed metric is one the grade reads, a voting metric or a floor, and that
no stored figure or Slurm accounting stands in for, gets no grade: a single job prints
`Efficiency: unknown` with the reason, and in a selection the job is left off the problem lists
and counted as `query-failed=N`, since judging it on its other metrics could call it wasteful
while the metric that failed was busy. Its other figures still vote in their tallies. The
averaged table of `sgpu report` follows the same rule. A running job whose core-count query
fails is named with that failure rather than as a job with no CPU or memory records. Each host
figure is judged on its own queries: `CPU%` is unknown when the CPU-time or the core-count query
failed, even when the other one answered, and `MEM%` when the memory-use or the allocation query
failed. The failure is dropped only when another source, such as Slurm accounting, gives the
job that figure. The `GPU%` and `GMEM%` that a running job's summary is filled with from the
GPU exporter follow the same rule. So does a Slurm accounting query that fails: the `CPU%` and
`MEM%` it was asked for are unknown, with its reason. When Slurm was only the fallback and a
host query had already failed, that host query's reason is the one given.

Bands are computed from the stored value, not the printed one. A job whose `OCC%` prints as `15.0`
may be 14.96 and so below a cutoff of 15; banding the printed string would make the report depend
on its own formatting.

How the pooled row, the bands and the problem jobs are laid out and read is in
[reference.md](reference.md#the-report-block), including why green is not the same as efficient.

## 5. Reconstructing the summary for a running job

Slurm stores the summary when a job ends, so a running job has none. sgpu rebuilds one from
Prometheus in the summary's own shape, so every view, `--csv` and `plot` work unchanged.

| summary field | query | reducer |
|---|---|---|
| `cpus` | `cgroup_cpus{jobid='<raw>',step='',task=''}` | max |
| `total_time` (per node) | `cgroup_cpu_total_seconds{...}` | max |
| `used_memory` | `cgroup_memory_rss_bytes{...}` | max |
| `total_memory` | `cgroup_memory_total_bytes{...}` | max |
| `gpu_utilization` | `nvidia_gpu_duty_cycle and nvidia_gpu_jobId == <raw>` | avg |
| `gpu_used_memory` | `nvidia_gpu_memory_used_bytes and ...` | max |
| `gpu_total_memory` | `nvidia_gpu_memory_total_bytes and ...` | max |

Details that matter:

- The job id matcher takes the raw ID ([section 3](#raw-versus-display-job-ids)), and its label is
  `[site] jobid_label`.
- `step=''` and `task=''` (the default `[site] cgroup_selector`) select the job-level cgroup rather
  than a per-step one. An `=''` matcher also matches a label that is absent, which is the case on
  exporters that do not emit it.
- Values are rounded to the precision the stored summary uses, so rebuilt rows do not print
  `93.1386%` beside stored rows printing `93.1`.
- A failure degrades to blank columns. With no Prometheus endpoint configured at all the views say
  so, rather than printing dashes that look like idleness.

## 6. Why a recomputed window can disagree

Worth understanding before trusting any recomputed utilization figure.

`GPU%` from the summary and `GPU%` recomputed from Prometheus are the same metric under the same
reducer, yet can differ by several points on a short job. The cause is the window boundary: the
summary is what jobstats computed at the job's end, while a recomputation rebuilds the window from
`sacct`'s `Start` and `End`.

Measured on a 570-second job with one GPU (60-second scrape interval, so about 10 samples):

```
raw samples inside [start,end]:  100, 0, 94, 93, 89, 92, 79, 86, 86, 80
mean of those                    79.9
stored summary                   77.9
recomputed at sacct's End        72.5
recomputed 30 s earlier          77.7
```

One sample is worth roughly 8 points at this length, and the job's ramp-down sits just outside the
window. It is not the clip (clipped and unclipped both give 72.5) and not subquery step alignment.

Two conclusions:

1. Prefer the stored value when it exists, which is the rule in
   [section 1](#preference-order). It makes the views agree and removes the boundary question.
2. Agreement improves with window length. Measured across 1270 active GPUs, comparing
   `DCGM_FI_PROF_GR_ENGINE_ACTIVE` with `nvidia_gpu_duty_cycle`:

   | window | median absolute difference | 95th percentile | correlation |
   |---|---|---|---|
   | instant | 1.97 | 53.3 | 0.876 |
   | 5 minutes | 2.18 | 23.5 | 0.937 |
   | 1 hour | 1.19 | 7.2 | 0.9914 |

   The instantaneous outliers are sampling artifacts: the two exporters scrape on independent
   60-second cadences.

## 7. Reading the columns correctly

`GPU%` and `SM_ACT%` are not interchangeable, and the gap between them is the useful signal:

- `GPU%` and `ENGINE%`: was the GPU busy at all (any kernel resident)
- `SM_ACT%`: how much of the GPU's width was engaged
- `OCC%`: how full the engaged SMs were

Measured across 1270 active GPUs over a 1-hour average, signed difference against `GPU%`:

| | mean signed difference | below | above |
|---|---|---|---|
| `GR_ENGINE_ACTIVE` | -0.43 | 29% | 23% |
| `SM_ACTIVE` | -19.86 | 93% | 2% |

So `ENGINE%` is an unbiased stand-in for `GPU%`, while `SM_ACT%` runs about 20 points lower and
must not be read as "GPU utilization". A job reading 91, 65 and 36 for `GPU%`, `SM_ACT%` and
`OCC%` was never idle, but spread its kernels over about two thirds of the SMs and filled about a
third of the warp slots, which a single utilization number cannot show.

`GMEM_GB` (NVML) and `FB_USED_GB` (DCGM) both report used framebuffer, from different exporters,
and disagree by a few tenths of a GiB. `GMEM_GB` is the one comparable with jobstats.

Note the `G`: a bare `MEM%` means host memory, so GPU memory is always `GMEM...`.

### Power

`POWER_W` is graded in watts against a floor, not banded as a percentage. Idle draw is a property
of the card, so an idle RTX PRO 6000 outdraws a working V100, and `[eff.floor.power]` sets the
floor per model. The model is read from the exporter's model label (`name` on NVML series,
`modelName` on DCGM series) on a query that is made anyway.

Its waste is the GPU-hours held while below the floor, all of it or none. Scaling by how far below
would imply that 50 W wastes twice what 100 W does, and watts are not utilization.

Why include it when it largely agrees with `GPU%`? It is the one idle signal a duty cycle cannot
fake: a job holding a trivial kernel resident reads busy on `GPU%` and draws idle watts. Measured
over one day on one cluster, the two did agree (the four lowest-power jobs sat at 73 to 74 W with
`GPU%` 0), but power is not a restatement: the correlation of `POWER_W` with `GPU%` was 0.69,
against 0.76 between `GPU%` and `SM_ACT%`.

## 8. MIG

On a partitioned node the two exporters disagree about what a GPU is: NVML reports each MIG
instance with a `MIG-...` UUID, each inheriting its parent's minor number; dcgm-exporter reports
the physical card under its `GPU-...` UUID, distinguishing instances by a separate `GPU_I_ID`
label.

- `--ts` is correct for MIG: keyed by UUID, one row per instance, labeled `MIG n.i`. An instance's
  memory total is the instance's own, so its `GMEM%` is per instance.
- DCGM columns read `-` on a MIG row. A `MIG-...` UUID never equals a `GPU-...` one and nothing
  maps between them; attributing the whole card's DCGM values to one instance would be misleading.
- `GPU%` is not available on MIG: NVML does not report a duty cycle when MIG is enabled. Measured
  on one node, the join series returned 11 series while the duty cycle returned 3, only for its
  cards without MIG. A fully partitioned node reports none.
- The per-GPU rows of a finished job's summary merge instances, because the summary keys GPUs by
  minor number, which instances share. `--ts` is the accurate view for MIG.
- `sgpu sweep` never cancels a job whose allocation is MIG slices, or whose series come from a
  `MIG-...` device or a card with a `GPU_I_ID` label; see
  [../sweep/admin.md](../sweep/admin.md#what-counts-as-idle).

## 9. Verifying a number by hand

An exporter can be read directly from a login node, bypassing Prometheus, the scrape delay and the
reduction:

```bash
curl -s http://<node>:<exporter port>/metrics | grep nvidia_gpu_duty_cycle
```

Each line it prints is one GPU's current value:

```
nvidia_gpu_duty_cycle{minor_number="0",name="NVIDIA H200",uuid="GPU-bab5106b-..."} 99
```

To check a reduced value, resolve the raw ID first, then reproduce the query:

```bash
sacct -j 74843528_6 -o JobID,JobIDRaw,Start,End,Elapsed
```

The first query shows which GPUs the job held, and when. The second reproduces the reduction. The
third reads the stored samples of one GPU:

```promql
nvidia_gpu_jobId == 74843629
avg_over_time((nvidia_gpu_duty_cycle and nvidia_gpu_jobId == 74843629)[7200s:])
nvidia_gpu_duty_cycle{uuid="GPU-..."}[7200s]
```

The third is a range-vector selector. Run it as an instant query evaluated at the end of the
window, such as the job's `End` from `sacct`. Below, `<url>` is `[prometheus] url` of
`scope.toml`, and `time` takes a Unix time (`date -d <End> +%s`) or an RFC 3339 time:

```bash
curl -s '<url>/api/v1/query' \
  --data-urlencode 'query=nvidia_gpu_duty_cycle{uuid="GPU-..."}[7200s]' \
  --data-urlencode 'time=<End as a Unix time>'
```

It returns every scrape that Prometheus stored for that GPU in the 7200 seconds before `time`,
each with its own timestamp, so a scrape that never arrived shows as a gap between timestamps.
Without `[7200s]` the selector is not evidence of the samples. As an instant query it returns one
sample, the newest within five minutes before `time`. As a range query, such as a graph in the
Prometheus web interface or in Grafana, it is evaluated once per step: a step can repeat the
reading of an earlier scrape for up to five minutes, and when several scrapes fall within one
step only the newest is shown. Such a graph is a visualization of the shape, not raw evidence.

`sgpu scope --ts` emits a stepped view of this kind as CSV, one sample per GPU at each step of
`--step`, and pipes into `sgpu scope plot`. It shows the shape, and the range-vector query above
checks the samples behind it.

The endpoint URL can embed a credential, so sgpu masks it wherever it prints one, in
`sgpu scope config`, `sgpu scope probe` and error messages (`https://***@host/path`), and their
output is safe to paste into a ticket.

## 10. Known limits

- Recomputed utilization is sensitive to the window boundary on short jobs
  ([section 6](#6-why-a-recomputed-window-can-disagree)). The preference order avoids it for
  finished jobs; there is no summary to prefer for running ones.
- The running view's join query is not scoped to a cluster, so a Prometheus serving several
  clusters could in principle collide on job ID.
- MIG: no DCGM columns, no `GPU%`, and merged rows in the per-GPU summary of a finished job
  ([section 8](#8-mig)).
- The running view's runtime average costs roughly one query per job per metric, because PromQL
  cannot vary a window per series, where `--instant` is one query per metric for the whole
  selection. Measured on one 110-job partition: 628 queries against 12.

  That cost is paced, not capped. The selection is queried in batches and each batch's rows print
  as they land, so a wide selection is a table filling in rather than a blank wait.
  `[prometheus] max_queries_per_second` and `query_burst` hold the rate the server sees; the burst
  keeps pacing out of the way for ordinary use. Pacing spreads queries out and removes none;
  narrowing the selection, with `-p` or `--min-elapsed` for example, is what reduces the count.

  Above `[defaults] max_running_jobs` (2000) a running selection is refused rather than measured:
  a backstop against a typo, not a cost policy.
