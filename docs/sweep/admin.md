# Operating `sgpu sweep`: finding and acting on idle GPUs

`sgpu sweep` is for cluster operators. It measures the running jobs of the configured
partitions, confirms which of them hold GPUs that sat idle, records what it found, and, only
when the command line arms it, notifies the owners. Without an arming word no mail is sent.

sgpu 0.1.0 does not cancel jobs. The kill stage decides and records which jobs it would cancel,
as a dry run. Canceling is implemented and tested against a faked Slurm, but `--kill execute`
and `sgpu sweep kill-jobs --execute` are refused with exit status 2 before any Slurm command
runs, the operator check included. A later release turns canceling on after a live test. The
steps of the kill stage below describe that code, which this release does not run past the
dry run.

```
sgpu sweep preflight                  can this host measure anything
sgpu sweep run                        rehearsal: sweep every partition, write nothing
sgpu sweep run --sweep                measure and record
sgpu sweep run --kill                 decide and record; cancels nothing
sgpu sweep run --kill execute         refused in sgpu 0.1.0, which does not cancel jobs
sgpu sweep run --email                compose and record notices; sends nothing
sgpu sweep run --email test           send every notice to [mail] test_email only
sgpu sweep run --email execute        send the notices to the users
sgpu sweep query actions --by-user    what was decided, and what happened
```

This page describes what each stage does and in what order it checks things. Every key of the
configuration files is in the [configuration reference](../configuration.md), running rounds on
a schedule is in the [deployment guide](../deployment.md), and the tables of the store are in
the [store schema](../store-schema.md).

- [What counts as idle](#what-counts-as-idle)
- [Job classes](#job-classes)
- [A round and its stages](#a-round-and-its-stages)
- [The health gate](#the-health-gate)
- [The kill stage](#the-kill-stage)
- [Notices](#notices)
- [Arming, operators and locks](#arming-operators-and-locks)
- [Acting on a stored run](#acting-on-a-stored-run)
- [A safe rollout](#a-safe-rollout)
- [Reading the store back](#reading-the-store-back)

## What counts as idle

`[sweep] idle_gpus` is `"all"` or `"any"`, default `"all"`. With `"all"`, a job is confirmed
idle (`qualified` in the store, the `wasteful` label) only when all of the following hold.

1. It has run longer than the runtime floor: the longer of `[sweep] min_elapsed` (default `30m`)
   and `[sweep] window` (default: `[defaults] verdict_window` of `scope.toml`, `180m`). Younger
   jobs are not measured at all. `sgpu sweep config` says which of the two is in force. The kill
   stage checks it again against the floor in force when it re-measures the job.
2. The sweep's window means grade it `wasteful`. A job is graded by its best voting metric
   (by default `GPU%`, `SM_ACT%`, `TENSOR%`, `DRAM%` and `CPU%`) against the
   `[thresholds.timeslice]` edges, so one busy measure keeps a job off the list. `CPU%` can vote
   no higher than `inefficient`: busy CPUs keep a job out of `wasteful` without making it look
   healthy. A job whose query failed for a metric the grade reads, a voting metric or a floor,
   is `no-data` here and is not measured again: it is never graded on its other metrics.
3. A second measurement of that job alone, at each step of `[prometheus] sampling_period`
   across the same window and three scrape intervals more (of `min_idle` and three more, if
   longer), gives the same verdict
   over the window, and the verdict is not withheld. The verdict, its averages and its count
   of expected and arrived samples are judged on the window alone, ending at the newest
   sample of any GPU or CPU series; only the idle run in step 4 reads the rest of the fetch.
   A CPU sample counts even at a stamp where no GPU sample arrived, so CPU activity newer
   than every GPU scrape still keeps the job out of `wasteful`, and the GPU sample that never
   arrived stays missing, never idle. In this verdict `CPU%`, and any other voting metric of
   the node, is the mean of the job's busiest node, not of all its nodes, so CPU work on one
   node of several keeps the job out of `wasteful`. The grading of step 2 pools the nodes,
   which can only let more jobs through to this check. A `POWER_W` reading above its floor is
   not activity: a floor lowers a verdict to `inefficient` at most, so it never decides
   whether a job is `wasteful`. The verdict is withheld
   when the job is younger than the window, when the window holds fewer than 30 expected
   samples, or when fewer than half of the expected samples arrived.
4. Its idle evidence shows unbroken idle time on every GPU, in every voting GPU metric, for
   longer than `[sweep] min_idle`, as described next.

With `"any"`, the sweep also confirms a job when one GPU or more is idle. Each such GPU's
own means must vote wasteful in the first measurement, its own unbroken idle run in the
second measurement must be longer than `min_idle`, and the second verdict over the idle
GPUs alone must be wasteful. A refusal of the whole job applies with both values. CPU use is not read
for a job confirmed by its idle GPUs: it is `wasteful` whatever its CPU use. A job with every
GPU idle and busy CPUs is therefore `wasteful` with `"any"`, where `"all"` gives only
`gpu-wasteful`. The re-measurement before a cancellation keeps the CPU check, and a job
that uses part of its GPUs is never canceled with either value.

With `"any"`, a round re-measures more jobs and the confirmed share rises. Check
`[health] max_confirmed_share` before changing the rule. The health gate's history check
compares runs of the same rule only and is `unchecked` for the first runs after a change.

The idle evidence is measured on every voting GPU metric that was measured (by default `GPU%`,
`SM_ACT%`, `TENSOR%` and `DRAM%`), on each allocated GPU apart. A sample is idle when it is
below that metric's `wasteful` edge in `[thresholds.timeslice]` (2% by default), and a GPU is
idle at a stamp only when each of these metrics has an idle sample there. A busy sample of any
of them on a GPU ends that GPU's run. With `"all"`, it also ends the job's run.
With `"all"`, the window means of steps 2 and 3 pool each metric over all
the GPUs of the job, so one busy GPU among idle ones can still be graded `wasteful` there. The
idle evidence never pools, so that GPU keeps the job from qualifying with `"all"`. For example, a job on
four GPUs with `GPU%` at 0 on each of them and `SM_ACT%` at 7 on one of them has an `SM_ACT%`
mean of 1.75, below the 2% edge, but no idle time with `"all"`.
With `"any"`, a job with 1 busy GPU of 4 can qualify on the other 3: each idle GPU's own
means must vote wasteful, its own unbroken idle run must exceed `min_idle`, and the second
verdict over those 3 GPUs alone must be wasteful. The job is `wasteful` regardless of CPU
use, notices show `3 of 4 idle`, and it is never canceled.

The lead metric is the first voting metric, in catalog order, that was measured, normally
`GPU%`. When the lead is not a GPU metric the idle time is unknown, and so it is when a voting
GPU metric that the measurement asked for comes before the lead but has no valid sample: a
later metric never stands in for it. A voting GPU metric after the lead is in one of three
states. It is absent when Prometheus answered its queries with no series for the job's GPUs,
and it is then left out, as the verdict leaves it out. It is measured when it has valid
samples, and one that has valid samples on some GPUs of the job but none on another leaves
the idle time unknown, because activity on that GPU cannot be ruled out. It is unknown when
its series came back but none of their readings is valid on any GPU of the job (NaN, an
infinity, text, a DCGM blank sentinel or an impossible percentage), whether the job has one
GPU or many: the idle time is then unknown, and each verdict that votes on the metric is
`no-data`, with the reason `every SM_ACT% reading is invalid`. A host metric such as `CPU%`
whose readings are all invalid is unknown in the same way, which leaves `gpu-wasteful` as it
is.

A metric is left out only when Prometheus answered its queries with no series, as on a site
without the profiling metrics. A query that failed (refused, timed out, lost on the way or
answered with a malformed result) leaves its metric unknown, not absent. The queries a metric
rests on are its range query, the `timestamp()` query that shows each sample is a scrape of its
own, the job join queries that give its GPUs to the job and, for a host metric such as `CPU%`,
the core count or memory size it is a share of. When one of them fails for a voting GPU metric
the idle time is unknown, and when one fails for any metric a verdict votes on, or for a floor,
that verdict is `no-data`. The reason names the metric and the failure, for example `the
SM_ACT% range query failed: query timed out`. A failed query of a host metric leaves
`gpu-wasteful`, which judges the GPU metrics alone, as it is. A GPU discovery query that fails
and leaves the job with no cards refuses the measurement. None of this asks a query more than
an answered measurement does. A query lost on the way, by a timeout or a failed connection,
ends the job's measurement: its later queries are not asked, and each is named as not asked
after the lost one, so a Prometheus that hangs costs one timeout per job. A refused or
malformed answer fails its own query alone.

- Idle time is counted back from the newest sample and timed from the first of the
  consecutive idle samples to the last, so `n` samples a scrape step apart are `n - 1` steps
  of idle time. The first sample that is not idle, or a missing sample, ends the run. It
  never exceeds the time from the job's start to its newest sample, and a job whose start
  time Slurm accounting does not give has unknown idle time.
- Unknown is never idle. A blank cell, a value that is not a number (such as `n/a`, or a JSON
  `true` or `false`, never read as 1 or 0), NaN or infinite, a DCGM blank sentinel (any
  magnitude of 2^47 or more) or a percentage outside 0 to 1000 is kept as unknown: it ends
  the run, and when it is the newest sample the idle time is unknown. So is a reading on
  which two series for the same GPU disagree, for example a card
  that two exporters report: neither is taken to be the card's own, and equal readings count
  as one. A value that is not a number disagrees with any reading, so beside an idle reading
  of the same GPU and stamp it leaves that sample unknown, whichever series Prometheus returns
  first. At one stamp a busy reading outranks an unknown one, and an unknown reading outranks
  an idle one. Readings are judged with every digit Prometheus returned, never as the rounded
  figures the views print, so a reading just over a fractional cutoff stays busy and a small
  negative percentage stays unknown.
- Samples are judged at the step the second measurement asked for, the scrape interval, never
  at a spacing guessed from the samples that arrived. A scrape that never arrived is a missing
  sample, not a sign of a slower scrape, so a series that lost every other scrape does not
  read as unbroken. A series scraped less often than `sampling_period` says cannot show
  unbroken idle time either.
- Both rules require evidence for the whole allocation. The series of each metric must cover
  exactly as many GPUs as Slurm accounting allocated to the job, and on each node exactly as
  many as Slurm placed there. The job's idle time with `"all"` is the time all its GPUs were
  idle together in every one of the metrics: the
  overlap of the unbroken idle runs of each metric on each GPU, from the latest first idle
  sample among them to the earliest newest sample, so a GPU or a metric whose run starts later
  or ends earlier shortens it. With `"any"`, each GPU's own unbroken run is checked against
  `min_idle`, and the second verdict judges the idle GPUs alone.
  A job on several nodes has unknown idle time when
  `squeue --json` gives no count per node; see
  [Which GPUs belong to a job](#which-gpus-belong-to-a-job). A series from another node, a GPU
  count that does not match, or series that do not name each card by one UUID make the idle
  time unknown too.
- The newest sample must be fresh: no older than three scrape intervals or five minutes,
  whichever is longer, when the job is measured. A stale series makes the idle time unknown.
- A sample counts only when the raw scrape behind it, the time that `timestamp()` of the
  series gives, was taken strictly within the scrape interval before its stamp, and only
  while the job join that gives the GPU to the job was scraped within that interval too. A
  Prometheus range query otherwise answers each step with the newest sample of the last five
  minutes, so a series that stopped reporting without a staleness marker would go on
  repeating its last value as if it were still being scraped. The bound is on the raw scrape
  time, so one scrape never counts at two steps, whether the backend's range windows are
  closed at their start (Prometheus 2.x) or open there (Prometheus 3). A scrape that never
  arrived therefore ends the run, and for freshness the newest sample is taken to be a whole
  scrape interval older than its stamp.
- The raw scrapes behind consecutive samples of a GPU or CPU series must also be no more
  than one and a half scrape intervals apart for a run to go on through them. The half
  interval lets a scrape run late, while the scrapes on either side of one that never arrived
  are two intervals apart. The rule also holds across series. When another series takes over
  the metric of a card or a node, for example when its exporter is replaced and reports it
  under another `instance` label, the first raw scrape of the new series must be no more than
  one and a half intervals after the last one of the old series. A longer gap ends the run,
  even though neither series lost a scrape. Where two series report the card or the node at
  the same step, the earliest scrape behind a sample is compared with the newest scrape behind
  the sample before it. The same rule applies to the job join that gives each GPU to the
  job, with the join's own raw scrape times. A join scraped at other times than the GPU series
  still counts, but a join scrape that never arrived ends the run, even when the GPU series
  lost no scrape. Where a site sets `[site] gpu_job_label`, the scrapes of the join and of the
  labeled series that name the job are taken together, so a scrape of either one keeps the
  GPU attributed. When scrapes are further apart, the run ends between them, but the later
  sample still counts with its own reading: a busy reading ends the idle time, and an idle one
  starts a new run. The second measurement asks Prometheus for these raw scrape times with
  one more query per metric, and with two more queries per job for the join and two for the
  labeled series.
- A job on MIG slices or on shared GPUs has unknown idle time, because the attribution of a
  slice or a share to one job is not verified. That is a job whose allocation names a MIG
  profile (a GPU type such as `1g.10gb`, in its AllocTRES or in `squeue --json`), `gres/shard`
  or `gres/mps`, or whose series come from a `MIG-...` device or from a card that dcgm-exporter
  reports by `GPU_I_ID`.
- With `"all"`, or in the re-measurement before a cancellation, a voting metric with a
  ceiling in `[eff.ceiling]` of `scope.toml`, `CPU%` by default, must
  have been measured on every node of the job for it to be `wasteful`. The policy names these
  metrics, so one whose samples are all missing is still required. A node's series counts only
  when its newest sample is fresh, by the rule above, and it holds at least half of the
  expected samples of a window of at least 30. Without such a series on every node a busy CPU
  cannot be ruled out, and only `gpu-wasteful` can still qualify.
- The idle span, measured between the first and last fresh scrape, less one scrape interval
  for timestamp skew, must be strictly longer than `min_idle`, which defaults to the window.
  The span is timed between the stamps of the samples, and a sample may have been scraped up
  to one scrape interval before its stamp, so the scrapes themselves span at least the idle
  time less one interval. The rule holds whether the backend's range windows are open or
  closed at their start.

For example, with `idle_gpus = "all"`, `window = "3h"` and `min_idle` unset, the idle span on
every GPU, ending at a fresh sample, less one scrape interval must be more than 10800 seconds.
At a 60-second scrape
that is 183 consecutive idle samples: their stamps span 10920 seconds, and 10860 is more than
10800. The stamps of 182 samples span 10860 seconds, and 10800 is not more than 10800. Any
`min_idle` from 10800 to 10859 seconds takes 183 samples. The second measurement reaches three
scrapes past the window so that 183 fit with one to spare, for example when the newest scrape
has not arrived yet.
The store keeps the measured idle time (`idle_now_s`, timed between sample stamps, before the
interval is taken off), the requirement (`min_idle_s`) and, when the idle time is unknown, the
reason (`idle_evidence`).
The record keys and store columns `idle_rule`, `gpus_idle` and `idle_units` keep the rule
(`all` or `any`), the idle GPU count and the GPU names as a JSON array of `node:gpu`.

With `"all"`, `gpu-wasteful` (`gpu_qualified` in the store) is the same judgment on the GPU
metrics alone, so it also includes jobs whose CPUs are busy. The kill stage acts on it only when `[kill] labels`
names it; see [The kill stage](#the-kill-stage).

To look at one job by hand, `sgpu scope JOBID --verify --full` prints a timeline, measured
active and idle time per GPU, and a verdict. It is a diagnostic, not the evidence that the sweep
confirms a job on, and its verdict and idle time can differ from the sweep's. It reads the
ordinary series over its own window (by default `[defaults] verdict_window`). There, when a
scrape is missing and no staleness marker ended the series, a range query repeats the series'
last sample for up to five minutes, so a missing scrape can read as an idle sample and leave the
idle run unbroken. The sweep's second measurement keeps only fresh scrapes, breaks the idle run at
such a gap and fetches three scrape intervals more, as described above. For the sweep's own
verdict on a job, rehearse it: `sgpu sweep run --sweep PARTITION --no-write` measures the
partition as a round does, prints each job's verdict and whether it is confirmed, and writes
nothing.

### Which GPUs belong to a job

The GPUs of a job are the cards that the site's job-to-GPU join names for it: the
`[site] gpu_job_join` series (`nvidia_gpu_jobId` by default), or the `[site] gpu_job_label`
label on DCGM series where a site sets one. The sweep does not take that mapping on trust.
Before the idle time counts, it checks the cards against Slurm:

- Every card is on one of the job's nodes.
- Each node has exactly as many cards as Slurm placed there. The count comes from
  `gres_detail` in `squeue --json`. A job on one node needs no count, because all of its GPUs
  are on that node.
- Each card has one UUID, and no UUID is on two cards. That holds for discovery too: when the
  job join places one UUID on two cards, on two nodes or at two minor numbers of one node, the
  second measurement refuses the job instead of keeping either place.
- No card is a MIG device, and the job holds no `gres/shard` or `gres/mps`.

A job on several nodes therefore needs `squeue --json` with `gres_detail`. Without it the
sweep cannot tell how many of the job's GPUs each node holds, and the job is never confirmed.

Measuring and warning do not compare Slurm's device indices, the `IDX` in `gres_detail`, with
the cards' minor numbers. An index is a position in the node's GRES list, which `gres.conf` or
Slurm's GPU autodetection orders. It is not a device number. On one node of a production
cluster, Slurm's indices 0, 1, 2 and 3 were the devices with minor numbers 1, 0, 3 and 2, so a
job given indices 0 and 2 ran on minors 1 and 3. Warnings therefore keep trusting the site's
job-to-GPU join, checked as above.

The kill stage does compare them, just before each cancellation (step 8 below). On every node
of the job, the indices that a fresh `squeue --json` gives in `gres_detail` must be exactly the
minor numbers of the cards the live re-measurement read, or the job is not canceled. A node
whose `gres_detail` gives only a count, such as `gpu(CNT:2)`, or no index list, refuses the
cancellation too.

Equal numbers show that the cards are the job's only where each index is the minor number of
the GPU at that position. Elsewhere they can agree while the cards are wrong: on the node above,
a job given indices 0 and 2 holds minors 1 and 3, and a job join that wrongly gave it minors 0
and 2 would match. The comparison is there to catch such a join, so the kill stage accepts a
node of the job only in one of two cases:

- The node is in `[kill] gres_in_minor_order`, the nodes whose GRES list an administrator has
  verified to be in minor order.
- The job holds every GPU of the node: its indices there are 0 to N-1, where N is the node's
  `gres/gpu` count in `CfgTRES`, which the kill stage asks `scontrol show node` for. No other
  job holds a card there, whatever the order. This relies on the node's GRES list naming every
  GPU in the node.

On any other node the job is not canceled, and the recorded reason names the node. Nothing
that sgpu reads says which device a GRES index is: `squeue --json`, `scontrol show job` and
`scontrol show node` give indices and counts only, and the exporters label a card with its
minor number or UUID, not its index. In a sample of 37 running jobs on that cluster, the
indices and the join's minor numbers agreed for 36, but agreement does not prove the order.

To verify a node, run `slurmd -G` on it as root. It prints Slurm's GPUs for the node in index
order, each with its device file `File=/dev/nvidiaN`, where N is the minor number;
`nvidia-smi -q` shows the same `Minor Number` for each GPU. The node is in minor order when the
GPU at index i has minor number i for every i. Where the job join is a DCGM label
(`[site] gpu_job_label`), the card number on the series is DCGM's `gpu` id rather than the
minor number, and each index must equal that id instead. Check a node again after any change to
its GPUs, driver, `gres.conf` or Slurm, and list only nodes checked since.

## Job classes

### The classes

The sweep sorts the jobs it judges into classes by the basis of the verdict. Each basis has
three levels, and a confirmed wasteful job carries the flag of its basis in its record:

| Basis | Job kind | Metrics | good | bad | wasteful | Flag in the record |
|---|---|---|---|---|---|---|
| cpu | cpu | `CPU%` alone | `cpu-good` | `cpu-bad` | `cpu-wasteful` | `cpu_qualified` |
| gpu | gpu | the GPU metrics alone | `gpu-good` | `gpu-bad` | `gpu-wasteful` | `gpu_qualified` |
| cpu and gpu | gpu | all metrics | `good` | `bad` | `wasteful` | `qualified` |

A job is wasteful below the wasteful edge, 2 percent by default. It is bad in the tier
`inefficient`, 2 to 10 percent, and good in each higher tier. `MEM%` has no part in the cpu
verdict. Good and bad are counts for each round, in the health snapshot and the store table
`sweep_health`; only a wasteful candidate gets a record for each job.

The built-in wasteful edge of `CPU%` is 2. A site that wants the earlier edge of 5 sets
`cpu = 5` in the `wasteful` edge table of each view, `[thresholds.summary.wasteful]` and
`[thresholds.timeslice.wasteful]`.

### The switch

The cpu classes exist only with `[sweep] cpu_jobs = true`. The default is `false`: then the
sweep judges only jobs that hold GPUs, and each record, notice, table and decision is that of
a version without the cpu classes. The key is in the
[configuration reference](../configuration.md).

### How the sweep finds the job kind

A node is of the kind `gpu` when the `CfgTRES` field of `scontrol -o show node` has `gres/gpu`
above 0, else of the kind `cpu`. A job is a cpu kind job when it holds no GPU, and a gpu kind
job when it holds one GPU or more. The sweep reads the kind from the GPU count of the job and
the node records of Slurm. Missing GPU telemetry never makes a job cpu kind.

The GPU count comes first from the GRES text of the job in `squeue`. That text holds only the
GRES for each node, so it names no GPU for a job submitted with `--gpus`. For the jobs with
no GPU in that text and a GPU node among their nodes, the sweep asks `squeue --json` once and
reads the count from the allocated TRES. A job with no node of the kind `gpu` needs no such
question.

When the kind cannot be decided, the job is refused for that round with a reason and counted
in `kind_refused_jobs`. This happens to a job on a node with no node record, to a job that
holds GPUs on a node that Slurm lists with no GPU, to a job whose GRES names only a GPU share
(`gres/shard` or `gres/mps`), and to a job on a GPU node when `squeue --json` gives no answer,
no longer lists the job, or gives an entry that does not prove the count. An entry proves a
count of 0 only when its allocated TRES names the CPUs of the job and its `gres_detail` names
no GPU and no GPU share. With `cpu_jobs = true` such a job is no candidate in that round,
also when it holds GPUs.

A job with no GPU on a GPU node is a cpu kind job. It can get a warning, but it is never
selected for a cancellation.

### When a cpu kind job is confirmed

A cpu kind job is confirmed `cpu-wasteful` when all of these are true:

- Its `CPU%` is below the wasteful edge in both measurements of the round.
- Each node of the job has an unbroken run of low CPU use longer than `[sweep] min_idle`, up
  to the newest scrape.
- Its idle CPU count is `[sweep] cpu_idle_count` or more.

### The idle CPU count

The telemetry has one CPU series for each job and node, not one for each core, so the sweep
cannot name the idle cores. It proves a minimum instead. The busy cores B of a job are its
mean CPU use in units of one core. A job that used B cores on average has at most
floor(B / 0.5) cores at or above half a core. So at least the CPUs of the job minus that
number are below half a core. The result, never below 0, is the idle CPU count:

```
idle CPU count = max(0, cpus minus floor(B / 0.5))
```

The limit of half a core is fixed; it is not a key. For a job on more than one node the busy
cores are an upper bound, so the idle CPU count stays a proven minimum. The record key and
store column is `cpus_idle`; the allocated count is `cpus_alloc`.

`[sweep] cpu_idle_count` is the least idle CPU count for `cpu-wasteful`: a whole number, at
least 1, default 1, one value for all partitions. With the default each job below the edge
passes. With `cpu_idle_count = 4`:

| CPUs of the job | CPU use | busy cores | idle CPU count | result |
|---|---|---|---|---|
| 1 | 1 percent | 0.01 | 1 | not `cpu-wasteful` |
| 8 | 1 percent | 0.08 | 8 | `cpu-wasteful` |
| 64 | 1.6 percent, one busy core | 1.0 | 62 | `cpu-wasteful`, for a warning |

The busy core rule of the kill stage keeps the third job from a cancellation. A cpu kind job
below the edge with fewer idle CPUs than `cpu_idle_count` counts as `cpu-bad`, and also in the
counter `cpu_small_jobs`. It gets no warning.

### How to select `cpu_idle_count`

Set `cpu_jobs = true` and `cpu_idle_count = 1`, then run rounds that only measure and record,
with no `--kill` and no `--email`. Such a round cancels nothing and sends nothing. The line it
prints for a partition ends with the cpu part
`; cpu: N job(s), N wasteful, N below the idle CPU count, N kind refused`. Then list the
confirmed jobs:

```
sgpu sweep run --sweep
sgpu sweep query latest --class cpu-wasteful --csv
```

The column `idle_gpus` shows each job's idle CPUs and allocated CPUs as `N/M CPUs`. The number
of jobs that a larger `cpu_idle_count` confirms is the number of rows whose N is that value or
more. Count over several rounds and several times of the day before you select a value. A
larger value leaves small jobs alone: with `cpu_idle_count = 4` a job with 1, 2 or 3 CPUs is
never `cpu-wasteful`. After a change of `cpu_idle_count` the history rule of the health gate
has no history for the new value, so its first 5 rounds are `unchecked`.

### What each class can get

`[mail] notify` chooses the classes that get a warning, and `[kill] labels` the classes that
the kill stage acts on (see [Notices](#notices) and [The kill stage](#the-kill-stage)). Both
need `cpu_jobs = true` for `cpu-wasteful`. This policy warns for `cpu-wasteful` only, and warns
and selects for cancellation for `wasteful` and `gpu-wasteful`:

```toml
[sweep]
cpu_jobs = true
cpu_idle_count = 2

[mail]
notify = ["wasteful", "gpu-wasteful", "cpu-wasteful"]

[kill]
labels = ["wasteful", "gpu-wasteful"]
```

`sgpu sweep config` prints the class table of the active configuration: one line for each
class with its job kind, and whether it gets a warning and a cancellation.

### Jobs that are idle by design

Interactive sessions, workflow head jobs, schedulers of worker pools, tunnels, database
servers and notebooks can sit idle by design. Put their users, accounts or partitions in
`[kill.never]` and `[mail.never]`. The warn first rule, the busy core rule and `[kill.never]`
protect such a job from a cancellation, not from a warning; `[mail.never]` stops the warning.

sgpu 0.1.0 does not cancel jobs, of any class.

## A round and its stages

| stage | flag | steps, in order |
|---|---|---|
| measure | `--sweep [PARTITION,...]` | `sweep`, `load-jobs`, `health-gate` |
| act | `--kill [dry-run or execute]` | `kill-jobs`, `load-actions` |
| notify | `--email [dry-run, test or execute]` | `group-users`, `email-users`, `load-actions` |

`sgpu sweep run` runs the named stages in that order, in one process. Each step is also a
command of its own (for example `sgpu sweep kill-jobs --help`), which is how a stuck round is
taken apart.

The `sweep` step writes `idle_PARTITION.jsonl`, `idle_PARTITION.csv` and
`idle_PARTITION.health.json` for each partition, and `load-jobs` renames the observations it
loads to `idle_PARTITION.jsonl.last`. A sweep that finds `idle_PARTITION.jsonl` not yet loaded
first renames it to `idle_PARTITION.jsonl.orphan-STAMP`, which the next round loads. When that
name is taken, as by a sweep in the same second, it uses `orphan-STAMP.1`, `.2` and so on: each
name is claimed with an exclusive create before the rename, so an orphan is never replaced.
When the rename fails, the sweep writes nothing for that partition, not even its health snapshot,
leaves the unloaded file as it is, prints the `sgpu sweep load-jobs` command that loads it,
and exits 1. The other partitions are swept as usual. The same holds when the sweep cannot look
up `idle_PARTITION.jsonl` at all, as on a lost mount or a directory it cannot search: a file it
cannot see is never taken for no file, and the error names the path and the cause.

A bare `sgpu sweep run` is a rehearsal of the measure stage: it sweeps every configured
partition, judges each health snapshot, prints the verdicts and writes nothing: no artifact, no
health snapshot, nothing in the store, and it takes no lock. `sgpu sweep run --sweep PARTITION
--no-write` rehearses chosen partitions, and adding `--kill` or `--email` without a mode shows
what those stages would decide, still writing nothing. `--no-write` is refused together with an
arming word. A rehearsal judges coverage, check 5 of [the health gate](#the-health-gate), from
the observations it measured for that run, by the same rule and with the same `[kill] labels`
as the gate. With `--kill` it decides on the partition's `[kill] labels` as a dry round does:
the health gate does not hold its decisions back, and a refusal of the gate is printed on its
own line.

`--sweep` names partitions comma-separated or by repeating the flag, and the names replace
`[sweep] partitions`; `--sweep` alone uses that list. A round that names `--kill` without
`--sweep` acts on what is already recorded: it walks `[sweep] partitions` of its file, or
`[kill.only] partitions` when that list is empty, and decides from the artifact the last sweep
loaded or, with `[kill] run` or `--run`, from the store (see
[Acting on a stored run](#acting-on-a-stored-run)).

Each stage reads its own configuration file, so that where to look, what may be canceled and
who may be written to are three separate answers: `sweep.toml` for the measurement, a kill-stage
file such as `sweep-enforce.toml`, and an email-stage file such as `sweep-email.toml`, each named
with `--config`. The [configuration reference](../configuration.md#how-the-sweep-files-fit-together)
lists which tables each file must carry and which must be identical across them. A round
refuses a file whose `[sweep]` holds a malformed value, such as `min_idle = {}` or
`window = ""`, before it makes a directory or takes the lock, and names the key; it never
falls back to the default for it.

## The health gate

Each sweep writes a health snapshot per partition, and `health-gate` judges it before anything
may act on that sweep. Every check passes, refuses, adds a note or is unchecked; a check whose
result is missing from the snapshot refuses rather than passing. `health-gate` replaces a
snapshot file that cannot be read, whose text is not JSON, or whose JSON is not an object, with a
refusal that says why, so such a file is judged unhealthy and never left unjudged. That
refusal names no run, and the kill stage reports it with the gate's reason. When the refusal
cannot be written, as when a directory stands at the path, `health-gate` names the file and
the error and exits non-zero, and nothing acts on that sweep. A snapshot with a field of the
wrong type refuses before any check runs, and each such field is named in the reasons. A flag such
as `identity_ok`, `reservation_ok`, `disruption_ok`, `nodes_now_ok`, `slurm_ok`, `sched_ok` or
`measured_ok` must be `true` or `false`, so the string `"false"`, `0` or `1` refuses. A count
such as `partition_nodes` or `unexpanded_jobs` must be a whole number, 0 or more, so `"50"`,
`true` or `-1` refuses; `window_end` and the `sdiag` figures may also be `null`. `coverage` and
`slurm_latency_s` must be finite numbers, 0 or more, or `null`, and `partition` and `run_id`
must be strings. `window` must be a duration such as `"180m"`, so a window the checks cannot
read is a refusal and never an error; `swept_at` must be a UTC time such as
`"2026-11-11T12:00:00Z"`, and `measure_problem` a string or `null`. `maint_reservations` must
be a list of objects, each with a string `name`, a
whole-number `start` and an `end` that is a whole number or `null`. A `status_page` record must
be an object whose `ok` is `true` or `false`; its `components` map each name to a status or a
list of statuses, each of its `maintenance` windows has a whole-number `start` and an `end`
that is a whole number or `null`, `missing` and `unreadable` are lists of names, and
`incidents` is a list or `null`. The fields the kill stage reads are checked the same way:
`judged_labels` and `silent_nodes` must be lists of names, and `problem_nodes` an object that
maps each node to a list of reasons. So are the history figures the gate writes:
`history_runs` must be a whole number, 0 or more, and `history_median` a finite number, 0 or
more, or `null`. The cpu class records `cpu_history_runs` and `cpu_history_median` in the
snapshot and the round record. Its snapshot counts include `cpu_measured_jobs`,
`cpu_slurm_jobs`, `cpu_silent_node_count`, `cpu_nodes_with_jobs`, `cpu_qualified_jobs`,
`cpu_good_jobs`, `cpu_bad_jobs`, `cpu_candidates`, `cpu_small_jobs` and `kind_refused_jobs`;
`cpu_idle_count` records the idle CPU count required. This holds when the configuration
turns a check off, such as with `refuse_on_maint_reservation = false`. The counts must also
agree with each other as the sweep and the gate write them, so a snapshot whose counts contradict
each other refuses,
and each contradiction is named in the reasons. `measured_jobs` is at most `classified_jobs`,
`wasteful_jobs` at most `measured_jobs`, and `gpu_wasteful_jobs` at most `classified_jobs`.
`qualified_jobs` is at most `wasteful_jobs` and `gpu_qualified_jobs` at most
`gpu_wasteful_jobs`; `either_qualified_jobs` is at least each of them, at most their sum, and
at most `classified_jobs`. `zero_power_gpus` is at most `power_gpus`, `disrupted_nodes` at
most `partition_nodes`, `unhealthy_nodes_now` at most `nodes_now_total`, `silent_node_count`
at most `nodes_with_jobs`, and `unexpanded_jobs` at most `slurm_jobs`. `unhealthy_nodes_now`
and `silent_node_count` are the number of nodes `problem_nodes` and `silent_nodes` name.
`history_runs` is at most 20, and it is 0 exactly when `history_median` is `null`. So
confirmed jobs among no classified jobs refuse, and do not read as no job classified.
`slurm_jobs` is not compared with `classified_jobs` or `measured_jobs`: squeue is asked apart
from the telemetry, and when it fails it lists no job while jobs were measured, which check 2
refuses.
A partition the sweep could not
measure, because Prometheus or squeue did not answer or it held more running jobs than
`[defaults] max_running_jobs`, still gets a snapshot of its run, marked unhealthy with the
reason. The gate and the kill stage refuse it for that reason alone, and no older snapshot is
judged in its place. A dry run writes no snapshot. The checks, in order:

1. squeue answered during the sweep. Otherwise names and accounts are blank, and the snapshot
   refuses.
2. At least `min_series_ratio` (0.80) of the jobs squeue listed have series. squeue listing no
   jobs while jobs were measured refuses.
3. No more than `max_zero_power_share` (0.50) of the GPUs draw under 5 W, which would read as an
   exporter fault rather than idle GPUs. Each distinct GPU is judged by its own mean power, so
   a large job counts once per GPU and a busy card does not hide a dark one in its job.
4. No more than `max_confirmed_share` (0.50) of the classified jobs are confirmed idle. The count
   is of the jobs the kill labels act on: `qualified_jobs` for `wasteful`, `gpu_qualified_jobs`
   for `gpu-wasteful`, and `either_qualified_jobs`, the jobs confirmed under either one, when
   both are listed. A snapshot without that count refuses.
5. The confirmed jobs have, in the median, at least `min_coverage` (0.50) of their expected
   samples. The confirmed jobs are those of the verdicts the kill labels act on: `qualified`
   for `wasteful`, `gpu_qualified` for `gpu-wasteful`, and either one when both are listed.
   The gate counts them in the observations of the snapshot's own run: the records of
   `idle_PARTITION.jsonl.last` or `idle_PARTITION.jsonl` whose `run_id` is the snapshot's.
   Another run's observations never stand in. The gate refuses when the sweep counted
   wasteful jobs and neither file holds observations of its run, when those observations
   name another partition, or when the two files hold different observations of the run. It
   also refuses when the snapshot counts confirmed jobs but their observations give no
   expected sample counts. A partition with no confirmed jobs gets a note. When either file
   cannot be looked up or read for a reason other than that it does not exist, the gate does
   not judge the snapshot: `health-gate` names the file and the error, exits non-zero, and
   nothing acts on that sweep.
6. The confirmed share is no more than `max_history_jump` (3.0) times the partition's median over
   its last 20 recorded runs of the same idle rule, once `min_history_runs` (5) such runs
   exist. With fewer runs, including the first runs after a rule change, the check is
   `unchecked`. When both labels are
   listed, the count of each recorded run is taken from its stored observations. Only a store
   that does not exist has no runs: one that cannot be looked up, opened or read refuses.
7. No `MAINT` reservation overlapped the window or ended less than `maint_grace` (60m) before it,
   from `scontrol show reservation`. `refuse_on_maint_reservation = false` turns this check off.
   An answer sgpu cannot read refuses, since it may hide a maintenance window: an empty answer,
   a line that is neither a reservation nor `No reservations in the system`, a reservation
   without `Flags`, or a `MAINT` reservation without a readable `StartTime`.
8. Fewer than `max_disrupted_share` (0.30) of the partition's nodes went down, drained or failed
   during the window, from `sacctmgr show event`. Only events that began inside the window
   count. An answer sgpu cannot read refuses, since it may hide an outage: a record of one of
   the partition's nodes without exactly the four fields `NodeName`, `Start`, `End` and
   `State`, with a `Start` that is not a date, or with a `State` that is empty or not one of
   the `sinfo` node states listed under check 9, with at most one flag character, since
   sacctmgr prints a node's state in that form. An empty answer is a window without events.
   The records of the cluster itself, which name no node, and the records of nodes outside
   the partition are not read.
9. Fewer than `max_unhealthy_nodes_share` (0.20) of the partition's nodes have a problem now: a
   bad state, a state sgpu does not know or a reason in `sinfo`, a bad state flag in
   `scontrol show node`, a boot or slurmd start inside the window, or no usable record in
   `scontrol show node`, since the state of such a node is not known. A usable record has a
   `State` of node states and flags that sgpu knows, joined by `+`, and a `BootTime` and a
   `SlurmdStartTime` that are dates; a record without one of them, or with one sgpu cannot
   read, is not usable. An `scontrol show node` answer with a usable record of none of the
   nodes counts as no answer, and the gate refuses. sgpu knows the node states and flags of
   the `sinfo` and `scontrol` manual pages of Slurm 26.05, in the spellings Slurm prints,
   each in any case and with at most one flag character, such as `*` or `~`, after it. Any
   other word leaves the state of the node unknown:
   - `sinfo`: `ALLOC`, `ALLOCATED`, `BLOCKED`, `BOOT`, `COMP`, `COMPLETING`, `DOWN`, `DRAIN`,
     `DRAINED`, `DRAINING`, `DRNG`, `FAIL`, `FAILG`, `FAILING`, `FUTR`, `FUTURE`, `IDLE`,
     `INVAL`, `MAINT`, `MIX`, `MIXED`, `NO_RESPOND`, `PLANNED`, `PLND`, `POWER_DOWN`,
     `POWERED_DOWN`, `POWERING_DOWN`, `POWERING_UP`, `REBOOT`, `REBOOT_ISSUED`,
     `REBOOT_REQUESTED`, `RESERVED`, `RESV`, `UNK` and `UNKNOWN`, also with `+` after it.
   - `scontrol show node`: `ALLOCATED`, `BLOCKED`, `CLOUD`, `COMPLETING`, `DOWN`, `DRAIN`,
     `DRAINED`, `DRAINING`, `DYNAMIC`, `DYNAMIC_FUTURE`, `DYNAMIC_NORM`, `ERROR`, `EXTERNAL`,
     `FAIL`, `FAILING`, `FUTURE`, `IDLE`, `INVALID_REG`, `MAINT`, `MAINTENANCE`, `MIXED`,
     `NOT_RESPONDING`, `PLANNED`, `POWER_DOWN`, `POWERED_DOWN`, `POWERING_DOWN`,
     `POWERING_UP`, `REBOOT_ISSUED`, `REBOOT_REQUESTED`, `RESERVED` and `UNKNOWN`.
10. `scontrol ping` answered within `max_slurm_latency_s` (10 seconds), and every line of its
    answer reads `Slurmctld(MODE) at HOST is UP`. An empty answer, a line in another form, or a
    controller that is not `UP` refuses, since the state of slurmctld is then unknown.
11. `sdiag` shows an agent queue of at most `max_agent_queue` (1000) and a last main scheduler
    cycle of at most `max_sched_cycle_s` (10 seconds). An `sdiag` that gives no figures is
    unchecked.
12. Fewer than `max_silent_nodes_share` (0.10) of the nodes running GPU jobs returned no GPU
    metric for any job. It refuses when the node list of any GPU job could not be expanded
    (`scontrol show hostnames` failed or timed out), since those nodes cannot be counted.
13. Storage, when `[health] storage_paths` is set: the storage check gives one of its own
    answers within `storage_timeout_s` for each path, exit 0 with no `CRIT` line or exit 1
    with a `WARN` line. Exit 2 refuses; exit 1 is a note unless `storage_refuse_on_warn` is
    true. Any other outcome leaves the path's health unknown and refuses: no answer in time, a
    signal, another exit status, or findings that disagree with the exit status, such as exit
    1 without a `WARN` line when nothing is mounted at the path. The check is
    `[health] storage_script`, by default
    `bin/health/fs_health.sh` of a source checkout; an installed copy has no default, and every
    listed path then counts as critical. A `storage_script` that is not a string, such as
    `false`, is a configuration error and never selects the default. It runs on the host that
    runs the sweep. With `storage_paths` unset this check is unchecked. The script and its
    interface are described under Storage health check in the [deployment guide](../deployment.md).
14. Status page, when `[health.status]` lists components for this partition: none of them is in
    a refusing status or in maintenance that overlaps the window. A page that cannot be read is
    unchecked unless `required = true`; an answer that is not JSON, or has no list of components
    that sgpu can tell apart, counts as one. With `required = true`, every listed component
    must also be on the page with a status sgpu knows, in an entry sgpu can use: a component
    the page does not show, shows without a status or in an unknown status, or shows in an
    entry sgpu cannot use, refuses, because its state is unknown. So do incidents that cannot
    be read. Without it each of these is a note. The parts of an entry that sgpu can read
    still count either way: a refusing status, or a maintenance with a start time that
    overlaps the window, refuses beside a field sgpu cannot read. Maintenance times are read
    in the zone they name, `Z` or an offset such as `-05:00`; a time without a zone, or in
    another form, is a field sgpu cannot read. When several components on the page share a
    name, every one of them counts: any of them in a refusing status refuses, whatever the
    others show, and one without a status or in an unknown status makes the state unknown.

`[health.PARTITION]` overrides any bound for one partition. A sweep, or a round that sweeps,
checks `[health]` and every `[health.PARTITION]` table when it loads its configuration, even
the table of a partition it does not sweep. When one holds a key or value it cannot use, the
run stops after the operator check and before it reads anything else. The bounds above are
the defaults;
the [configuration reference](../configuration.md#sweep-health-gatetoml) describes every key.
`sgpu sweep query health` shows the snapshots with the gate's verdict and reasons.

When it executes, the kill stage cancels nothing in a partition whose snapshot is missing,
cannot be looked up or read, or is not a JSON object (for the last two, the reason recorded
names the file and the error, and its loaded copy never stands in for it), is of another run
or another partition than the observations it acts on,
was never judged, has a `healthy` flag that is not `true` or `false` (in the store, not 0 or
1), was refused, was judged for narrower labels than the stage acts on, or is older than the
window it judged (or `[health] max_evidence_age`). A snapshot is of one run of one partition,
so the stage also cancels nothing when the observations it acts on are of several runs or
partitions, or do not name their `run_id` and `partition`. Nor does it cancel when the
observations hold more jobs confirmed under the labels it acts on than the snapshot counts
(`qualified_jobs`, `gpu_qualified_jobs` or `either_qualified_jobs`, as check 4 reads them),
since the share the gate bounded would then understate them. A sweep counts those jobs in
the observations it writes, so the two agree. `--skip-health-gate` lifts this check with the
gate. Before it reads any field
of a snapshot that says healthy, it checks the snapshot again with the gate's type and count
rules, so
a snapshot edited after it was judged is refused with the gate's reasons, and Slurm is not
asked. `--skip-health-gate` does not lift that check. Then the kill stage judges the snapshot
again, with the checks above and the partition's bounds, for the labels and on the history
figures the gate wrote into it. It cancels nothing when that judgment refuses, or when the
snapshot lacks a field the checks read, which they could otherwise read as zero or none.
Only `measured_ok` and `measure_problem` (which a sweep that measured nothing writes) and
`coverage` (when the sweep counted no wasteful job) may be absent. `sgpu sweep load-actions`
does not store a snapshot whose `healthy` is anything but `true`, `false` or `null`, or that
the gate refuses as malformed (see [The health gate](#the-health-gate)), and it names the
same fields as the gate; it leaves the file unloaded and exits non-zero.
`--skip-health-gate`, given with
`--kill execute` (or with `--execute` on `sgpu sweep kill-jobs`), skips the gate for that
one run. The round says so, and every decision it records starts its `detail` with
`health gate skipped by --skip-health-gate`. Every other check in the next section still
applies, so the snapshot must still say when the sweep ran and which window it judged
(`swept_at` and `window`): step 7 judges node restarts from the start of that window, and
without them nothing is canceled. A snapshot that names a run or a partition must still be of
the run and partition of the observations, and the observations must still be of one run of
one partition. No file or environment variable can skip the gate. Since
sgpu 0.1.0 refuses `--kill execute` and `kill-jobs --execute`, it never skips the gate.
`--skip-health-gate` also lifts the round block (see [Outcomes, scopes and the round
gate](#outcomes-scopes-and-the-round-gate)).

### Outcomes, scopes and the round gate

The gate writes one entry for each of its 14 named checks into the key `checks` of the
snapshot, or 18 when `cpu-wasteful` is a kill label. Each entry has one of four outcomes:

- `pass`: the check ran and found nothing.
- `refused`: the check ran and crossed a bound, or could not tell. It refuses the partition.
- `note`: the check ran and found something worth reading that does not refuse.
- `unchecked`: the check had nothing to judge, for example `storage` with no `storage_paths`.
  It does not refuse, unless the check is in `[health] required_checks`.

A check has the scope `cluster` or `partition`. A check of the cluster scope reads the same
cluster state for every partition: `maint_reservation`, `slurm_control`, `scheduler`,
`storage` and `status_page`. The other nine read the partition: `identity`, `series_ratio`,
`dark_gpus`, `confirmed_share`, `coverage`, `history_jump`, `partition_disruption`,
`nodes_now` and `silent_nodes`. With `cpu-wasteful` as a kill label, four partition checks
are added in `checks`: `cpu_series_ratio` after `series_ratio`, `cpu_confirmed_share` after
`confirmed_share`, `cpu_history_jump` after `history_jump`, and `cpu_silent_nodes` after
`silent_nodes`. `[health] required_checks` accepts all 18 names. A cpu check in that list has
an effect only when `cpu-wasteful` is a kill label, because it does not run with other labels.

`cpu_series_ratio` compares `cpu_measured_jobs` with `cpu_slurm_jobs`, using the GPU check's
limit key. `cpu_silent_nodes` compares `cpu_silent_node_count` with `cpu_nodes_with_jobs`,
also using the GPU check's limit key. `cpu_confirmed_share` compares `cpu_qualified_jobs`
with `cpu_good_jobs + cpu_bad_jobs + cpu_candidates`, using `max_confirmed_share`.
`cpu_history_jump` compares the confirmed share with the median of earlier rounds of the
same partition and `cpu_idle_count`; fewer than `min_history_runs` gives `unchecked`, and the
rule passes when the median is 0, as for `history_jump`.
These checks run only for the cpu kill label. With GPU labels too, each set judges its own
class; with other labels, verdicts are unchanged even when snapshots have cpu keys.

After every partition has its snapshot, the round gate decides once for the whole round. It
refuses the round by two rules:

1. A check of the cluster scope refused in any partition. The round gate gives one reason for
   each distinct message, with the partitions that gave it, such as `... (in kempner,
   kempner_h100)`. So a storage fault seen by one partition holds back every partition.
2. The confirmed share pooled over all partitions is more than `max_history_jump` times the
   median pooled share of the last 20 recorded rounds of the same idle rule, once
   `min_history_runs` such rounds exist. With fewer rounds, including the first rounds after
   a rule change, the check `pooled_share` is `unchecked`. The rule passes when the median
   is 0. This catches a fault that raises the share a little in every partition, so that no
   partition crosses its own bound.

For the cpu class, `cpu_pooled_share` applies the confirmed share and history comparisons
over all partitions. The share comparison comes first. When the share passes and the
snapshots have different `cpu_idle_count` values, the history comparison does not run and the
check is `unchecked`. It runs only when `cpu-wasteful` is a kill label. In a round that acts
only on `cpu-wasteful`, the GPU share checks give the note `the round acts on no GPU class`,
and the round record's `classified_jobs` and `confirmed_jobs` count cpu kind jobs.

The round gate also refuses a round with no snapshot, with snapshots of more than one run, or
with no judged partition. It also refuses a round when the store that holds the round history
cannot be read, and gives that cause as the first reason. It writes its record, with the
reasons, the unchecked checks and the state of each partition, to `idle.round.json` beside the
observations, and the load step stores it in the table `round_health`.

A refused partition blocks the kill stage and the warning mail for that partition. A refused
round blocks both for every partition of the round. With `--kill execute`, the kill stage
records each job it did not cancel as `skipped` with the reason; a dry run records `planned`.
The email stage of a round and the standalone `sgpu sweep email-users` step both hold the
notices: each held notice is recorded as `skipped` with a detail that starts `held by the
health gate:`. The standalone step reads the store named by `--db`, by default the configured
store. It holds every notice when that store is missing or cannot be read, and when it does not
say whether the run was judged. Observations are still recorded, so `sgpu sweep query hist`
shows the jobs. A job recorded as canceled is still notified.

The notices of each class are held in this way, also the `cpu-wasteful` warnings. The four cpu
checks and `cpu_pooled_share` run only when `cpu-wasteful` is a kill label. So when
`cpu-wasteful` only gets warnings, the gate judges the round on the other checks, and a cpu
check never holds a notice.

`[health] required_checks` lists checks that must have run. A listed check of the partition
scope that is `unchecked` refuses that partition. A listed check of the cluster scope that is
`unchecked` refuses the round: the partition that could not run it refuses with a reason that
says it is in `required_checks`, and the round gate gives the same kind of reason when no
partition ran it, as with a snapshot from an earlier release that has no `checks`. So
`round-gate --run` refuses such a run too. A site that depends on the storage and status page
checks lists them there, so that a missing path or page refuses the round instead of being
left unchecked.

To read the verdicts:

- `sgpu sweep query hist --min` has a `health` column for each job: `yes` when its partition
  and its round were judged healthy, `NO` when either was refused, `?` when either was not
  judged. `sgpu sweep query hist` with no run has a `health` column for each run, with `yes`,
  `NO` or `?` for its round decision.
- `sgpu sweep query health --round` lists the round decisions, with the number of partitions
  judged and refused, the unchecked checks and the reasons. `--unhealthy` keeps the refused
  rounds.
- `sgpu sweep query health --checks` lists the stored checks of each partition: name, scope,
  outcome and message. Add `--unhealthy` to keep the refused ones, and `--partition` or a run
  to narrow them.

The step `sgpu sweep round-gate SNAPSHOT... --db STORE --out FILE` decides a round from
snapshot files; without `--db` it reads the configured store. With `--run RUN` and no file it
decides from the snapshots that the store holds for that run, which judges an earlier run
again with the current bounds. Load the record
it writes with `sgpu sweep load-actions FILE --db STORE`, where `FILE` ends with
`.round.json`. The step prints `round-gate: run RUN; healthy` or `unhealthy`, then each
reason and the unchecked names, to standard error.

## The kill stage

For each partition the kill stage goes through these steps in order. A job that fails one is
recorded `skipped` with the reason in `detail`. In sgpu 0.1.0 the stage stops at step 3, the
dry run: `--kill execute` is refused before step 4, so steps 4 to 11 describe the canceling
code that is tested against a faked Slurm and turned on in a later release.

1. Selection. The confirmed jobs for the labels in `[kill] labels` (default `["wasteful"]`;
   `gpu-wasteful` widens the set to jobs whose GPU metrics alone were judged idle).
   `wasteful` and `gpu-wasteful` select only gpu kind jobs; `cpu-wasteful` selects only cpu
   kind jobs and needs `[sweep] cpu_jobs = true`. A gpu kind job is never selected on CPU
   metrics alone. Per-partition `[kill.PARTITION] labels` can only narrow that list.
2. The allowlist. `[kill.never]` excludes users, accounts and partitions; `[kill] never_kill`
   and `SGPU_SWEEP_NEVER_KILL` add names to its users and accounts. `[kill.only]` must name at
   least one partition, account or user: an empty or unset `[kill.only]` permits nothing, and
   every job is recorded `skipped` with that reason. When it names something, a job is permitted
   if it matches any listed name, so the three lists are alternatives and each one you add widens
   what may be canceled.
3. Dry run. `--kill` without a mode, `--kill dry-run` and the default of the kill-stage script
   stop here: permitted jobs are recorded `planned` with outcome `selected`. A dry run does not
   consult the health gate, the cap, Slurm or Prometheus, so `selected` is the most that
   `--kill execute` could cancel, not what it would.
4. The health gate, as above, and then the status page read once more (an answer at most two
   minutes old). A block skips every job of the partition.
5. The cap. When more jobs are permitted than `max_kills` (default 20 per partition;
   `[kill.PARTITION] max_kills` and `SGPU_SWEEP_MAX_KILLS` can set it), the whole partition is
   refused: nothing is canceled, no decision is recorded for it, and the round exits non-zero.
   That many at once usually means the exporters stopped reporting.
6. Revalidation against Slurm with one `squeue --json` call for the partition's permitted jobs.
   If squeue cannot be asked or its answer cannot be read, no job is canceled. An answer cannot
   be read when an entry gives a job id, job array id, element index, heterogeneous job id,
   start time or node count that is neither a JSON integer of 0 or more nor left unset by Slurm
   (null, `set` false, `infinite` true, or a no-value marker), such as `7.9`, `"7"`, `true`,
   `Infinity` or `NaN`, since reading a fraction as a whole number could name another job or
   another run of it. Nor can it be read when such a number has a `set` or `infinite` that is
   not `true` or `false`, such as `"false"`, or a `number` that is not a JSON integer even
   when unset, or when an entry gives a `job_state` that is not a list of state names, such as
   one with a `null` or `""` member. Each job must
   still be listed with the state `RUNNING` and no other state flag, since any flag means it
   is changing state; must not be a component of a heterogeneous job; must name exactly one job,
   either a plain job (array id 0 and no element index) or an element of a job array (the
   array's id and the element's index); and must have the observed user, partition, account
   (when one was recorded), start time, GPU count and node count. A job array id without the
   element's index, an index without an array id, or no array id at all skips the job, because
   the only target left would be the bare array id, and that cancels every element of the array.
   A different start time means the job was requeued or restarted since
   it was observed. The allowlists are then applied again to the job's current partition, account
   and user.
7. Nodes. `sinfo` and `scontrol show node` are read for the partition, and a job running on a
   node with a problem now (a bad state, a Slurm reason, a bad state flag, or a boot or slurmd
   start since the window the sweep judged began) is skipped. That window begins at the
   snapshot's `swept_at` less its `window`, so a restart reported after the snapshot counts as
   one inside the window did when the gate judged it. Every node of the job must be one that
   `sinfo` lists for the partition and `scontrol show node` describes in a usable record, as
   in check 9 of the health gate: a node Slurm says nothing usable about skips the job,
   because its state is not known. Jobs on nodes that the sweep recorded as in trouble or
   silent are skipped too. If node state cannot be read, or `scontrol show node` has a usable
   record of none of the nodes, no job is canceled.
8. Re-measurement. The job is measured again from Prometheus with the `[sweep]` settings of the
   file in use and must still qualify: the same start time, a runtime from that start longer
   than the current runtime floor (the longer of `[sweep] min_elapsed` and the window, so a
   floor raised since the sweep applies), a verdict that is not withheld, idle time longer than
   the stricter of the current `min_idle` and the one recorded, a `wasteful` verdict for one of
   the labels, and on every node of the job the GPU indices `squeue --json` gives now equal to
   the minor numbers of the cards measured, on a node in `[kill] gres_in_minor_order` or one
   whose GPUs the job holds all of (see Which GPUs belong to a job). Without a live
   re-measurement nothing is canceled.
9. Intent and final checks. An `attempted` row naming the exact scancel target is written to
   the round's decision file and forced to disk, so a round that stops from here on still
   leaves a record that a scancel may have been sent. Writing it can take any time, so the
   last checks come after it. Step 7 is repeated first, because it asks Slurm several times:
   `sinfo` and `scontrol show node` are read again and the nodes step 7 checked for the job are
   checked again, so a node that failed, drained or restarted while earlier jobs were measured
   protects its jobs, and a node state that cannot be read then skips the job. Then the status
   page is judged again as in step 4, from an answer at most two minutes old, so a component
   that failed while earlier jobs were measured protects the job too, and a page that cannot be
   read then skips the job when `[health.status] required` is true. Then Slurm is
   asked once more for that job alone and step 6 is repeated, because a requeue can happen
   while the job is measured, the row is written or its nodes are read, and the job must still
   be the run the row names: the same job id, start time and exact scancel target. The job must
   still be on the nodes step 7 checked, with the same `gres_detail` for each of them; any
   change skips it, since the allocation that was checked would not be the one canceled. No
   node check comes between this last answer of squeue and the scancel. Last, since these
   checks take time, the telemetry the re-measurement passed on must still be fresh by the
   rule of
   [What counts as idle](#what-counts-as-idle): the newest sample of each voting GPU metric on
   every GPU, and of each capped metric such as `CPU%` on every node unless the job qualifies as
   `gpu-wasteful`, taken to be a whole scrape interval older than its stamp, must be no older
   than three scrape intervals or five minutes, whichever is longer. Telemetry that went stale
   skips the job, and the reason says when the newest sample may have been scraped and until
   when it was fresh. At the same moment the health snapshot must still be within the age
   bound the round checked when it began (the window it judged, or
   `[health] max_evidence_age`), unless `--stale-ok` or `--skip-health-gate` lifted that bound.
   A snapshot that ages past it while the round runs skips the job, and the reason says when
   the sweep ran. Each later job is then skipped for the same reason before step 8, so it gets no
   re-measurement and no `attempted` row. When one of these checks refuses, or fails with an
   error, no scancel is
   sent and the same attempt is settled: the job is recorded `skipped` with outcome
   `skipped`, the reason in `detail`, and the `attempt` id of the `attempted` row, so the
   decision file and the store both show that nothing was sent. A check that fails with an
   error skips that job with the error as its reason; the round goes on with the others.
10. Cancellation, right after the last check of step 9:

    ```
    scancel --state=RUNNING --partition=PARTITION --user=USER [--account=ACCOUNT] TARGET
    ```

    TARGET is `ARRAYID_INDEX` for an element of a job array, because the bare array id would
    cancel every element, and the job id otherwise; it is never the bare array id of an
    element. When a partition, user or account is not a plain Slurm name, or the array
    identity is incomplete, no command is built and the job is recorded `failed`. A scancel
    that does not answer within its timeout (60 seconds), or that is stopped before it answers,
    may still have reached Slurm, so it goes on to the confirmation rather than counting as not
    run. A scancel is stopped when a signal ends it, when it exits 128 plus a signal's number
    (such as 137 or 143), which a wrapper such as a shell script or a container runtime reports
    when a signal ends the program it runs, or when it exits 124, which timeout(1) reports when
    its time limit ends the program. Only a scancel that exits with another error of its own,
    or cannot be started, is a failure.
11. Confirmation. squeue is asked up to five times, two seconds apart; the job counts as
    canceled only when Slurm shows it `CANCELLED` or no longer lists it. Any other state, such
    as `PENDING` after a requeue, leaves the outcome `attempted`. Only a readable answer can
    show that Slurm no longer lists the job: an empty list of jobs, or `Invalid job id`. An
    answer with an entry that is not an object, names no valid job id or gives a field that
    cannot be read as in step 6, or that gives the job no state, cannot be read, since that
    entry may be the job. It counts as no answer, here and
    in step 6. Here the outcome then stays `attempted`, and `detail` names the entry.

Each decision is recorded in `job_actions` with a `status` and an `outcome`:

| outcome | status | meaning |
|---|---|---|
| `selected` | `planned` | dry run: the job qualified and the allowlist permits it |
| `skipped` | `skipped` | not canceled; `detail` gives the reason. When a final check of step 9 refused, the row carries the `attempt` id of the `attempted` row written before it, and settles that attempt as not sent |
| `confirmed` | `done` | scancel accepted the request, or did not answer in time or was stopped before it answered, and Slurm showed that run of the job (same job id, start time and scancel target) `CANCELLED`, or the job gone; or a later round found `CANCELLED` the job run an earlier scancel with no confirmed outcome named |
| `attempted` | `failed` | scancel was started, or did not answer in time or was stopped before it answered, but Slurm did not show that run of the job canceled, or showed another run under its job id; or the round stopped after the row written before the final checks of step 9, so a scancel may have been sent |
| `attempted` | `skipped` | a later round, or a later row of the same job run in this round, met a job run whose earlier scancel has no confirmed outcome, and sent no other |
| `failed` | `failed` | scancel could not be started or refused, or no safe command could be built |

No round sends another scancel for a job run whose scancel ended `attempted`. The row written
before the final checks of a scancel, and the row of its answer or of the check that refused
it, record its exact target in `target`: `ARRAYID_INDEX` for an element of a job array, the
job id otherwise. A round acts on each job run once: when its observations hold one run more
than once, under the same job id or as an array element's raw id and `ARRAYID_INDEX`, only the
first row that reaches step 9 goes on, and each later row of the run is recorded `skipped`
with the first row's target. Its outcome is `attempted`, naming the earlier scancel, while
that scancel has no confirmed outcome, and `skipped` otherwise, with the first row's status,
outcome and detail in `detail`. These rows carry no `attempt` id and name the first row's
attempt in `repeats`. They stay in the decision file only: they are not loaded into the store,
and the reading of earlier scancels skips them, so they never replace, hide or settle the
first row of the run. Each round reads, from the store and from
the decision files not loaded yet, the job runs (exact target and start time) whose scancel has
no confirmed outcome, and sends none of them another scancel. A run is found by its target, by
each job id it was observed under, and by the job id and target squeue gives the job in this
round, so an element of a job array observed as its raw job id in one round and as
`ARRAYID_INDEX` in another is one run. A `done` row of that run settles every attempt of it,
whichever of those ids it was observed under, and the answer that carries an attempt's own
`attempt` id settles that attempt. The order in which the store and the files are read does not
matter, so a decision file read again after its rows are in the store, as when it was loaded but
could not be renamed, never brings back an attempt that is settled: no round records a second
confirmation of it, so its owner gets no second notice. When Slurm now shows such a run
`CANCELLED`, the round records `done` with outcome `confirmed` and the time of that round, so its
owner is told once. It must be that very run: the start time the earlier scancel recorded and
its exact target (such as `90_3` for an element of a job array) must both match,
and the job must not be a component of a heterogeneous job, since no such component is sent a
scancel. Otherwise it records `skipped` with outcome `attempted`, names the earlier
scancel and what Slurm shows now in `detail`, and prints the job ids; since the store keeps the
latest row of each job run, these rows keep the outcome unknown there. The `done` and `skipped`
rows of such a run record the earlier scancel's target. Check such a job with
`sacct -j JOBID` and cancel it by hand if it must stop. A notice goes out only for `done`, so the
owner of a job whose cancellation is never confirmed is not told that it was canceled. When the
store or a decision file cannot be looked up or read, or the decision files under `actions/`
cannot be listed, `--kill execute` cancels nothing that round, since one of those scancels may
already have canceled a job. Only a store or a directory that does not exist holds none: any
other error in looking one up, such as `EACCES` or `EIO`, counts as one that cannot be read.
A store whose `job_actions` table lacks a column
these scancels are read from (`jobid`, `start_s`, `action`, `status`, `decided_at`, `target` or
`outcome`) counts as one that cannot be read. A store written by an earlier sgpu can lack
`start_s` or `outcome` until `load-jobs` or `load-actions` next writes to it, which adds them.
No store, or a store without a `job_actions` table, holds no earlier scancel.

The store keeps one row per job run and action, and for a notice one per kind of notice, and a
later decision replaces it, with three exceptions: a `done` row is never overwritten by one
that is not `done`; a cancellation's `done` row of a job run whose start time is known is
overwritten only by an earlier one, so a cancellation confirmed twice keeps its first
confirmation and its owner is told once; and a row whose scancel or notice may have taken
effect (outcome `attempted`,
`sending` or `unknown`) is overwritten only by a `done` row or by the answer of the same
attempt, which carries the same `attempt` id; a dry-run selection or a skip never clears it,
even one decided in the same second. A row never gives way to an older one that is neither, so
loading record files out of
order, or again, cannot undo a later record. A job run is the job id with the
start time Slurm reports for it: a requeued job starts again under its id, and Slurm reuses ids
once its counter wraps, so neither inherits the rows of an earlier run. The decision files
under `actions/` in the output directory are the append-only record of every round: each round
and partition gets a new file, and every row is written to disk as soon as it is decided. The
new file's name, and every directory made for it, is forced to disk with its first row, before
any scancel or notice that the file records. When that fails, the directories made for it are
removed again, nothing that the file would have recorded is canceled or mailed, and the round
exits non-zero. `sgpu sweep run` makes the output
directory, `actions/` and `notices/` before it starts and forces the name of each one it makes
to disk; when it cannot, it does nothing else and exits 1. A
round that stops part way, or whose loading fails, leaves its file unloaded, and the next
round that acts loads it before it decides anything. When that load fails too, the round
neither cancels nor mails: the store cannot say what the unloaded files decided or sent. It
still sweeps, exits non-zero and names the files with the `sgpu sweep load-actions` command
that loads them. When `actions/` cannot be listed, the round neither cancels nor mails
either, since it may hold such files; it names the directory and exits non-zero. A round
with a `failed`
decision exits non-zero. `sgpu sweep query actions` shows status and detail; the outcome column
can be read with the read-only SQL query:

```bash
sgpu sweep query sql "SELECT jobid, status, outcome, detail FROM job_actions WHERE action = 'kill' ORDER BY decided_at DESC LIMIT 20"
```

### A job with no GPU

For a cpu kind job, the checks start with `[kill.only]` and `[kill.never]`, then a warning
of class `cpu-wasteful` for the same job and start time, older than `[kill] cpu_grace`.
Without it the job is skipped with `no warning sent` or `warned less than GRACE ago`, where
`GRACE` is the duration, for example `warned less than 24h ago`. A requeued job needs a new
warning. Only a notice the email stage sent counts, not a test or dry run. A job with no
warning costs no question to Slurm. If the store's notice history cannot be read, every cpu
kind job of the round is refused with a reason naming the error. `cpu_grace` is a duration
above 0, defaults to `"24h"`, can be set in `[kill.PARTITION]`, and has no effect on gpu kind
jobs; see the [configuration reference](../configuration.md).

Next the job must still hold no GPU, the same number of CPUs and the same number of nodes.
Each node must have a node record and no GPU, checked with one `scontrol` call for each job.
A job on a GPU node is refused with
`the job runs on GPU node NAME; a CPU job on a GPU node is not canceled`.
A new measurement on the host readings must give a wasteful CPU verdict, idle time longer
than `min_idle`, busy cores of the whole job below 0.5, and an idle CPU count of at least
`cpu_idle_count`.

There is no second source for the CPU time: `sstat` does not answer for another user's jobs.
A job that passes every check stays a planned decision with the detail
`no second source for the CPU time`. It is not canceled in any mode. The notify stage sends no
notice about that decision: the owner already has the `cpu-wasteful` warning.

## Notices

The notify stage writes one notice per user and class, covering that user's jobs in that class,
and records one row per job. A notice about a canceled job is recorded as `killed`, whatever
`[mail] notify` says, so the cancellation notice has a row of its own beside an earlier warning
or dry-run notice of the job, and neither record can hide the other.

| mode | what happens | recorded as |
|---|---|---|
| `--email`, `--email dry-run` | composed and filed as `.eml` under `notices/`; nothing is sent | `planned` |
| `--email test` | sent, every notice to `[mail] test_email` and nobody else; no Bcc copy | `planned`, so the user is still owed the notice |
| `--email execute` | sent to the users, with a Bcc to `[mail] copy_email` when set | `done`, or `failed`; see below for `sending` and `unknown` |

`--email test` is refused while `test_email` is unset, and `--email execute` is refused while it
is set. Both refusals come before the round does anything.

Under `--email execute`, each job of a notice is recorded `failed` with outcome `sending` just
before the notice is handed to the transport, and the transport's answer replaces that row. A
round that stops in between leaves the `sending` row, because the notice may have gone out. An
answer that leaves delivery open is recorded `failed` with outcome `unknown`. For sendmail, that
is a run past its timeout, a run that a signal ends, an exit status of 128 plus a signal's
number (such as 137 or 143), which a wrapper such as a shell script reports when a signal ends
the program it runs, an exit status of 124, which timeout(1) reports when its time limit ends
the program, or an exit status of 75 (EX_TEMPFAIL), which sendmail returns for a message it
could not send at once but queued. For Graph, it is a request that was never answered, a
connection that failed while the notice was submitted, an answer still arriving 60 seconds
after the request began, an answer of HTTP 500 or more (such as 504), a success other than 202,
or an answer that cannot be read. Both count as sent:
the notice is not mailed again unless `--resend` asks for it, and the round exits non-zero so
that somebody looks. This holds for a cancellation notice after a delivered warning too, since
each kind of notice keeps its own row. Graph's 202 means that it accepted the notice, so the
notice is `done` even when the rest of that answer cannot be read. A sendmail send is recorded
`failed` with no outcome, which does not count as sent, only when the program could not be
started or exits with any other status than 0. A Graph send is recorded `failed` with no
outcome only when Graph refuses it with an answer below 500 (such as 400, 403 or 429), when no
token could be had, or when the request never left: the name did not resolve, the connection
was refused or had no route, or the certificate could not be verified. Each request to
Microsoft 365, the token request included, ends within 60 seconds as a whole: connecting,
sending, and reading the answer's headers and body. Only the lookup of the host name is
outside that limit. Of an error answer's body, at
most 64 KiB is read.

What a notice is about is `[mail] notify` or `--notify`: `decided` (the default: a kill decision,
planned or done), `killed` (Slurm confirmed the job canceled), or one of the warnings `wasteful`,
`gpu-wasteful` and `cpu-wasteful` (the sweep confirmed the job, whether or not anything was
decided). `[mail] notify` also takes a list, such as
`["wasteful", "gpu-wasteful", "cpu-wasteful"]`; `cpu-wasteful` needs `[sweep] cpu_jobs = true`. Since
this release cancels no job and records no new cancellation, a `killed` notice is only about a
confirmed cancellation already in the store, such as one loaded with `sgpu sweep load-actions`
from earlier history. An `--email` round without `--kill` selects such a record within
`[mail] since` or `--run` whatever `--notify` says, and `--email execute` can mail its owner.
The `${OUTCOME}` sentence of the template says which, so a user is never told a job was canceled
when it was only selected or measured. In every kind of round, a user's canceled jobs and the
rest go in two separate notices. The one about the canceled jobs is written and recorded as
`killed`; when the round is about something else, its copy under `notices/` has `+killed` after
the user name. Templates and their placeholders are described in the
[configuration reference](../configuration.md#notice-templates).

The `cpu-wasteful` notice has the subject `[sgpu sweep] N idle CPU job(s) of yours`, using
`job` for one and `jobs` for more, and a job table with idle CPUs and allocated CPUs. A job
gets one notice in a round, for its first class in the order `wasteful`, `gpu-wasteful`,
`cpu-wasteful`; a user with jobs in two classes gets one message for each class. A class
with a warning and no kill label gets its warnings in a round with `--email` and without
`--kill`; with the kill stage, notices cover that stage's decisions, except the planned
decision about a cpu kind job, which gets no notice. A job is never told with the text of the
other job kind: a gpu kind job gets no notice in a round whose one source is `cpu-wasteful`, and
a cpu kind job gets none in a round whose source is `wasteful` or `gpu-wasteful`. A refused
partition or round holds the notices of each class (see
[Outcomes, scopes and the round gate](#outcomes-scopes-and-the-round-gate)).

A notice shows `N of M idle` in the GPUs cell of a job that uses part of its GPUs.

Who may be written to:

- `[mail.only]` empty or unset restricts nothing: everybody with an address may be written to.
  When it names partitions, accounts or users, only matching jobs are notified.
- `[mail.never]`, and names in `SGPU_SWEEP_NEVER_MAIL`, are never written to.
- An excluded job is recorded `skipped`, naming the table. A user with no address is recorded
  `skipped` too, and added to the `[mail] unknown_recipients` file when one is set.
  `sgpu sweep recipients check` lists them.

Nobody is told twice about the same thing:

- A notice is about a job when it was about the same run of it. A notice to the same user
  about another run of the job id is about this job only when Slurm's accounting
  (`sacct -D -X -j JOBID -o Start,Restarts`) places that run in this job's lineage: going back
  from this run, each earlier run's `Restarts` is one less than the next, down to the run
  with `Restarts` 0. A job requeued after a preemption or after a node failure is therefore
  not told twice, however long it waited. A job whose id was used before by somebody else, or
  whose count starts again at 0 or skips a value, is a new job and is told. When sacct cannot
  answer, the job is told, and the notice record says why. When a start time is not known,
  the user alone decides.
- An element of a job array goes by two ids: squeue shows `ARRAYID_INDEX`, and Slurm also gives
  it a raw job id of its own. The sweep records both (`jobid` and `jobid_raw`), and a notice
  about the element under either id covers it under the other, for the same run: its owner is
  told once, whichever id each round observed it under. When a round saw the element under one
  id only, the other comes from any stored observation or action of the same job that names
  both, from whatever round. Another element of the same array is
  another job and is told. The `emailed` column of `sgpu sweep query latest --actions` and
  `sgpu sweep query hist RUN --actions` shows such a notice under either id too.
- An `--email` round without `--kill` looks for decisions with no notice recorded, within
  `[mail] since` (24 hours by default) or in the run named by `--run`, and skips the jobs that
  already have a sent notice. Any sent notice excludes a later warning. A sent `decided` or
  `killed` notice excludes every later notice about the job, with one exception: a notice
  sent before the job was canceled does not use up the notice that it was canceled. A sent
  warning never uses it up either.
- `--resend` turns that record off. It needs `--run` on the command line, so it can only re-send
  a named run.
- `sgpu sweep email-users` refuses to send a batch whose records file already shows a sent or
  failed message; group the decisions again for a new batch. It looks while holding the round
  lock and keeps the lock until its own records are written, so two senders cannot both send
  one batch. A records file of the batch that cannot be read in full, such as one whose last
  line a crash cut short, refuses the send too and is named: the lost line may record a send.
  So does a records directory that cannot be listed, since it may hold such a file.
- `sgpu sweep group-users` stops with status 1 and groups nothing when a decision file it is
  given cannot be looked up for a reason other than that it does not exist: skipping the file
  would drop the notices it owes.
- When `--email` runs in the same invocation as `--kill`, it notifies about that round's own
  decisions. It skips a job that already has a sent notice unless that round canceled it, so a
  repeating dry round tells each owner once. When the store cannot be looked up or read, it
  notifies only the jobs canceled in that round. When the kill stage cannot look up or read
  the decision file it just wrote, as after its load failed, the round sends no notice at all,
  names the file and exits non-zero, since the owners of jobs it canceled could not be told.
  Those notices stay owed: once the file is loaded, a round with `--email` and without
  `--kill` sends them.

## Arming, operators and locks

Only a word on the command line arms a stage: `--kill execute`, `--email test` and
`--email execute` for `sgpu sweep run`, `--execute` for `sgpu sweep kill-jobs`, and `--test` or
`--execute` for `sgpu sweep email-users`. No configuration key and no environment variable arms
anything, and every mode word defaults to a dry run. There is no `--kill test`: a cancellation
cannot be rehearsed for real, so the kill stage restrains by refusing instead (the allowlist, the
gate, the cap).

sgpu 0.1.0 refuses `--kill execute` and `kill-jobs --execute`, with exit status 2 and before the
operator check or any Slurm command. One constant in the code, `CANCELS_JOBS` in
`sgpu/sweep/kill_jobs.py`, decides whether the kill stage may cancel at all. It is off in this
release, and no configuration key, environment variable or flag turns it on.

The commands that write or act are operator-only: `run`, `sweep`, `load-jobs`, `health-gate`,
`kill-jobs`, `load-actions`, `group-users`, `email-users` and `recipients build`. They run for
root, for an account whose Slurm `AdminLevel` (from `sacctmgr show user`) is `Operator` or
`Administrator`, and for an account listed in `[operator] users` or in a group listed in
`[operator] groups`. Slurm is asked first; `[operator]` is read from the configuration file the
command uses, including one named with `--config`. The check uses the account the process runs
as, never `$USER`. A `sacctmgr` that cannot answer counts as no, and the refusal says the check
could not run. A refused command exits with status 77. `query`, `config`, `preflight`,
`recipients check` and every `--help` are open to everybody, and `sgpu sweep preflight` reports
whether you are an operator.

One round at a time: every `sgpu sweep run` that records anything holds the lock file
`.sgpu-sweep.lock` in the output directory (`[paths] base`) while it runs, and so do
`kill-jobs --execute` and `email-users --test` or `--execute`. A stand-alone `load-actions`
holds it while it reads and renames record files, so it never takes a file that a round or a
send is still writing, and is refused with exit status 2 while another round or send holds it;
inside `sgpu sweep run` the round loads its files under its own lock. A stand-alone
`sgpu sweep sweep` that writes holds the same lock in its own output directory (`--out` or
`[sweep] out_dir`), from before it measures until its last write, and is refused with exit
status 2 while another
sweep or round holds it; `--dry-run` and `--no-write` take no lock. Inside `sgpu sweep run` the
sweep step runs under the round's lock and does not take it again. Before it takes the lock, a
round makes a missing output directory and forces its name to disk; when that fails, the round
stops before it sends, cancels or records anything. A second round against the same
directory is refused, naming the host, process and start time of the holder. A lock left by a
process that no longer runs on the same host is taken over, by one round only; a lock held
from another host has to be removed by hand once you are sure no round is running there. A
round stopped by SIGTERM, for example at a Slurm time limit, unwinds, releases its lock and
exits with status 143; what it decided or sent before that is already in its record files.

## Acting on a stored run

`--run`, or `[kill] run` and `[mail] run` in a stage file (or `SGPU_SWEEP_RUN`), makes the kill
and notify stages work from observations already in the store instead of a fresh sweep. A run is
named by its run id, by an index from `sgpu sweep query hist` (1 is the newest), by a range such
as `2-5`, by a date prefix, or as `latest`; several are separated by commas. The kill-stage files
of both example profiles set `run = "latest"`.

- The kill stage acts on one run per partition, the newest of those named, because a health
  snapshot belongs to one run and partition.
- `--run` cannot be combined with `--sweep`, and a `run` from a file is ignored, with a note,
  when the round sweeps.
- A stored run still answers to the age bound: the kill stage refuses a run older than the window
  it judged (or `[health] max_evidence_age`). `--stale-ok` lifts that bound only, and needs both
  `--kill` and `--run`.
- The store keeps each snapshot whole, so the kill stage judges a stored run again on the same
  evidence as the snapshot file. A snapshot stored before the store kept it whole has only its
  verdict, the labels it was judged for and the nodes the sweep found in trouble or silent,
  so `--kill execute` cancels nothing on it.
- For the notify stage, the store keeps one decision per job run and action, so `--run` with an
  older run id selects the decisions that still point at that run. `latest` is the reliable
  value. With `--notify wasteful` or `gpu-wasteful`, the observations are read instead, which
  keep a row per run.

## A safe rollout

1. Configure. Start from one of the [example profiles](../configuration.md#the-example-profiles)
   and replace its values as described in
   [Supplying another cluster's values](../configuration.md#supplying-another-clusters-values).
   Leave `[kill.only]` empty for now: it permits nothing.
2. Check the host and the files: `sgpu sweep preflight`, then `sgpu sweep config` with
   `SGPU_SWEEP_CONFIG` pointing at each sweep file in turn.
3. Rehearse: `sgpu sweep run`, or `sgpu sweep run --sweep PARTITION --no-write`. Read the
   verdicts and the health gate's refusals, and check a few confirmed jobs by hand with
   `sgpu scope JOBID --verify`.
4. Record: run `sgpu sweep run --sweep` on a schedule (see the
   [deployment guide](../deployment.md#sweep-rounds)) and watch `sgpu sweep query health` and
   `sgpu sweep query offenders` for some days, until the history check has runs to compare.
   If you turn on `cpu_jobs`, first run `sgpu sweep run --sweep` without `--kill` or `--email`
   and count the confirmed jobs with `sgpu sweep query latest --class cpu-wasteful --csv`
   over several rounds and times of day. Then send warnings only, without `--kill`.
5. Decide without acting: name a narrow `[kill.only]`, such as one account you control, and run
   `sgpu sweep run --config sweep-enforce.toml --kill`. Read `sgpu sweep query actions`: the
   `selected` rows are candidates, not cancellations.
6. Rehearse the notices: `--email` without a mode, then `--email test` with `test_email` set, and
   read the `.eml` files under `notices/`.
7. Stop here with sgpu 0.1.0. It does not cancel jobs, and `--kill execute` is refused. Keep the
   dry kill stage and the notices running: the `selected` rows are the jobs a release that
   cancels would act on, after its own checks. Canceling is tested against a faked Slurm only,
   and a later release turns it on after a live test.

On the Kempner AI cluster, the example profile's `[kill.only]` names only the account
`kempner_dev`, so the dry kill stage decides for that account alone, and the profile sends
warnings (`notify = "wasteful"`) about the latest run to users of the listed partitions.

## Reading the store back

### Filling start times

Slurm reuses job IDs when its counter wraps. Older stored rows without a start time
cannot distinguish those jobs. Ask accounting for the missing starts with
`sgpu sweep fill-starts --db PATH`. This dry run prints counts and changes nothing.
Add `--write` to apply the fills in one transaction.

The counts show observations and actions needing starts, filled rows, unresolved rows,
action key collisions, job IDs asked about, and IDs unknown to accounting. A collision
keeps the row that loading actions would keep. Unresolved rows stay unchanged; at most
20 unresolved IDs are listed. Observations need exactly one accounting run bracketing
their observation time. Actions use the latest start at or before their decision time.

### Store queries

`sgpu sweep query QUESTION` reads the store read-only. The questions are `offenders`, `latest`,
`job`, `users`, `partitions`, `hist`, `actions`, `pending-notices`, `health` and `sql`. A bare
word narrows by partition, user or account, and the other selectors (`--run`, `--job`,
`--since`, ...) compose in any order:

```
sgpu sweep query offenders --since 24h
sgpu sweep query actions kempner_h100 --run latest --by-user
sgpu sweep query hist 2-5
sgpu sweep query health --unhealthy
```

`sgpu sweep query job` shows the idle GPUs as `N/M` with the rule and the GPU names,
and the tables `latest`, `offenders` and `hist RUN` show the column `idle_gpus` as `N/M`
with `--full` and in `--csv`. `sgpu sweep query health` shows the rule of each run in
`--csv`, and in its table when a shown run used `any`.

`latest`, `hist RUN`, `offenders` and `job` show `class`, the first confirmed class in the
order `wasteful`, `gpu-wasteful`, `cpu-wasteful`, or an empty cell if none is confirmed.
`--csv` includes it; `--min`, `--metric`, `--actions` and `--pending` do not. On `offenders`,
`latest`, `users` and `partitions`, `--class LIST` keeps or counts observations of the listed
classes, separated by commas. `--class gpu-wasteful` excludes an observation also confirmed
as `wasteful`; `--class wasteful,gpu-wasteful` matches both. An unknown word is refused with
exit status 2 and a message naming the valid words. Without `--class`, `offenders` and
`users` still count only `wasteful`, so cpu kind jobs need `--class cpu-wasteful`.
For `partitions`, the filter changes only `confirmed`. `partitions --classes` instead shows
one row per partition with `swept_at` for its newest round in scope and counts in `cpu-good`,
`cpu-bad`, `cpu-wasteful`, `gpu-good`, `gpu-bad`, `gpu-wasteful`, `good`, `bad` and `wasteful`.
A `-` means the round did not record the count; `--classes` is refused with `--class`, `--job`,
`--user` or `--jobids`. A cpu kind row shows idle and allocated CPUs as `N/M CPUs` in
`idle_gpus`, in `job` and in `latest`, `offenders` and `hist RUN` with `--full` or `--csv`.

```
sgpu sweep query offenders --class cpu-wasteful --since 24h
```

For `offenders`, `users`, `partitions`, `actions` and `health`, `-S`/`--starttime` (also
`--since`) and `-E`/`--endtime` bound a window. Each takes an age, a whole number with `s`,
`m`, `h` or `d` (`24h`, `7d`), or a UTC date or instant (`2026-11-01` or
`2026-11-01T09:00:00Z`). An end date includes that whole day, and an end instant is the first
moment left out. `-S` alone runs until now. The bounds are UTC, while tables show local time,
so a job seen late in the evening west of UTC can fall on the next UTC day. Anything else, such
as `2w` or `1h30m`, is refused rather than compared with the stored times as text.
`recipients check` and the `[mail] since` of a round take the same forms as `--since`.

`--jobids` prints the job IDs alone, one per line and each once, for `offenders`, `latest`,
`hist` with a run, `users`, `partitions` and `actions`. No row limit applies unless `--limit` is
given. Pass the list on to `sgpu scope` for the GPU metrics of those jobs:

```
sgpu sweep query offenders alice -S 2026-11-12 -E 2026-11-12 --min-strikes 1 --jobids | xargs -r sgpu scope --category wasteful
```

Use `xargs -r`: with an empty list it runs nothing, where `sgpu scope` with no job ID reports
your own running jobs.

Slurm reuses a job ID once its counter wraps, so the queries tell jobs apart by job ID and
start time. When the rows of `offenders`, `latest`, `hist RUN`, `job` or `actions` hold two
jobs with one ID, the table shows the newest, and a note on stderr names the others, each with
the command that shows it:

```text
note: job ID 123 also names 1 older job (started 2026-03-04 10:00 EST); see it with
  sgpu sweep query job 123 --start 2026-03-04T15:00:00Z
```

`job --start WHEN` and `actions --job ID --start WHEN` take the newest job of that ID that
started at or before WHEN: `0` for a job whose start is unknown, a UTC instant, or a date for
its whole day. When no job matches, the command exits with status 2 and lists the values that
do. `--start` picks a job, not a window; the window is `-S`. `users` and `partitions` count
the jobs of a reused ID separately. Each run of a requeued job has its own start, so the earlier
runs show as older jobs, as they are judged on their own. Rows stored before start times were
recorded count as start unknown until `sgpu sweep fill-starts` fills them.

A `--run` selection, or the runs named to `hist`, that matches no run in the store is refused
with exit status 2 rather than answered for every run. A selection that matches some runs
answers for those and names the others on stderr.

`pending-notices` asks sacct, as a round does, whether an earlier notice about another run of a
job was about the same job.

Tables show times in this machine's zone, or the one `[query] timezone` or `--timezone` names.
Run ids and `--csv` output stay in UTC, which is how the store keeps them, so anything a table
prints can be pasted back into `--run`. When the store does not answer within
`SGPU_QUERY_TIMEOUT` seconds, queries fall back to the replicas in `[paths] db_replicas`.
