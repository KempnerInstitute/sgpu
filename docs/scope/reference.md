# sgpu scope reference

Every command, flag and column. [user.md](user.md) covers day-to-day use; this is the full
reference.

- [Command shape](#command-shape), [Columns](#columns), [The report block](#the-report-block)
- [Narrowing to a node or a card](#narrowing-to-a-node-or-a-card), [Thresholds](#thresholds),
  [Display config](#display-config)
- [Running jobs](#running-jobs), [Time series](#time-series), [Plotting](#plotting)

How each number is measured is in [metrics.md](metrics.md), and setting up a site in
[admin.md](admin.md). Every configuration key is in the
[configuration reference](../configuration.md#scopetoml).

## Command shape

One axis per level, so every option composes with every selection:

```
sgpu scope [MODE] [which jobs] [granularity] [columns] [when] [output]
```

Flags and job IDs may be given in any order.

### Which jobs

| word | meaning |
|---|---|
| `running` | jobs running now, from `squeue` (the default) |
| `finished` | finished jobs, from `sacct`; the default window is the last day |
| `JOBID ...` | specific jobs, running or finished (`-j JOBID` also works) |

For finished jobs: `-D N` is the last N days, `-N N` the most recent N jobs, and `-S`/`-E` an
explicit window. Any of these, or `-t`, without a mode word means `finished`. The N of `-D` and
`-N` is a whole number, 1 or more; `sgpu scope`, `sgpu view` and `sgpu report` refuse 0 or a
negative N before they select any job.

A job ID can name more than one job: Slurm reuses IDs once its counter wraps, and each run of a
requeued job is a record of its own. A named job ID reports the newest of them, and a note on
standard error names the others and how to see each one:

```text
note: job ID 123 also names 1 older job (started 2026-03-04 10:00 EST); see it with
  sgpu scope 123 --start 2026-03-04T15:00:00Z
```

`--start WHEN` picks the newest job of the ID that started at or before WHEN, a UTC instant or a
date (its whole UTC day). It takes exactly one job ID and is refused under `running`. A window
from `-D` or `-S`/`-E` reports the jobs that ran in it, whatever ran later under the same ID.

The header states what was selected, and the window actually scanned, since `last 1 day` does
not say which day and a `-D` window moves with the clock:

```
  User:      alice
  Account:   (all accounts)
  Partition: (all partitions)
  Select:    last 1 day, completed
  Window:    2026-07-30 11:25 .. 2026-07-31 11:25
  Source:    CPU% MEM% GPU% GMEM_GB GMEM_TOTAL_GB <- jobstats;  SM_ACT% TENSOR% DRAM% POWER_W <- dcgm
  Sampled:   GPU metrics averaged over each job's whole runtime
```

The user, account and partition lines are always printed, and say so when the axis was not
narrowed: a report spanning every account otherwise looks exactly like one narrowed to yours.
Pass `-A` or `-p` and the line names the filter instead. `Source` says which source served each
column, and `Sampled` what interval the GPU values cover.

An explicit job ID selection bypasses those filters, so its header reports rather than restates:
the account and partition come from the jobs' records, and jobs spanning two accounts name both:

```
  User:      alice
  Account:   kempner_demo_lab
  Partition: kempner_h100
  Select:    1 job ID(s)
```

If the scheduler returned no record, those two lines are left out rather than guessed.

`-N` walks back a day at a time until it has enough jobs, so it stays fast on a busy partition;
the `Window` line reports how far back it went. For an explicit `-S`/`-E` the `Select` line
already is the window, so it is not repeated.

A finished-job selection has no cap on how many jobs it returns. From 5,000 jobs, `sgpu scope`
notes on standard error that the selection is broad and names the narrowings you are not using,
then proceeds: a cap would silently answer a different question. Records are fetched from `sacct`
in batches of 200 and all of them stay in memory until the run ends.

A running-job selection has a limit. When `squeue` returns more jobs than
`[defaults] max_running_jobs` (default 2000), counted after the `--min-elapsed` floor,
`sgpu scope` refuses the report, a summary and a time series alike, and names the limit instead
of querying Prometheus for every job. Narrow the selection with `-p`, `-u`, `-A` or a longer
`--min-elapsed`, or raise `max_running_jobs` in the `[defaults]` table of `scope.toml` (see the
[configuration reference](../configuration.md#defaults)). The limit guards against a mistyped
selection; it is not a cost policy.

### Filters

`-p` partition, `-u` user, `-a` every user instead of you, `-A` account, `-t` how the job ended
(finished only), and `--min-elapsed`, a runtime floor. `-a` and `-u` are refused together. The
floor defaults to `[defaults] min_elapsed` (`30m`), or
`[defaults] running_min_elapsed` for running jobs when that is set; `0s` disables it, and named
job IDs are exempt. A job still loading data reads as idle, which is why the floor exists.

`-p`, `-u`, `-a` and `-A` apply to both modes, and each is passed to Slurm rather than applied
afterwards. An explicit job ID applies none of them: the IDs are the selection, `sgpu scope` says
on standard error which flags it is ignoring, and the header names the jobs' own account and
partition instead of a filter that never ran.

`finished` means finished: completed jobs only by default, never running ones, since a running
job has no final numbers and mixing it in distorts every figure. `-t` selects other endings:

| `-t` | Slurm states |
|---|---|
| `completed` (default) | `COMPLETED` |
| `failed` | `FAILED`, `OUT_OF_MEMORY`, `NODE_FAIL`, `BOOT_FAIL` |
| `timeout` | `TIMEOUT`, `DEADLINE` |
| `canceled` | `CANCELLED`, `PREEMPTED`, `REVOKED` |
| `all` | every state above |

Separate several with commas (`-t failed,timeout`). `cancelled`, Slurm's spelling, is accepted
as another name for `canceled`. The groups are separate because they are different problems: a
timeout means the time limit or the request was wrong, a cancellation is a person, a failure is
the job. A named job ID is never filtered this way, so `sgpu scope JOBID` still reports a job
that is running right now.

### Granularity and columns

| option | effect |
|---|---|
| `--per-job` | one row per job (the default) |
| `--per-node` | one row per node, GPU figures pooled across its cards |
| `--per-gpu` | one row per GPU, with node name and GPU number |
| `--verify [WINDOW]` | check one job before acting on it: whether it is idle and wasteful, and since when, over the last WINDOW, else the last `[defaults] verdict_window` (`180m` unless set); see [below](#before-you-act---verify) |
| `--full` | with `--verify`: every voting metric in full, with a timeline and an idle split each, plus the ladder |
| `--ts [WINDOW]` | the per-scrape time series as CSV, over the last WINDOW, else the whole run |
| `--stats [node or job]` | with `--ts`: summarize it as min/mean/max/last per GPU and metric, or pooled per node or across the job |
| `--eff [all]` | with `--ts`: sort jobs into efficiency categories, worst first; `all` lists the `good` jobs too. A `--ts` without a window covers `[defaults] verdict_window` here, not the whole run |
| `--category LIST` | only jobs graded in these categories: `wasteful`, `inefficient`, `needs-improvement`, `average`, `good`, `no-data`, or `bad` for wasteful and inefficient; filters the per-job table and `--ts --eff`; see [Triage](#triage---eff) |
| `--plot-ts [WINDOW]` | that series charted: one panel per metric, one column per GPU |
| `--plot-ts-overlay [WINDOW]` | overlaid: one panel per GPU, a shared axis, one row per node |
| `--group` | one pooled row per group instead of the per-job rows; see [The report block](#the-report-block) |
| `--cpu`, `--gpu` | narrow the columns to one resource |
| `--all-metrics` | the full metric catalog of the chosen sources |
| `--gpu-source SOURCE` | where the GPU numbers come from: `jobstats`, `dcgm` or `nvml`, comma-separated for an order |
| `--no-jobstats` | read `CPU%`, `MEM%`, `GPU%` and `GMEM%` from Prometheus even for finished jobs |
| `--no-dcgm` | finished or named jobs: drop the columns Prometheus serves and query nothing; see [Wide selections](#wide-selections) |
| `--no-store` | measure online, never from the finished-job archive |
| `--requery-empty` | ask Prometheus again about runs the archive recorded as having no samples |
| `--show LIST` | extra identity columns; see [Identity columns](#identity-columns) |
| `--runtime-avg` | running jobs: average over the job's runtime (the default, said explicitly) |
| `--instant` | running jobs: the newest scrape instead, one query per metric for the whole selection |
| `--max-time DURATION` | finished or named jobs: stop after DURATION and show the jobs measured by then; see [Wide selections](#wide-selections) |
| `--csv` | machine-readable CSV output |
| `--json` | one JSON document, schema `sgpu.scope/1`, instead of the table; see [JSON document](#json-document) |

Output: `--csv`, `--json`, `-n`/`--noheader`, `--step` (with `--ts`), `--timeout`, `--workers`,
`--no-color`, `--no-plot`, `--explain` and `-c`.

`--step SECONDS` is the sample step of a series, a whole number, 0 or more. Left out or 0, it is
the scrape interval, widened on a long job to stay under Prometheus' point cap. A negative step
is refused before any job is selected. `sgpu report --step` takes the same values.

`--nodename NODE` (or `--node`) and `--gpuid N,N` narrow every view to one node or to specific
cards; see [Narrowing](#narrowing-to-a-node-or-a-card).

### Help

`-h` gives a one-line summary per flag; `--help-all` adds the full text. Under a mode the flags
are grouped by the question they answer (which jobs, granularity, columns, when, output), and the
usage line names those groups.

`-h` also hides what the flags you have already typed rule out, and the footer names every flag
it hid:

```console
$ sgpu scope -j 76441613 --per-gpu -h
...
  hiding 22 option(s) these flags rule out: --account, --all-users, --days,
  --eff, --endtime, --explain, --full, --group, --lastn, --min-elapsed,
  --partition, --per-job, --per-node, --plot-ts, --plot-ts-overlay,
  --starttime, --state, --stats, --step, --ts, --user, --verify.

Pass --help-all for the full list.
```

The rule is mechanical: a flag is hidden exactly when this command would reject it or silently
ignore it. A job ID is the whole selection, so no window or filter can narrow it further, and one
granularity rules out the others. Without a mode word the past-window flags stay listed, because
typing one makes the report `finished`. `--verify` is listed only once a job ID is named, and
not under `running`, because it checks only the jobs you name. A flag the command accepts but
would leave unused, such as `--step` without a series or `--group` with job IDs, is hidden too,
and the run says on standard error that it is ignoring it.

## JSON document

`--json` writes one document on stdout instead of the table:

```bash
sgpu scope JOBID --json
sgpu scope JOBID --ts 1h --stats job --json
sgpu scope JOBID --verify --json
```

The document keys appear in this order:

| key | content |
|---|---|
| `schema` | `"sgpu.scope/1"` |
| `command` | command arguments as a list |
| `selection` | selection header fields; an empty object for stats and verification |
| `level` | `job`, `gpu`, `node`, `stats` or `verify` |
| `columns` | objects with `name`, `unit` and `description` |
| `rows` | table or statistics rows; empty for verification |
| `totals` | table totals, or `null` when absent |
| `excluded` | counts for `runtime_floor`, `category` and `not_measured` |
| `partial` | boolean indicating an incomplete result |
| `missing_range` | the stop note naming what is missing, or `null` |
| `warnings` | notes also written to stderr |

Table levels are `job` (default), `gpu` (`--per-gpu`) and `node` (`--per-node`).
`--ts WINDOW --stats job` or `--stats gpu` gives level `stats`. `--verify` gives level
`verify` and adds `verdict`, `label`, `withheld`, `sources` and `figures`, in that order
after `warnings`.

Each table row has `jobid`, `user`, `state`, `partition`, `start`, `end`, `elapsed_s`,
`nodes`, `gpus`, `gpu_model`, `fields` and `values`. `fields` holds identity cells as
text. `values` holds numbers or `null` for missing measurements. A used/total cell such
as `8GB/16GB` becomes two values, `NAME` and `NAME_TOTAL`. Numbers have the precision of
the cells in `--csv` output of the same command, not the rounded terminal table.
Job-level rows also have `grade` and `grade_metrics`; an unmeasured grade is `null`.

Statistics rows have identity `fields`, `metric`, `unit`, `n`, `min`, `mean`, `max` and
`last`, and `jobid`, `node` and `gpu` when the lead columns of the table have them.

`--json` refuses `--csv`, `--plot-ts`, `--plot-ts-overlay`, `--eff`, `--group`,
`--ts` without `--stats`, and `--full`. These combinations exit with status 2 and write
nothing to stdout. `--noheader` is ignored. Every note written to stderr is also in
`warnings`.

A `--max-time` stop still writes the document and exits with status 3. It sets
`partial: true` and fills `missing_range`. Do not treat its rows or totals as complete.

Schema `sgpu.scope/1` changes only by adding keys. A key never changes its meaning or
type within that schema. A breaking change gets a new schema name.

## Columns

Every per-job view prints the same columns, so a job reads the same whether it has finished or
is still running:

```
JOBID  USER  STATE  NODE  CPU%  MEM%  #GPU  GPU%  GMEM%  SM_ACT%  TENSOR%  DRAM%  POWER_W  TEMP_C  TEMPmax_C  RUNTIME  PARTITION  GPU_TYPE
```

`NODE` is the node count and `#GPU` the allocated GPU count. `CPU%` and `MEM%` sit beside the
GPU columns on purpose: a GPU job with low `GPU%` and high `CPU%` is held up on the host.

`PARTITION` and `GPU_TYPE` come last because everything before them is what the job did and
those two are what it ran on. A selection that narrows neither, which is the default, otherwise
cannot tell its own rows apart:

```console
$ sgpu scope -j 38418744 -j 38418770 -j 38418771
JOBID     USER    STATE     ... RUNTIME     PARTITION        GPU_TYPE
38418744  alice   COMPLETED ... 00:00:02    kempner          A100
38418770  alice   COMPLETED ... 00:00:04    kempner_h200     H200
38418771  alice   COMPLETED ... 00:00:01    kempner_rtx      RTX6K
```

`GPU_TYPE` is shortened to the model (`A100`, `H100`, `H200`, `RTX6K`, ...). For a finished job
it comes from Slurm's `AllocTRES`, which `sacct` already returns for the GPU count, so it costs no
query and survives `--no-dcgm`; for a running job it falls back to the model the exporter
reports. A card neither source can name prints `-`, and a name that matches no known shape is
truncated rather than left blank.

`--cpu` narrows to the host columns (for finished jobs that needs no Prometheus at all) and drops
`GPU_TYPE` with the rest of the GPU block. `PARTITION` is identity, not a GPU fact, so it
survives every view. `--gpu` narrows to the GPU columns. `--all-metrics` widens the profiling
block in the middle and adds `ACCOUNT`, `QOS` and `WAIT` after `USER`; the last two columns stay
last. With `--cpu`, `--all-metrics` adds only those three, since the host has no wider table
block.

### Identity columns

Every row names the job and its owner, and `--show` adds more, comma-separated. These answer
what one job was charged to, and are opt-in because they are wide; the header's `Account` and
`Partition` lines answer what the whole report covers, and are always printed.

| keyword | column |
|---|---|
| `account` | `ACCOUNT`, the Slurm account the job was charged to |
| `qos` | `QOS`, the Slurm quality of service the job ran under |
| `name` | `NAME`, the job name |
| `cluster` | `CLUSTER` |
| `wait` | `WAIT`, how long the job waited from becoming eligible to starting |
| `all` | `account`, `qos`, `cluster` and `wait`, but not `name` |

There is no `partition` keyword: `PARTITION` is a fixed column at the end of the table. `all` is
the useful wide view rather than the widest: a job name is free text, often long and templated,
and carries nothing you scan a table for, so ask for it with `--show name` when you want it.

```console
$ sgpu scope finished -u alice --show account
JOBID        USER         ACCOUNT              STATE     NODE  CPU% ...
78191538     alice        kempner_demo_lab     COMPLETED 1     33   ...
```

The extra columns sit after `USER`, so identity reads left to right (who ran it, under what,
then where), and their order is fixed whatever order you type the keywords in, so two runs of the
same report can be compared line by line.

The table streams: a column's width is fixed before the first row is read, so a long value
overflows its column and pushes the rest of the row right rather than being truncated. Nothing is
lost; the row just stops lining up. `--csv` has no width problem and carries the full values. The
fixed `PARTITION` column can be long too, and is always shown because it is the one column that
says which of a mixed selection's partitions a row belongs to.

`--show` composes with everything: `--all-metrics` adds `account`, `qos` and `wait` to what you
name, and the columns keep their fixed order. On `--per-gpu` and `--per-node` the extras name
the job's block instead of becoming columns, since the account is the same on every card:

```console
$ sgpu scope -j 78191538 --show account --per-gpu
Job 78191538  [COMPLETED]  TestJob2  kempner_demo_lab
  NODE             GPU  CPU%  ...
```

An unknown keyword is an error naming the valid set, rather than a table quietly missing a column
you asked for.

### Wide selections

A wide selection costs little at the scheduler and a lot at Prometheus. Selecting finished jobs
costs one `sacct` call per day of the window. Their GPU metrics cost one query per GPU job for
each group of metrics that share a reducer and a UUID label (the default columns of a DCGM
source form three groups). Finding which cards ran each job costs one range query per hour in which the selected
jobs ran, or one query per GPU job when that is fewer. For about 8,900 GPU jobs that is about
26,700 queries, which the default pacing of 50 queries per second spreads over about nine minutes.

`sgpu scope` says so before it spends them, when a selection would cost 3,000 queries or more:

```text
note: 8889 jobs, 8889 with GPUs: about 17802 Prometheus queries, ~5.9 min at the configured 50 queries/s.
      --no-dcgm skips Prometheus entirely (jobstats columns only); [prometheus] max_queries_per_second
      trades wall clock for load on the server. Or narrow the selection.
```

The figure is projected from the first day of the window rather than counted, because counting
would mean listing every row up front, which is what makes a wide window expensive in the first
place.

On a terminal, `sgpu scope` shows one progress line on standard error while it reads Slurm and
measures jobs. `--max-time 10m`, or `[defaults] max_time`, stops a finished-job or job-ID table
after that time. It prints the jobs measured by then, names on standard error what it left out,
and exits with status 3. The note lists what covers the rest: the `-S`/`-E` range not covered,
`--no-dcgm`, a narrower selection, or a longer limit. When the cost estimate before a wide
selection already exceeds the limit, that note says so. The limit does not apply to running
jobs, `--ts` or `--verify`.

Three ways to spend less:

- `--no-dcgm` drops the columns an exporter serves and queries nothing at all. `CPU%`, `MEM%`,
  `GPU%` and `GMEM%` still print: they come from the jobstats summary in `AdminComment`, which
  arrives with `sacct`. `SM_ACT%`, `TENSOR%`, `DRAM%` and `POWER_W` are what you give up. It is
  the opposite of `--no-jobstats` (see [admin.md](admin.md#what-probe-reports)), and the two are
  refused together. A running job has no stored summary until it ends, so running mode refuses
  `--no-dcgm` and a named running job keeps blank utilization columns; `--ts`, `--plot-ts` and
  `--verify` read a per-scrape series and refuse it too.
- `[prometheus] max_queries_per_second` trades wall-clock time for load on the server. Lowering
  it does not reduce the number of queries, only the rate the server sees them at.
- Narrow the selection: `-p`, a shorter window, or `-N`.

## The report block

After the job listing, and after its pooled `Used/...:` row (laid out under the job table's
columns so it can be read down against them), come three numbered sections: `Problem jobs`,
`Summary by metric` and `Average efficiency` (bars). `[report] sections` chooses which appear and
in what order; they are numbered as printed. `--noheader` drops the headings and keeps the data;
`--csv` and `--ts` get none of it.

`Problem jobs` comes first, directly under the table, because it is the only section naming jobs
you can do something about. `sections = ["metrics", "efficiency", "problems"]` puts the
aggregates first.

The block is laid out to the terminal's width, up to the width it was designed for, so a narrow
terminal gets narrower bars and a tighter legend rather than wrapped lines. Output that is not a
terminal is laid out at the design width whatever `$COLUMNS` says, so a saved report stays
reproducible.

`--group` replaces the per-job rows with one pooled row per group: `-u` groups by partition, and
`-A` by partition, then user. A dimension another flag pins drops out of the key, and when nothing
is left to group by the per-job table is printed, with a note on standard error. Job IDs,
`--csv`, `--per-node`, `--per-gpu`, a series and `--verify` keep the per-job rows the same way.
It is opt-in because it costs the streaming
listing: a group's row cannot be written until its last job is measured, so the table arrives all
at once at the end.

```
2. Summary by metric
METRIC   USED              JOBS  GOOD  OK  BAD  BANDS
CPU%     1.2h (49%)        3     2     1   0    ░░▒
MEM%     6.3GBh (41%)      3     2     0   1    ░░█
GPU%     0.1h (56%)        1     1     0   0    ░
SM_ACT%  <0.1h (6%)        2     1     0   1    ░█
POWER_W  0.1h (94% >100W)  2     1     0   1    ░█
```

There is no per-job mean, on purpose. Utilization is bimodal (jobs cluster near 0% or near
100%), so an average of per-job values describes a job that does not exist.

`USED` is used resource-time over allocated resource-time. Each metric is measured against the
resource it is a percentage of:

| metric | resource |
|---|---|
| `CPU%` | allocated core-hours |
| `MEM%` | allocated host memory, in GB-hours |
| `GPU%`, `GMEM%`, every DCGM column | allocated GPU-hours |

So the denominators differ by row on purpose, and reading down `USED` is the fastest way to see
which resource a selection wasted.

`JOBS` is how many jobs reported that metric; `GOOD`, `OK` and `BAD` sum to it, and it differs
by row wherever coverage does. A metric no job reported is left out rather than shown as zeros.
By default `GOOD` is above the `improvement` edge (20%), `OK` above the `inefficient` edge (10%)
and `BAD` the rest; `POWER_W` is `GOOD` above its watt floor and `BAD` below, never `OK`.
`BANDS` draws those counts (`░` good, `▒` ok, `█` bad), one cell per job while they fit and in
proportion beyond that, and a band with any jobs at all keeps a cell.

### Reading it: green is not efficient

`green` means "not pathological", not "efficient". With an `inefficient` edge of 10, a job at 21%
is green while leaving four fifths of its cores unused, so a selection can be half idle with
nearly every job green: if every job used about half its cores, `CPU%` shows `USED` near 50% with
almost every job counted `GOOD`. Read `USED` for efficiency, and the band counts for where the
waste is:

| pattern | meaning | what to do |
|---|---|---|
| many `BAD` jobs and a low `USED` | a few jobs waste a lot | find them in `Problem jobs` |
| few `BAD` jobs but a low `USED` | every job wastes a little | nothing to escalate; over-requesting is the habit |

### Problem jobs

```
CPU only (2): CPU < 2%, GPU measures not all wasteful
  USER   JOBID     CPU%  GPU%  SM_ACT%  POWER_W  RUNTIME
  alice  76337337  1     18    13       156      08:00:29
  bob    76337340  1     -     -        -        02:11:04

GPU only (1): GPU < 2% and SM < 2%, CPU fine
  USER   JOBID     CPU%  GPU%  SM_ACT%  POWER_W  RUNTIME
  alice  76337338  50    1     0        70       08:00:26

Wasteful CPU and GPU (1): CPU < 2% and GPU < 2% and SM < 2%
  USER   JOBID     CPU%  GPU%  SM_ACT%  POWER_W  RUNTIME
  carol  76337341  0     0     0        68       04:32:10

Jobs: cpu-jobs=77  gpu-jobs=77  gpus=119  no-jobstats=13
```

A job reaches a category by being wasteful in the CPU measure, on the GPU side, or both. `CPU
only` holds both readings of the phrase: a GPU job whose cards are working while its cores idle,
and a job holding no GPU at all, which has no GPU values and so can never be wasteful in one.

The GPU side is a conjunction: `GPU%` and `SM_ACT%` must both be wasteful. That is what makes a
row unarguable: the job is idle by both measures. `POWER_W` is shown but takes no part. A job
idle by one GPU measure and not the other is in no category; it still shows in the `BAD` count of
that metric in `Summary by metric`.

Each heading names the edges it applied, so it stays true after a site changes its
configuration, and the count is the number of lines beneath it: the lists are not capped. Rows
are ranked by resource-time wasted rather than held, so a long job at a mediocre rate outranks a
short one at zero; the measures are in different units, so each job's waste is taken as a share
of the selection's total waste in that measure and the shares are summed. On a terminal every row
is tinted in the `wasteful` color, and a job that ran longer than `[defaults] long_running` (3
hours) in the `long_running` color. The username stays plain.

The rows show `RUNTIME` rather than a wasted-hours column because elapsed time is one unit in
every category, where wasted resource-time is core-hours in one and GPU-hours in another. Only
wasteful jobs are listed: a 95%-efficient job can idle many GPU-hours just by being large, and
that is what `USED` is for.

Under `--csv` the three categories give one row per job, labeled `CpuOnly`, `GpuOnly` and
`WastefulAll`, in the same field order.

`Jobs:` counts the jobs behind the figures. `cpu-jobs` and `gpu-jobs` differ whenever the
selection mixes CPU-only and GPU work: a CPU-only job has no `GPU%` to pool, so it is absent
rather than counted as zero, while a GPU job that sat idle is counted, as 0%. `no-jobstats` counts
the jobs missing all summary data: no jobstats summary and no `CPU%` or `MEM%` from Slurm
accounting, which fills those two for a finished job without a summary. `no-runtime` counts the
jobs whose elapsed time is unknown. `query-failed` counts the jobs left ungraded because a query
for a metric their grade reads failed. See [metrics.md](metrics.md#which-jobs-contribute).

### POWER_W

`POWER_W` is graded in watts against a floor that can differ per GPU model
(`[eff.floor.power]`), because idle draw is a property of the hardware: an idle RTX PRO 6000
draws more than a working V100, so no single number judges both. Watts are the one idle signal a
duty cycle cannot fake: a job holding a trivial kernel resident reads busy on `GPU%` while
drawing idle watts. How to choose a floor is in
[admin.md](admin.md#choosing-a-power-floor).

`POWER_W` is the one row with no bar. Its `USED` is the time spent above the floor, a detector
reading rather than a fraction of a resource: on GPUs idling just above the floor it fills to
100% beside an `SM_ACT%` of 2%, looking like the healthiest metric while describing the same
idle GPUs.

### GPU temperature

`TEMP_C` and `TEMPmax_C` are in the built-in summary columns; a configuration that sets
`[metrics] summary` keeps them only when it lists `temp_c` and `tempmax_c`. When `TEMP_C` is a
column, `Summary by metric` ends with one line:

```
GPU temperature: mean 63 C, max 84 C (job 12345), over 5 jobs
```

The mean is the pooled `TEMP_C` of the `Used` row, or the job's own `TEMP_C` for one job. The max
is the highest `TEMPmax_C`, the peak core temperature seen during one job's run, and names that
job; it shows `-` when no job has a peak. `over N jobs` counts the jobs with a temperature. A
temperature has no band and takes no part in the grade. Under `--csv` the line is a `StatTEMP_C`
row with `metric=TEMP_C`, `mean`, `max`, `max-job` and `jobs` cells. The mean falls back to the
plain mean of the jobs when none has a GPU-time weight.

### The efficiency bars

```
3. Average efficiency  (filled = used, gray = idle)
---------------------------------------------------
  bars are the USED share above, averaged over each
    job's whole runtime
     CPU%   49%  █████████████████░░░░░░░░░░░░░░░░░
     MEM%   41%  ██████████████░░░░░░░░░░░░░░░░░░░░
     GPU%   56%  ███████████████████░░░░░░░░░░░░░░░
```

A bar's length is the pooled utilization, tinted by its band: the `USED` column drawn rather than
tabulated. Bars are shown by default and `--no-plot` omits them. They follow the table's metric
set, so `--cpu`, `--gpu` and `--all-metrics` narrow or widen them, and the note above them says
what they were averaged over. They are not printed with `--csv` or `--ts`, and need no plotting
library, unlike `sgpu scope plot`.

### A single job

`sgpu scope JOBID` prints the metric table for one job, which is how you see which band each
number falls in: each metric shows a single `1` in its band. The pooled row and `Problem jobs`
are left out, since for one job they would repeat its own row, and the bars are followed by the
job's verdict. [onejob.txt](onejob.txt) is a full capture.

### Highlighting

On a terminal every `%` cell is tinted by its band: red at or below that metric's `inefficient`
edge, yellow at or below `improvement`, green above. The pooled row is tinted too, and the same
edges decide the band counts. `--per-gpu` rows are graded by the same rule, so one GPU cannot read
green in one table and red in another.

## Narrowing to a node or a card

The first command gives the summary for one node, the second narrows it to two of that node's
cards, and the third gives the last 30 minutes of one card as CSV:

```bash
sgpu scope -j JOBID --nodename NODE
sgpu scope -j JOBID --nodename NODE --gpuid 0,1
sgpu scope -j JOBID --ts 30m --csv --gpuid 2
```

On `--per-gpu` and `--ts` these filter rows. The summary has no such rows, so `sgpu scope`
narrows the numbers it is computed from: the stored summary is already per node and per GPU, so
`CPU%` becomes that node's CPU-seconds over its own cores. The `NODE` and `#GPU` columns shrink
with them. A job that did not run on the node, by its stored summary or its Slurm node list,
leaves the summary rather than showing as a row on no node. `CPU%` on one node comes from that
node's own figures, its stored summary or its cgroup series, never from the whole job's `sacct`
totals, so a job with neither shows it blank. With `--gpuid`, a job that holds none of the
named cards, by its stored summary or the cards its GPU series were read from, leaves the
summary too. A running selection is narrowed before its cards are queried.

That is how you find a straggler:

```
$ sgpu scope -j 76770231                              GPU%=28   #GPU=8  NODE=2
$ sgpu scope -j 76770231 --nodename holygpu8a15401    GPU%=43   #GPU=4  NODE=1
```

Half the allocation was doing most of the work, which the whole-job 28 hides. The header says
what was filtered (`Node: holygpu8a15401 only`), since a narrowed summary otherwise looks like a
whole-job one.

Both filters apply before the queries, so one node of a four-node job costs a quarter of the
range queries. GPU ids are per node: nodes number cards from 0, so `--gpuid 0` on a two-node job
keeps two cards. MIG instances are addressed as they print, `0.1`. A name or id matching nothing
is an error naming what was used, since an empty report would read as an idle node rather than a
typo.

Note that it is `--gpuid`, not `--gpu`: `--gpu` selects the GPU columns and takes no value.

### Per-node charts

For a single job, `--per-gpu` ends each job's block with its efficiency bars repeated per node,
side by side, up to four in a row as the terminal width allows; output that is not a terminal is
laid out as if 116 columns wide. With one node in play the bars are per GPU instead, since the
card is then the only thing distinguishing the rows.

For more than one job these charts are replaced by one aggregate block after the last listing,
since per job they would answer the same question a dozen times and leave no reading of the
selection. The aggregate is over jobs, not printed rows, so `--per-node` and the default view
report the same summary.

## Thresholds

Every `%` metric is graded into five tiers by four edges. These are what `--ts --eff` reports and
what tints the tables and `sgpu scope plot`:

| tier | default range | color |
|---|---|---|
| `wasteful` | below 2% | red |
| `inefficient` | 2 to 10% | red |
| `needs improvement` | above 10, up to 20% | yellow |
| `average` | above 20, up to 40% | green |
| `good` | above 40% | green |

The edges are not uniform: `wasteful` is strictly below 2, while every tier above includes its
top. 10.0 is `inefficient`; 10.1 is `needs improvement`.

Edges are per metric, because the metrics do not mean the same thing: a GPU job legitimately
holds cores it never uses, so `CPU%` at 4% is ordinary where `GPU%` at 4% is idle, and `SM_ACT%`
sits below `GPU%` on the same work. `default` covers every metric you do not name.

There are two tables, and nothing is inherited between them. `[thresholds.summary]` grades the
plain report (one average over the whole runtime); `[thresholds.timeslice]` grades `--ts`,
`--plot-ts`, `--eff`, `--verify` and the sweep (samples pooled inside a window). A two-hour slice
catching a checkpoint pause is not a two-hour idle job.

In this example `cpu` gets its own edges: a GPU job idling its cores is normal, so 2% would flag
them all, and the timeslice edge is higher than the summary one because a short window dips
further than a whole-job average. `power_w` is the `POWER_W` edge in watts, below which a GPU
counts as idle.

```toml
[thresholds.summary.wasteful]
default = 2
cpu     = 5
[thresholds.timeslice.wasteful]
default = 2
cpu     = 8

[thresholds]
power_w = 100
```

A per-model floor goes under `[eff.floor.power]`; see
[admin.md](admin.md#choosing-a-power-floor).

Metric names are the column header, lowercase and without the `%`: `gpu`, `cpu`, `sm_act`,
`dram`. Edges must not decrease within a metric once resolved against the defaults; `sgpu scope`
rejects a configuration where they do. `POWER_W` has no tiers, only a floor, shared by both views
since idle draw is a property of the hardware.

`sgpu scope config` prints both tables as they resolve.

## Display config

`[metrics]` picks the metrics per view. Order does not matter: columns print in catalog order.
`sgpu scope describe --all-metrics` describes the whole catalog.

```toml
[metrics]
summary    = ["sm_act", "tensor", "dram", "power", "temp_c", "tempmax_c"]
timeseries = ["gpu", "sm_act", "tensor", "dram", "power"]
extended   = "all"
```

`--per-gpu` keeps a fixed set of columns, because its rows are addressed by position.

`[colors]` gives each tier a color, read by both the tables and `sgpu scope plot`. It takes the
eight ANSI names and their `bright_` variants, or `color(N)` for the 256-color palette. Two tiers
sharing a color is the default, not a requirement: give all five distinct values for a palette
that does not rely on telling red from green. `improvement` is the "needs improvement" tier, and
`long_running` marks a problem job that has run past `[defaults] long_running`:

```toml
[colors]
wasteful = "bright_red"
improvement = "yellow"
long_running = "magenta"
```

The `--csv` band fields keep the names `red=`, `yellow=` and `green=` whatever you set, so a
script reading them does not break when you recolor the display.

`[report] sections` chooses which parts of the block print, and in what order. This one leads with
the jobs and skips the bars:

```toml
[report]
sections = ["problems", "metrics"]
```

`[report] verify_windows` sets the trailing windows that `--verify --full`'s ladder shows besides
the whole window, widest first. The default is two, `["2h", "30m"]`: an hour or two is the span
at which a stalled job becomes worth acting on, and half an hour the shortest window with enough
samples at a 60-second scrape to mean anything. A window as wide as the fetch is dropped rather
than printed as a duplicate of it, so a 20-minute job shows one column and a 40-hour job shows all
of them.

```toml
[report]
verify_windows = ["4h", "1h", "15m"]
```

`[plot]` sets chart defaults, shared by `sgpu scope plot` and `--plot-ts`:

| key | meaning |
|---|---|
| `metrics` | what a time series draws without `--metric` |
| `palette` | one 256-color code per series, cycled |
| `max_rows` | the heat map row cap; `--max-rows` overrides it |
| `panels` | how many panels are drawn side by side before the rest are dropped |

```toml
[plot]
metrics  = ["gpu", "sm_act", "dram"]
palette  = [196, 46, 33, 208]
max_rows = 40
panels   = 12
```

A metric the CSV does not carry is skipped rather than charted empty, which is how one list
serves files with different columns.

## Utilities

| command | purpose |
|---|---|
| `sgpu scope plot` | render `--csv` output as a terminal chart |
| `sgpu scope describe` | plain-language column reference (`--metrics` for the metric catalog) |
| `sgpu scope config` | the resolved configuration, its path (`--path`), or an example (`--example`) |
| `sgpu scope probe` | check what this cluster exposes and whether `sgpu scope` can read it |

## Running jobs

`sgpu scope` with no arguments answers "what is happening on the GPUs now", selecting from
`squeue` and averaging each job over its own runtime so far.

| command | shows |
|---|---|
| `sgpu scope` | your running jobs |
| `sgpu scope -p kempner` | your running jobs in one partition |
| `sgpu scope -A kempner_lab` | your running jobs charged to one account |
| `sgpu scope --instant` | the newest scrape instead of the runtime average |
| `sgpu scope --min-elapsed 0s` | your running jobs, with no runtime floor at all |

The average is the default because a snapshot lands wherever the job happens to be: a job
alternating compute with gaps is bimodal, and a single scrape can read `GPU% 0` on a GPU averaging
88%. Use `--instant` when you want the fast query or the current moment, and `--ts` to see the
phases themselves.

`CPU%` and `MEM%` are cumulative by nature (CPU-seconds over elapsed time times cores, and peak
memory), so they read the same either way; only the GPU columns follow the choice.

On a MIG node `--per-gpu` and `--ts` show the instances, but the DCGM columns read `-`: NVML
identifies an instance by a `MIG-...` UUID where DCGM reports the physical card's `GPU-...` one,
and nothing in the metrics maps between them.

## Useful commands

| command | shows |
|---|---|
| `sgpu scope` | what is running right now: your jobs |
| `sgpu scope -p kempner_eng` | your running jobs on one partition |
| `sgpu scope finished` | what already ran: your last day |
| `sgpu scope finished -S 2026-07-26 -p kempner_eng` | a fixed window on one partition |
| `sgpu scope -j 36499551_64` | one job in detail: its summary, with efficiency bars |
| `sgpu scope -j 76612315 --plot-ts 60m` | one job's metrics charted, last hour |
| `sgpu scope -j 76441613 --ts 60m --stats job` | one job's last hour, averaged |
| `sgpu scope -p kempner_h100 --ts 60m --eff` | a partition's jobs triaged by efficiency |
| `sgpu scope -p kempner_h100 --ts 10m --eff --csv > triage.csv` | the same triage over the last 10 minutes, saved as CSV |

The window goes on whichever flag you are already using: `--plot-ts 60m`, not
`--ts 60m --plot-ts`, since `--plot-ts` is `--ts` with the chart in place of the CSV. `--eff`
pools per job unless `--stats` says otherwise.

## Time series

### A window: `--ts 1h`

Both time-series flags take an optional window and give the last part of the run. The window
narrows the range queries, not the rows afterwards, so an hour of a day-long job costs a
twenty-fourth of the samples, and the step is chosen for the span actually queried, so a window
keeps the native scrape resolution where the whole run would have been coarsened.

The window starts on the run's own sample grid, so `--ts 1h` returns exactly the rows a full
`--ts` would have for that hour.

A window is a whole number and one unit, `s`, `m`, `h` or `d`: `30s`, `90m`, `1h`, `2d`. A
fraction or two units together (`1.5h`, `1h30m`) is refused; write `90m`. The unit is what keeps
`sgpu scope --ts 76441613` working: a job ID never carries a unit, so a bare number is taken as
the job it looks like. `--ts 60` is job 60; write `--ts 60m`.

Without a window, `--ts`, `--plot-ts` and `--plot-ts-overlay` cover the whole run, and so does
`--ts --stats`. The two flags that grade jobs do not: a bare `--verify` and a bare `--ts --eff`
cover the last `[defaults] verdict_window` of `scope.toml`, `180m` unless set. A window on the
command line replaces it for that run, and setting `verdict_window` changes it for every run:

```toml
[defaults]
verdict_window = "6h"
```

`verdict_window` takes the same syntax as a window. It is also the default `[sweep] window`; see
the [configuration reference](../configuration.md#defaults).

### Columns: `--cpu` and `--all-metrics`

`--ts` writes the GPU series of `[metrics] timeseries` with its host series beside them,
`CPU%` and `MEM%` when it names no host metric. `--gpu` writes the GPU series alone. `--cpu`
writes the host series alone, and `--cpu --all-metrics` writes every host metric
(`CPU_USER%`, `CPU_SYS%`, `CACHE%` and `MEM_USED%` as well). `--all-metrics` without `--cpu`
writes every GPU metric of `[metrics] extended` and leaves the host columns out. `--plot-ts`
and `--verify` read the same series, so the same flags narrow what they chart and grade.

A blank cell is a reading that no series answered for. A GPU reading that Prometheus answered
but that is not a number, such as NaN, an infinity or text, is written `nan`, unless another
series gave the card a number at that stamp: it is unknown, not absent. The finished-job
archive does not keep such a reading, so a run it serves shows it blank; `--no-store` reads
Prometheus instead.

A query that fails leaves its column blank, as a metric the site does not have would, so each
failure is also a warning on stderr, for example `warn: job 100: the SM_ACT% range query
failed: query timed out; its readings are unknown, not absent`. When that metric is one the
grade reads, a voting metric or a floor, the grade is withheld rather than judged on the other
metrics: `--verify` prints `No verdict:` with the reason, and `--eff` lists the job under
`no-data (a query failed)`. A query lost on the way, by a timeout or a failed connection, ends
that job's queries: the rest are warned about as not asked, so a Prometheus that hangs costs
one timeout per job. A metric the grade reads whose column holds readings, none of them valid,
such as `nan`, a DCGM blank sentinel or an impossible percentage, is unknown in the same way,
not absent: `--verify` prints `No verdict: every SM_ACT% reading is invalid`, and `--eff`
lists the job under `no-data (no valid reading)`.

### Averages: `--stats`

```console
$ sgpu scope -j 76612315 --ts 60m --stats
  NODE:GPU          METRIC    N    MIN   MEAN    MAX   LAST
  holygpu8a17601:2  GPU%     61   17.0   20.6   22.0   21.0
  holygpu8a17601:2  POWER_W  61  119.0  119.9  120.0  120.0
```

Computed from the samples `--ts` already fetched, so there are no extra queries and the numbers
cannot disagree with the series. `N` is the sample count, worth a glance since it says whether
the window had data.

`--stats node` pools each host's GPUs and `--stats job` pools every card; each level names what
it pooled. Pooling is over the samples, not over per-GPU means, so a card the exporter missed for
half the window carries half the weight rather than counting as a full peer.

This is a plain mean of the samples, not each metric's own reducer: the tables take the peak of
memory where this averages it.

### Triage: `--eff`

```console
$ sgpu scope -p kempner_h100 --ts 10m --eff
  142 jobs, by best of GPU%, SM_ACT%, TENSOR%, DRAM%, CPU% (CPU% can vote no higher than inefficient; POWER_W lowers it below the floor)

  wasteful (GPU% <2%, SM_ACT% <2%, TENSOR% <2%, DRAM% <2%, CPU% <2%)  15 jobs
    JOBID     NODES  GPUS  USER  RUNTIME     GPU%  SM_ACT%  TENSOR%  DRAM%  CPU%  POWER_W
    76229482  1      2     bob   1-03:36:19   0.0      0.0      0.0    0.0   0.4       70
  ...
  good (best of GPU%, SM_ACT%, TENSOR%, DRAM%, CPU%: >40%)  98 jobs
    (--eff all to list them)
```

Each heading states the rule it applied, so the criteria never have to be looked up. The tiers
are those of [`[thresholds.timeslice]`](#thresholds). With no window, `--ts --eff` uses
`[defaults] verdict_window` (`180m`).

`RUNTIME` is how long the job has run, which matters to the verdict: a job younger than the
window is not graded over it and lands in `no-data (younger than the window)`. The column appears
only when the caller knows the runtimes (`sgpu scope` always does, `sgpu view` does not) and is
not in `--csv`, on purpose: the `--ts` schema decides which columns count as metrics downstream.

A job is judged on its best metric, which is the same rule as "every metric is below X" read
from the other end. `GMEM%` sits out: reserving 80 GB and computing nothing is still computing
nothing. `POWER_W` does not vote; it is a floor, graded in watts against a per-model value, which
can only lower a verdict.

`good` collapses to a count by default, since on a healthy partition it is most of the output and
none of the point; `--eff all` lists it. `--csv` gives one row per job, carrying `POWER_W` even
though it does not vote, since a row you will sort or join on should say what was measured.

`--category LIST` keeps only the named categories, in the text and in `--csv`: `wasteful`,
`inefficient`, `needs-improvement`, `average`, `good`, `no-data`, or `bad` for wasteful and
inefficient together. Naming `good` lists the good jobs. The per-job table takes the same flag:
it grades each job by the rule of its one-job `Efficiency:` line, lists, pools and counts the
kept jobs alone, and its `Jobs:` line says in `left-out=N` how many it dropped. With a list of
job IDs from `sgpu sweep query --jobids`:

```
sgpu sweep query offenders alice -S 2026-11-12 --min-strikes 1 --jobids | xargs -r sgpu scope --category bad
```

`xargs -r` runs nothing on an empty list, where a bare `sgpu scope` would report your own running
jobs.

### Before you act: `--verify`

`--verify` answers one question about one job: is it idle and wasteful, and since when. It needs
`-j`, because it reads the job's series at every step across the whole window, which is right
for a job you are about to cancel and wrong for a partition. It is mutually exclusive with
`--ts`, `--per-node`, `--per-gpu` and the chart flags, which all say what one row is.

`Runtime:` is how long the job has run and `Window:` is what was measured, which the span alone
cannot tell you: a 5-day job fetched over 30 minutes shows the same span as a 30-minute-old job,
and a job younger than its window is not graded at all. With several job IDs the line names each
one.

With `--full`, the evidence for each voting metric is printed in full. Abridged, for a four-GPU
job:

```console
$ sgpu scope -j 76664692 --verify 4h --full
  Job:      76664692  alice  4 unit(s)  NVIDIA H200
  Runtime:  2-06:14:03   (window covers the last 4h01m)
  Window:   13:50 .. 17:51   4h01m
  Samples:  241 expected at 60s; 241 measured (100%)

GPU%  (idle below 2, drawn against 0-100)
  n1:0  ▆▅▅▃▅▅▅▆▅▅▅▃▅▅▅▆▅▅▅▃▅▅▅▆▅▅▅▃▅...........................
  n1:1  ...........................................................
  cell 2m  ────┬─────────────┬────────────┬────────────┬──────────
              14:00         15:00        16:00        17:00

             MEASURED     ACTIVE            IDLE       LONGEST IDLE
  n1:0          4h01m      1h34m  39%      2h27m  61%  1h58m
  n1:1          4h01m         0s   0%      4h01m 100%  4h01m
  every unit idle at the same scrape for 2h27m of 4h01m; 14.6 of 16.1 unit-hours idle

Graded by best of GPU%, SM_ACT%.
Verdict: wasteful (<2%); 3 of 4 units never cleared 2
  n1:0  ran, then stopped: last sustained work at 15:52, idle at every scrape since (1h58m, through the newest at 17:51)
  n1:1  never ran: no GPU% sample reached 2 anywhere in this window (peak 0.6)
```

The timeline shows where work stopped. Each cell is a bucket of time on a fixed 0 to 100 axis, so
a job that never ran reads flat rather than being stretched to its own range. A space is a cell
with no sample in it; a `.` is a cell where nothing cleared the cutoff, so the strip going flat
means the work stopped, not that the mean dipped. `--verify` reads the ordinary series, which
Prometheus answers at each step with the newest sample of the last five minutes. After a
staleness marker, which Prometheus writes when a scrape of the target fails or no longer returns
the series, the series has no sample until the next scrape, so a cell whose scrapes all failed is
a space. A scrape missing with no such marker, such as one Prometheus never attempted, repeats
the last reading for up to five minutes instead, so only a longer gap can leave a space. The sweep
keeps only fresh scrapes, so its idle time can differ; see
[the sweep guide](../sweep/admin.md#what-counts-as-idle).

Every duration is measured time: samples times the scrape interval, never the wall clock. What was
not measured is a figure of its own, because an exporter that stopped answering leaves no samples,
and counting its silence as idleness is how a collection gap becomes a verdict. The job line is
the instants at which every unit was idle together, so an outage on one card is not reported as
the job being idle.

The verdict uses the same rule as the rest of the report: the best of the voting metrics, lowered
by any floor metric under its floor, against [`[thresholds.timeslice]`](#thresholds). The one
difference is that a host metric such as `CPU%` votes with the mean of the job's busiest node,
not of all its nodes, so CPU work on one node of several counts. It is
withheld, not guessed, when the job has not run the whole window asked for, when the window holds
fewer than 30 expected scrapes, or when fewer than half of them arrived; it is qualified when the
metric moves faster than it is sampled, since no mean of such a series is reproducible.

A window is a claim, so a job younger than it is not graded. `--verify 3h` on a job ninety minutes
old reports `No verdict` rather than a tier: a job still loading data or compiling kernels reads
idle, and that is not waste. The figures above the verdict are still accurate for the ninety
minutes that exist. Ask for a window the job has run (`--verify 1h`), or wait. This applies to
whatever window is in force, including the `[defaults] verdict_window` that a bare `--verify` or
`--ts --eff` falls back to. A finished job is exempt, since its run is over and the window is then
a cap on a closed record.

Without `--full`, the output is the job lines above, one line per metric the verdict was taken
over, and the verdict:

```
  The metrics the verdict was taken over  (ACTIVE/IDLE are measured time, summed over units)
    METRIC   UNITS   N   MIN    MAX    MEAN   ACTIVE  IDLE   IDLEMAX  SHAPE
    GPU%     1 GPU   61  98.0   100.0  98.9   1h01m   0s     none     steady
    SM_ACT%  1 GPU   61  2.9    62.2   10.3   1h01m   0s     none     steady
    TENSOR%  1 GPU   61  0.0    0.6    0.0    0s      1h01m  1h01m    flat-idle
    DRAM%    1 GPU   61  0.2    39.5   5.5    9m      52m    9m       steady
    POWER_W  1 GPU   61  113.0  235.0  124.3  1h01m   0s     none     steady
    CPU%     1 host  61  100.0  100.0  100.0  1h01m   0s     none     steady
```

`ACTIVE` and `IDLE` are summed over units, so a 4-GPU job accrues four card-hours per hour of
window, the way the summary charges GPU-hours. `IDLEMAX` is the longest unbroken stretch on any
one unit, which a total cannot give: four minutes between batches and three hours of a stopped job
sum the same and mean the opposite. `UNITS` says what was pooled, since a host metric is measured
once per node and a GPU one once per card. A column that neither votes nor sets a floor (`MEM%`,
`GMEM%`) has no cutoff and no say in the verdict.

`--full` also shows where each metric's time went, by tier:

```
  Time by band, per metric  (the cutoffs the verdict is taken on)
    GPU%     100% good, 1h01m; nothing measured in any other band
    SM_ACT%
               wasteful    0%  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   0s
            inefficient   87%  ██████████████████████████████░░░░  53m
      needs improvement    0%  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   0s
                average    0%  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   0s
                   good   13%  ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   8m
    TENSOR%  100% wasteful, 1h01m; nothing measured in any other band
    ...
```

Read together, those say what one number cannot: the duty cycle is pegged at 100% `good`, the SM
residency spent 87% of the window in `inefficient`, and the tensor pipes never started. That is a
job spinning on a trivial kernel, busy by the measure the verdict grades on and computing almost
nothing. A metric whose time sits at 95% or more in one band collapses to a line, and the bins use
the same tier rule as the verdict, so a band block cannot disagree with the verdict under it.

When a job stopped is in the default output too: the verdict's per-unit sentences name the clock
time, and they are also where a multi-GPU job says which cards were idle:

```
  n1:0  ran, then stopped: last sustained work at 15:52, idle at every scrape since (1h58m, through the newest at 17:51)
```

`--csv` gives one row per unit and metric with every figure, durations in seconds.

## Plotting

`sgpu scope plot` renders CSV output as terminal bar gauges, histograms, heat maps and line
charts. It reads the per-job CSV of `--csv` and the time series of `--ts`; the chart kind is
detected from the columns, and `--kind` overrides it.

| pipeline | chart |
|---|---|
| `sgpu scope --gpu --csv JOBID \| sgpu scope plot` | bar gauges |
| `sgpu scope --gpu --csv -D 7 \| sgpu scope plot --kind hist` | a distribution |
| `sgpu scope finished --all-metrics --csv -D 7 \| sgpu scope plot --kind heat` | a heat map |
| `sgpu scope JOBID --ts \| sgpu scope plot --compact` | a time series |

Time-series charts default to the `[plot] metrics` list (`GPU%`, `GMEM%`, `SM_ACT%`, `OCC%`,
`TENSOR%`, `DRAM%`); `--metric` picks columns and `--all` charts every numeric one. `GPU%` and
`GMEM%` lead because they are the resources (how busy the card is and how full), where `OCC%`,
`TENSOR%` and `DRAM%` describe how the SMs were used, which only means something once the GPU is
known to be busy. `GMEM%` catches a failure none of the others do: `GPU%` 96 with `GMEM%` 3 is
under-batched.

Do not pass `-n` when piping to `sgpu scope plot`: it needs the CSV header row.

### Layout

`--by metric` gives one panel per variable, each with its own y-axis, which a mixed set needs:
`GPU%` spans 0 to 100 where `OCC%` may stay in the low twenties, and a shared axis crushes it
into the bottom of the panel. `--by gpu` (the default) shares one axis per GPU. `--compact` gives
one sparkline row per series. `--gpuid` takes a comma list and each card named becomes a column;
`--columns` asks for that grid without naming the cards.

`--plot-ts` is that whole pipeline in one command, and behaves the same: same schema, `--step`,
window and `--nodename` filter. It charts one job on one node and says so rather than guessing:
several nodes without `--nodename` names them and asks for one, and several jobs points at `-j`.
That guard matters because series key on node and GPU, so two jobs sharing a card would join into
one line.

### `--plot-ts-overlay`

`--plot-ts` gives each metric its own panel and axis, answering "how did this one move". The
overlay answers "did these move together": every metric on one shared axis, a panel per GPU, a row
per node. It needs no `--nodename`, since a row per node is the layout.

For a job on 2 nodes with 4 GPUs each, this draws two rows of four panels:

```bash
sgpu scope -j 76770231 --plot-ts-overlay
```

Two consequences of the shared axis, both stated in the output:

- Watts are omitted. A 400 W line pins the scale and flattens every percentage onto the floor;
  `--plot-ts` gives watts their own panel.
- Each panel carries its own legend. With `--no-color` the markers are identical, so the legend
  names traces without distinguishing them; use `--plot-ts` without color.
