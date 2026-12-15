# Store schemas

sgpu keeps two kinds of SQLite database. The archive, written by `sgpu store` and read by
`sgpu scope`, `sgpu view` and `sgpu report`, holds finished jobs and their per-scrape series.
The sweep store, written and read by `sgpu sweep`, holds what each sweep observed and what it
decided. The authoritative definitions are `src/sgpu/scope/store.sql` and
`src/sgpu/sweep/schema.sql`; this page records what the columns mean and why some choices
were made.

Both stores are opened with SQLite busy timeouts. A store on a filesystem that cannot lock is
opened without locking only when `SGPU_NOLOCK_PATHS` names that filesystem or the tool's
`nolock` setting says so; see [configuration.md](configuration.md). Columns added after the
first release are appended with `ALTER TABLE ... ADD COLUMN` when a store is opened for
writing, so an older store gains them in place.

## Archive (`sgpu store`)

### store_meta

Name and value pairs that pin the archive's collection grid. The writer refuses a grid change,
because fragments collected on different grids cannot be merged by upsert.

### archived_metrics

One row per catalog metric that has been collected. `metric` is the catalog key (for example
`smact`), never the Prometheus series name; `series` is that name and `header` the column
heading reports print. Values are stored already scaled, and `scale` keeps the raw exporter
value recoverable. `reducer` (`avg`, `max` or `delta`) says how a job folds the metric over
time, and `agg` (`mean`, `max` or `sum`) how cards combine.

### scrape_windows

One row per collection window per cluster. `window_start` is an epoch multiple of
`window_seconds`, which is stored per row so that a grid change is visible in the data.
`covered_from` and `covered_until` are the epoch bounds of the run end times the pass
enumerated, and `partitions` and `metrics` its scope; a row written before these bounds were
recorded has them NULL. `metrics` lists what the pass asked Prometheus for, the
`[metrics] extended` lists, each key with its catalog as `gpu:<key>` or `host:<key>`, because
the two catalogs share keys such as `mem`. A list without these prefixes was written by an
earlier collector, which named every GPU catalog metric whatever it asked for, and whose `mem`
may be either catalog's. Such a list is not rewritten. Readers do not take this list as what
the runs of the window were collected with, because a run in it may have been skipped, may
have failed, or may have been stored by an earlier pass with other lists; they read
`archived_jobs.metrics` instead.
`status` is `complete`, `partial` (some runs failed
or were not reached; `--since auto` reaches back to it, up to a week, until a later complete
pass covers it), `empty` (collected, nothing held, not retried) or `failed` (retried on the
next pass). A
complete pass covers a failed or partial one when its interval contains the other's and its
partitions and metrics include the other's, where a pass whose list has the prefixes is not
held to a list without them; a complete pass without recorded bounds covers nothing. A pass
that starts in the window of a failed or partial one shares its row and
leaves it owing unless it covers it, and a merged part never replaces such a row. The
counters (`jobs`, `gpus`, `fragments`, `runs_found`, `runs_stored`, `runs_skipped`, `runs_empty`,
`runs_failed`, `runs_thin`, `runs_kept`) are kept instead of a verdict so that a completeness
rule can be applied again later. `runs_thin` counts runs shorter than `series_min_elapsed`,
which get identity and jobstats data but no series. `runs_empty` counts runs Prometheus answered
with no GPU samples, and `runs_kept` the runs it answered so while it no longer held them,
whose earlier samples were kept (see `archived_jobs.expired_at`). `presence` records how
samples were selected (`last_over_time`, `bare` or `timestamp`); a bare selector hides short
gaps. `detail` says why a window is partial or failed, and `archived_to` names the archive
the fragments moved to.

### archived_jobs

One row per job run, keyed by `(cluster, jobid_raw, run_start)`. A requeued job keeps its raw
job id, so `run_start` is part of the key. `jobid` is the display id, not the key, because
array forms alias one base record. There is no job name column: the archive is meant to be
readable by every user, and job names are free text. `state` is the first word of sacct's
state. Identity columns (`partition`, `user`, `account`, `qos`, `gpu_model`, `gpus_alloc`,
`nodes`) are kept past slurmdbd's purge. Both `submitted_at` and `eligible_at` are stored
because queue wait is measured from eligibility. `timelimit_s` is NULL for `UNLIMITED` and
`Partition_Limit`, and `timelimit` keeps the literal. `collected_at` marks a run collected
under the policy in force; `series_at` marks a run whose series are stored, so lowering
`series_min_elapsed` later picks up short runs.

`metrics` lists what the collect that stored the run's series asked Prometheus for, in the
form of `scrape_windows.metrics`, so a metric that Prometheus answered without samples is told
apart from one that was never asked for. A reader serves a GPU or host metric of a run from
the archive only when this list names it with that catalog or the run holds samples or a
summary of it; otherwise it measures the run from Prometheus. A collect skips a run whose
series are stored only when the same holds for every metric it asks for, so after a metric is
added to `[metrics] extended` the next collect over the run's window collects the run again.
A run stored with no cards, because Prometheus held no GPU samples for it, reads as having none
whatever is asked for and is not collected again; a run with cards but no samples is measured
from Prometheus. The list is empty for a run stored before the column existed, and for a run
whose rows a merged part replaced when that part was too old to carry the column; such a run
proves only the metrics it holds.

When Prometheus answers a run with no GPU samples, the collect asks whether Prometheus still
holds the run's window: whether the series that GPU discovery reads, `[site] gpu_job_join`
under the cluster matcher or `gpu_job_label_series` when `gpu_job_label` is set, has a sample
at the run's start. Retention, by age or by size, removes the oldest data first, so a sample
there means that everything after it is held. A gap in scraping at that moment reads as not
held. A failed query fails the run, which stays due.

An empty answer while Prometheus still holds the window is authoritative: the run's rows in
`archived_gpus`, `archived_nodes`, `gpu_scrapes`, `host_scrapes` and `job_metrics` are
deleted in the transaction that records its new `series_at` and `metrics`, and `expired_at` is
empty. An empty answer when Prometheus no longer holds the window says nothing of the run: its
rows are kept, and so are `first_seen`, `collected_at`, `series_at` and `metrics`, which still
describe the collection that stored those rows. Only the identity columns, `last_seen` and
`expired_at` change, and `expired_at` records when the collect found the window gone. A run
with no rows is stored without samples either way, with `expired_at` set when the window was
gone. `expired_at` is empty for a run stored before the column existed. Apart from this, a
collect into the shard adds and updates rows and deletes none. The window is checked only for
an empty answer: an answer with samples from a run that Prometheus holds only in part replaces
the series and figures stored for it, as any answer with samples does, and leaves `expired_at`
empty; see [deployment.md](deployment.md#checking-archived-runs).

A merge applies the same rule to a part. A run the part holds rows for has the shard's rows
replaced table by table, and only in a table where the part holds rows of that run. A run whose
series the part asked for and holds no row of has every shard row of it deleted when the part's
`expired_at` is empty, and none when it is set or the part is too old to have the column; the
shard then keeps the run's markers as above. See
[deployment.md](deployment.md#checking-archived-runs).

### archived_gpus and archived_nodes

`archived_gpus` lists the cards each run held, keyed by UUID because MIG instances share a
minor number. `node` is the host label with the domain removed. `mig` marks a MIG instance,
on which GPU utilization is structurally absent rather than missing. `archived_nodes` records
the CPUs and memory each node granted, which are the denominators of CPU% and MEM%.

### gpu_scrapes and host_scrapes

One row per run, card (or node) and metric, covering the whole run. Sample `i` was taken at
`first_stamp + i * step`; all three values are stored so that a corrupt row fails a CHECK.
Readers rebuild each stamp from the row's own `first_stamp` and `step`, and refuse a run whose
rows are on another step than the request needs rather than relabel its samples.
`expected` counts stamps on the run's grid, padded so that an early end counts as missing, and
`arrived` counts stamps that hold a finite value. `min`, `max`, `sum`, `value_first` and
`value_last` are folded for coverage and pruning; reports read `job_metrics`. `encoding` is
`f4`, `f4z`, `f8`, `f8z` (deflated) or `gone` (pruned, distinct from NULL, which means never
collected); `f8` is used for delta counters, because 32-bit floats lose integer precision
above 2^24, and for a series that holds a finite value beyond the 32-bit range. The `series`
blob is little-endian and deflated with zlib so identical data rewrites identically, and NaN
marks a missing sample while 0 is a real idle reading. A reading that is not a finite
number, such as Prometheus's `+Inf`, is stored as missing. Host
series are keyed by node because a cgroup series has no UUID.

`units_version` is the units version of the collector that wrote the row; 1 is a row written
before NVLink values were stored in MB/s, 2 since. Readers multiply the `nvlink` values of
version 1 rows by 1073.741824, and read a stored `memtemp` of 0 as no data. Rows are never
rewritten.

### job_metrics

The summary values `sgpu scope` computes for each finished run, written when the job closes
and recomputed when its window is collected again. `level` is `job` (whole run), `gpu`
(`node/minor`), `node` (GPUs pooled per node) or `host` (cgroup fields).

`units_version` is the units version of the collector that wrote the row; 1 is a row written
before NVLink values were stored in MB/s, 2 since. Readers multiply the `nvlink` values of
version 1 rows by 1073.741824, and read a stored `memtemp` of 0 as no data. Rows are never
rewritten.

A version 1 job level `memtemp` mean for a job with GDDR and HBM cards included the GDDR
zeros, and correction when reading clears only an exact 0, so such a mean stays low.

`value` is the figure, already scaled. The collector computes it as `sgpu scope` does for a
finished run, not from the stored samples, and scope applies the units correction above. A `gpu` value
reduces the card's metric over the run by the metric's `reducer`: the mean for `avg` (most
metrics, such as utilization and power), the peak for `max` (`pwrmax`, `tempmax`, `mem` and `memtot`)
and the rise of the counter for `delta` (`energy`). A `node` or `job` value combines its
cards' values by the metric's `agg`: their mean for `mean`, each card counted once whatever
its samples, their highest for `max` and their sum for `sum`. `gmempct` is `mem` over `memtot`
of the same level and unit, as a percentage. A `host` value is the run's maximum of one cgroup
reading: `cpus` (CPUs granted), `total_time` (CPU seconds used), `used_memory` (peak resident
bytes) or `total_memory` (bytes granted). `value` is NULL when the answer was not a finite
number.

Where `[gpu] source` ranks jobstats ahead of the exporters, as it does by default, the values
of `duty` (or `duty_dcgm`), `mem` and `memtot` come from the job's jobstats summary when it
has one: each card's figure, and for a node or the job its cards' figures combined by the
same `agg`. See
[metrics.md](scope/metrics.md#4-reduction-time-then-gpus) for both reductions. The coverage
columns below play no part in `value`, so `total / samples` need not equal a mean.

`samples`, `expected`, `total`, `min`, `max`, `value_first`, `value_last`, `first_stamp` and
`last_stamp` describe the stored samples behind a value, folded from `gpu_scrapes`. A `gpu`
row takes them from the card that `archived_gpus` places at its node and minor number, and has
none when several cards share that place. A `node` row pools the cards of its node and a `job`
row pools every card: counts and totals add, `min` and `max` widen, and `value_first` and
`value_last` are NULL. A row without a stored series of its metric behind it has `samples` and
`expected` 0 and the other columns NULL: for example `pwrmax` and `tempmax`, which have no series of their own,
and a `host` row, whose cgroup fields are not series. Rows that an earlier collector wrote
have that empty coverage at the `gpu` and `node` levels whatever was stored, because it looked
their cards up by UUID; their values are right. See
[deployment.md](deployment.md#checking-archived-runs) to rewrite them.

A run stored before `tempmax` existed answers it from the `max` column of its `temp`
(or `temp_nvml`) rows, the highest stored sample at the archive step, so it can be a little
below the Prometheus peak. A row without stored samples has no such value and shows no peak:
a run too short for a stored series, and the `gpu` and `node` rows an earlier collector wrote.
Such a run still counts as collected, so the collector does not ask Prometheus for its peak
again. In a series read from the archive, `TEMPmax_C` repeats the stored `temp` samples, as a
live series does.

### Views

`job_metric_coverage`, `job_window_cover` and `job_quality` derive coverage and collection
state from the tables above, so a changed completeness rule needs no backfill. Views are
dropped and created again when a store is opened, so a stale definition is never kept.

## Sweep store (`sgpu sweep`)

### sweep_runs

One row per (run, partition) that was loaded, including failed runs, so that a missing run is
never read as a run that found nothing. `verdict_window` is the configured window, for example
`180m`.

### job_observations

One row per job per run that the sweep confirmed or considered. `label` is the sweep's
window-mean label and `verdict` the independent verification; a disagreement means the
evidence was marginal. `withheld` is non-empty when a guard withheld the verdict (for example
too few samples, or a job younger than the window). `qualified` and `gpu_qualified` are the
confirmed flags for the `wasteful` and `gpu-wasteful` labels. The allocation columns
(`timelimit_s`, `timelimit`, `cpus_alloc`, `mem_alloc_bytes`, `gpus_alloc`, `nodes`) come from
sacct's AllocTRES; zeros mean the lookup did not answer. `start_s`, `idle_now_s`,
`min_idle_s` and `idle_evidence` record the job's start time, the measured idle time up to
the newest sample, the required idle time, and why idle time was unknown when it was. The
kill stage compares `start_s` with Slurm's current start time and refuses a job that was
requeued or restarted. `jobid` is the id squeue displays (`%i`), `ARRAYID_INDEX` for an element
of a job array, and `jobid_raw` is the job's raw id (`%A`), the same as `jobid` for any other
job; it is empty when the squeue lookup did not answer and in rows loaded before the column
existed. The index `obs_jobid_raw` on it is created by the first writer that opens the store,
as the column is. `load-jobs` does not round or guess these values: a count or time that
is negative, a fraction, an infinity, NaN, a boolean or text, or a `qualified` or
`gpu_qualified` that is not `true` or `false`, fails the whole file, so nothing of it is stored
and it keeps its name.
The record keys `idle_rule`, `gpus_idle` and `idle_units` map to columns of the same names.
`idle_rule` is the rule used to confirm idle GPUs, `all` or `any`, and reads as `all` when
empty. `gpus_idle` is the number of the job's GPUs counted as idle, NULL when not counted.
`idle_units` (a JSON array of `node:gpu`) names those GPUs. A row loaded before these columns
existed, or from a file without these fields, has an empty `idle_rule`, a NULL `gpus_idle` and
an empty `idle_units`.
`sgpu sweep query job` shows the idle GPUs as `N/M` with the rule and the GPU names,
and the tables `latest`, `offenders` and `hist RUN` show the column `idle_gpus` as `N/M`
with `--full` and in `--csv`. `sgpu sweep query health` shows the rule of each run in
`--csv`, and in its table when a shown run used `any`.
A notice shows `N of M idle` in the GPUs cell of a job that uses part of its GPUs.
An absent count reads as 0, an absent time as NULL and an absent `gpu_qualified` as 0, as in
files written before those fields existed. The `action` column is not written and is kept only
so that existing stores and new ones have the same column order.

`job_kind` is the kind of the job, `cpu` or `gpu`, read from the Slurm records of its nodes.
`cpu_label` and `cpu_verdict` are the CPU tier names of the first and the second measurement,
or `no-data`. These three columns are TEXT, NOT NULL, with an empty string default.
`cpu_qualified` is the confirmation flag of the class `cpu-wasteful`: INTEGER, NOT NULL, with
default 0 and a CHECK that restricts it to 0 or 1. The index `obs_cpu_qualified` covers
(`cpu_qualified`, `observed_at`).
`cpu_busy_cores` is a nullable REAL: the upper bound of the busy cores of the job in the judged
window. `cpus_idle`, `cpu_idle_count` and `cpu_idle_s` are nullable INTEGER columns: the number
of CPUs proven idle, the `[sweep] cpu_idle_count` of the round, and the length in seconds of the
run in which each node of the job stayed below the wasteful CPU edge.
Each record key maps to the column of the same name. An absent text key reads as an empty
string, an absent `cpu_qualified` reads as 0, and the four nullable columns read as NULL. The
same holds for rows of a store made before the columns existed. Opening a store for writing
adds the columns and the index.
The loader requires text for the three text keys, a JSON boolean for `cpu_qualified`,
a finite number of 0 or more or null for `cpu_busy_cores`, and whole numbers of 0 or more
or null for `cpus_idle`, `cpu_idle_count` and `cpu_idle_s`. A malformed value refuses the
whole file. Loading the same record file again does not duplicate its observations or metrics.

### observation_sweep_metrics and observation_metrics

The window means the sweep classified on, in long form (one row per metric), and the verify
figures per unit and metric (`unit` is `host:gpu`).

### job_actions

One row per job run, action and, for email, what the notice was about, keyed by
`(jobid, start_s, action, source)`, where action is `kill` or `email`. `start_s` is the start
time Slurm reported for the run the decision was about, or 0 when it was not known: a requeued
job keeps its id and starts again, and Slurm reuses ids once its counter wraps, so the id alone
does not name one job. `status` is `planned` (decided,
not carried out), `skipped` (deliberately not carried out), `done` (carried out; for a kill,
Slurm showed the job CANCELLED or no longer listed it) or `failed`. For kills, `outcome`
refines it: `selected` (chosen in a dry run), `skipped`, `attempted` (scancel was started
but Slurm did not show the job canceled, or the round stopped after the row written before
it, so it may have been sent), `failed` (scancel could not run or refused) or
`confirmed`. For email, `outcome` is empty, or, with `status` `failed`, `sending` (the notice
was handed to the transport and the round stopped before its answer was recorded) or `unknown`
(the answer left delivery open, for example a timeout after the message was taken, or the
transport failed with an unexpected error while it had the notice, which also ends the batch).
Both count as a sent notice.
`target` is the address for email. For kill it is the exact scancel target, `ARRAYID_INDEX` for
an element of a job array and the job id otherwise, on the rows of a scancel and its answer
(including the row that settles it as not sent) and on a later round's row about that
scancel; on any other kill row it is the job id the
decision was about. `batch` groups the job rows of one
email message, and `detail` says what happened in words. `attempt` is a random id that one
scancel, or one notice sent for real, gives both to the row written before it and to the row of
its answer. For a kill, that first row is written before the final checks; when one of them
refuses, no scancel is sent, and the answer is a `skipped` row with outcome `skipped` and the
same id, which settles the attempt as not sent. Every other row, and every row written before
the column existed, has it empty. A kill row of a decision file that sets `repeats`, a later
row of a job run its round already decided, is not loaded: the first row of that run stands.
`jobid_raw` is the raw job id of the observation the decision was about, carried onto its
notice rows, or empty when the observation did not record one. The index `act_jobid_raw` on it
is created by the first writer that opens the store, as the column is.
`source` records what a notice was
about (`decided`, `killed`, `wasteful` or `gpu-wasteful`; empty for a kill), so that a warning
never satisfies the later notice about a cancellation. A notice about a canceled job is
recorded as `killed` whatever the round notified about, so the cancellation notice has a row of
its own beside an earlier warning or dry-run notice of the same run, and each keeps its own
delivery state: a delivered warning cannot hide a cancellation notice left `sending` or
`unknown`. A notice and a job are about the same job id when the `jobid` or `jobid_raw` of one
is the `jobid` or `jobid_raw` of the other, so an element of a job array is one job id whether
it was observed as `ARRAYID_INDEX` or as its raw id, while another element of the same array
is another job id. A record that names only one id of an element is matched under the other as
well when a stored observation or action of the same job, from any round, names both. A notice
covers a job when it was about the same run. A notice to the same user
about another run of the same job id covers it only when Slurm's accounting places both runs
in one job. `sacct -D -X -j JOBID -o Start,Restarts` lists every run of the id, and `Restarts`
counts up by one from each run of a job to the next, whatever the earlier run ended in
(`REQUEUED` after a preemption, `NODE_FAIL` after a node failure), while a new job on a reused
id starts again at 0. Taking the runs in order of start, the later run's lineage runs back from
its record while each record's count is one below the next, and ends at the record with
`Restarts` 0. The notice covers the job only when the earlier run's record is in that lineage.
A gap or a reset in the counts, or no record of either run, makes the job another one, and it
is told. When sacct cannot answer, the job is told too, and its notice record says that
accounting could not place it. SQL cannot ask sacct, so the queries leave out only what a
notice about the same run under the same `jobid` covers, and the rest, including a notice
under the other id of an array element, is decided where notices are chosen.
When either start time is 0, the user alone decides, as it does in a store from before
`start_s`. A `done` row is never overwritten by a row with the same
key that is not `done`. A kill's `done` row of a run whose start time is known is overwritten
only by an earlier `done` row, so the first confirmation of a cancellation keeps its `attempt`
id and time in whatever order record files are loaded, and a second confirmation of it, as
two rounds writing to different directories can record, never makes its notice due again. A
row whose cancellation or notice may have taken effect (outcome
`attempted`, `sending` or `unknown`) is overwritten only by a `done` row or by the answer of
the same attempt, which carries the same `attempt` id; a planned, skipped, older or unrelated
row never clears it, even one decided in the same second for the same batch. A definite answer
is never overwritten by the row its own attempt wrote before it. Any other row is overwritten by
one that may have taken effect,
and otherwise only by a row decided no earlier. Loading record files out of order, or one file
twice after its rename failed, therefore changes nothing that a later file recorded, except
that the earlier of two confirmations of one cancellation stands. The
decision files under the actions directory remain the append-only record of every round.

Older stores were keyed on `(jobid, action)` or `(jobid, start_s, action)`. The first writer to
open one, such as `load-jobs` or `load-actions`, rebuilds the table in one transaction with the
present key, keeping every row and creating the indexes again. A table without `start_s` gives
each row the start time of the observation it was decided on, or 0 when that observation is not
stored. A record file written before the change is matched to its observation the same way when
it is loaded. Read-only queries answer from an old store without rebuilding it, matching a
notice to a job by job id and user when it records no start times.

### sweep_health

The health snapshot of each (run, partition) and the gate's verdict. Raw counts are kept so
that a threshold can be applied again to stored rounds: `slurm_jobs` (squeue's count),
`classified_jobs` (jobs with series), `measured_jobs`, `no_data_jobs`, `wasteful_jobs`,
`qualified_jobs`, their GPU-only counterparts, `power_units` and `zero_power_units` (jobs that
report POWER_W, and those whose mean is under 5 W), and `power_gpus` and `zero_power_gpus`
(distinct GPUs that report POWER_W, and those whose own mean is under 5 W). The gate's dark
share is `zero_power_gpus` of `power_gpus`; both are NULL for a run recorded before GPUs were
counted. `healthy` is NULL until the gate has judged, and otherwise 0 or 1. `load-actions`
does not load a snapshot file whose `healthy` is anything but JSON `true`, `false` or `null`,
or one that the health gate refuses as malformed: a flag such as `identity_ok` that is not
`true` or `false`, a count that is not a whole number, 0 or more, counts that contradict each
other, such as more confirmed jobs than classified ones, or another field of the wrong type
(see [The health gate](sweep/admin.md#the-health-gate)). It names each such field
and leaves the file unloaded. The kill stage reads any other stored `healthy` value as
refused. `reasons` lists why it refused and
`notes` the checks that had no basis to run. `judged_labels` (comma-separated),
`problem_nodes` (a JSON object of node to reasons) and `silent_nodes` (a JSON array) keep what
the kill stage reads from the snapshot. `idle_rule` is the snapshot's rule for an idle GPU,
`all` or `any`; it is empty for a snapshot without the field and then reads as `all`.
`snapshot` keeps the whole snapshot file as JSON, so
that a round acting on a stored run judges the same evidence again as one acting on the
snapshot file. It is empty for a snapshot stored before the column was added, and the kill
stage cancels nothing on such a run.

The kind counters are `cpu_good_jobs`, `cpu_bad_jobs`, `cpu_small_jobs`, `cpu_candidates`,
`cpu_qualified_jobs`, `gpu_good_jobs`, `gpu_bad_jobs`, `good_jobs`, `bad_jobs` and
`kind_refused_jobs`. Each snapshot key maps to an INTEGER, NOT NULL column of the same name,
with default 0. `cpu_idle_count` is a nullable INTEGER, NULL when the round did not judge
CPU kind jobs. An absent counter reads as 0 and an absent `cpu_idle_count` reads as NULL.
Opening an older store for writing adds each column with these defaults.
A snapshot loaded again replaces the counters of its own run and partition only. Loading the
same snapshot again leaves the stored values unchanged.

### health_checks

One row for each check of each stored health snapshot, keyed by `(run_id, partition,
check_name)`, so that a check can be counted over many rounds. `scope` is `cluster` or
`partition`. `outcome` is `pass`, `refused`, `note` or `unchecked`. When a snapshot names a
check more than once, the row keeps the messages joined by a newline, in order, and the worst
outcome: `refused`, then `unchecked`, then `note`, then `pass`. `load-actions` replaces the rows
of a run and partition each time it loads the snapshot of that run and partition. A snapshot
without `checks` leaves no row. The index `checks_outcome` serves a count of one check by
outcome.

### round_health

The decision of one round, keyed by `run_id`: `healthy` is 0 or 1, `reasons` lists why the
round was refused, one for each line, and `unchecked` lists, comma-separated, the checks that
had no basis to run. `partitions_judged`, `partitions_refused`, `classified_jobs` and
`confirmed_jobs` are the counts of the round. `snapshot` keeps the whole round record as JSON.
`load-actions` loads a file whose name ends in `.round.json` and replaces the row of its run.
It does not load a record that the round gate refuses as malformed.

### repeat_offenders

A view that counts each job's confirmed observations, so a strike policy can change without a
migration. A job is a job ID and a start time: `start_s` is the start, or 0 when it is not
known, so two jobs that share a reused ID have a row each. Opening a store for writing
replaces a view from before `start_s`.
