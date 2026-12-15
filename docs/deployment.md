# Running sgpu on a schedule

This guide covers running the sweep rounds and the store collector from a source checkout,
with `scrontab` or `sbatch`. The scripts in `bin/` run unedited on any site: everything
site-specific comes from the tool's configuration, which `sgpu sweep config` and
`sgpu store config` print, or from the environment variables listed at the end. A deployment
made with `container/deploy.sh` runs the same scripts the same way.

## Before scheduling anything

1. Install sgpu into `.venv` in the checkout, or build the container image described in
   [container/README.md](../container/README.md). The image holds the files of the commit
   that `HEAD` names and nothing else, so commit a change before you build it; `build.sh`
   refuses a tree with uncommitted changes to the package. `bin/sweep/env.sh` and
   `bin/store/env.sh` use `.venv/bin/sgpu` when it exists and `container/sgpu-container`
   otherwise. A deployment made with `container/deploy.sh` holds the committed files of
   `bin/` and `container/` at `HEAD`, never the working tree's, and a `DEPLOYED` file that
   names that commit; `deploy.sh` refuses a tree with uncommitted or untracked files there
   unless `--ignore-uncommitted` is given. In a deployment the scripts use
   `container/sgpu-container` even when a `.venv` exists, so a deployment runs the image that
   `deploy.sh` checked. Set `SGPU_CMD` to use another command. Every install form works
   with the scripts: an editable install (`pip install -e .`), a wheel or another
   non-editable install into `.venv`, the container image, or another `sgpu` that
   `SGPU_CMD` names. Only an editable install finds the checkout's `configfiles/` by
   itself; the scripts name each file to sgpu, so the other forms read the same files.
2. Write the configuration. The scripts pick up `configfiles/scope.local.toml` or
   `configfiles/scope.toml`, `configfiles/sweep.toml`, `configfiles/sweep-enforce.toml`,
   `configfiles/sweep-email.toml` and `configfiles/store.toml` from the checkout, and name
   each one to sgpu through its variable or `--config`, unless you set the variable
   yourself. Check what resolved with `sgpu sweep config`, `sgpu store config` and
   `sgpu scope config`. With a non-editable install, run them with the scripts' variables
   set, for example `( . bin/sweep/env.sh && "$SGPU_CMD" scope config )`.
3. Create the log directories. Slurm opens a job's `--output` file before the job starts and
   does not create its directory, so a scheduled job whose log directory is missing fails
   without writing a word. These commands create the directories the examples below use, and
   print their paths:

   ```bash
   cd <checkout>
   ( . bin/sweep/env.sh && mkdir -p "$SGPU_SWEEP_BASE/logs" && echo "$SGPU_SWEEP_BASE/logs" )
   ( . bin/store/env.sh && mkdir -p "$BACKFILL_DIR/logs" && echo "$BACKFILL_DIR/logs" )
   ```

4. Choose where the jobs run. None of them needs a GPU. The scripts name no partition or
   account unless you set one, so Slurm applies its defaults. Set `SGPU_SLURM_PARTITION` and
   `SGPU_SLURM_ACCOUNT` for the scripts that call `sbatch`, and put `--partition` and
   `--account` on the `#SCRON` lines of a scrontab entry.
5. Run the rounds as a Slurm operator. `sgpu sweep` refuses to act for anyone Slurm does not
   list as an operator or administrator, and `sgpu sweep preflight` says so in one line.

The examples use these placeholders:

| placeholder | meaning |
|---|---|
| `<checkout>` | absolute path of the source checkout or deployment |
| `<sweep-output>` | what `sgpu sweep config path output` prints: the sweep's `[paths] base` |
| `<store-backfill>` | `$BACKFILL_DIR` after sourcing `bin/store/env.sh`: `sgpu store config path backfill`, or `<checkout>/out/store_backfill` when `[store] backfill_to` is unset |
| `<partition>` | a partition that accepts CPU-only jobs |
| `<account>` | the Slurm account to charge, where your site requires one |
| `<address>` | an email address that may receive rehearsal notices |

## Sweep rounds

A round has three stages. Each runs through its own wrapper and reads its own
configuration file:

| script | stage | configuration |
|---|---|---|
| `bin/sweep/sweep_run.sh [partition ...]` | measure: `sgpu sweep run --sweep`, after `sgpu sweep preflight` passes | `configfiles/sweep.toml` |
| `bin/sweep/enforce.sh [dry-run or execute]` | decide, and with `execute` cancel: `sgpu sweep run --kill` | `configfiles/sweep-enforce.toml` |
| `bin/sweep/email.sh [dry-run, test or execute]` | compose, and with `test` or `execute` send: `sgpu sweep run --email` | `configfiles/sweep-email.toml` |

`sweep_run.sh` tries `sgpu sweep preflight` up to three times, a minute apart, each bounded
at four minutes with SIGKILL 10 seconds later, and measures nothing if all three fail. With
no partition names it sweeps every partition `sweep.toml` lists. `enforce.sh --help` and
`email.sh --help` describe the modes.

`bin/sweep/act.sh [partition ...]` runs the three stages in order: the measurement, then
`enforce.sh` with no mode, which decides and records but cancels nothing, then `email.sh test`,
which sends every notice to the address in `TEST_EMAIL` and to nobody else. `act.sh` refuses
to start when `TEST_EMAIL` is unset. Each stage runs even when an earlier one failed, and the
exit status is 1 if any stage failed. `test` records its notices as planned rather than done,
so the same rehearsal notices arrive every round for as long as their jobs stay idle.

The `[paths]` directories are set once, in `bin/sweep/env.sh`, rather than in each stage's
configuration, so the three stages cannot drift onto different stores.

### No script arms the kill stage

sgpu 0.1.0 does not cancel jobs. `bin/sweep/enforce.sh execute` passes `--kill execute`, and
sgpu refuses it with exit status 2 before any Slurm command runs. Canceling is implemented and
tested against a faked Slurm, and a later release turns it on after a live test. In that
release the kill stage cancels a job only when both of these hold:

- `configfiles/sweep-enforce.toml` has a `[kill.only]` allowlist that names at least one
  partition, account or user. An empty allowlist permits nothing.
- The operator runs `bin/sweep/enforce.sh execute`, which passes `--kill execute`.

No script in `bin/` passes `execute` on its own. `sweep_run.sh` does not run the kill or
email stage at all, `act.sh` runs `enforce.sh` as a dry run and `email.sh` in `test` mode,
`submit.sh` submits `sweep_run.sh`, and `cron.sh` runs the round named on its scrontab line
with only the arguments written there. `tests/sweep/test_bin.py` checks the scripts for
this. To notify the users themselves, run `./bin/sweep/email.sh execute`, and schedule it
only as a deliberate decision.

### With scrontab

`bin/sweep/cron.sh` runs one round and dates its log. A first argument ending in `.sh` picks
the round, `sweep_run.sh` by default or `act.sh`, and any further arguments are partition
names passed to it.

scrontab keeps one job id for every run of an entry, so a `%j` log file would collect every
round ever run. `cron.sh` reads the path of the log Slurm opened, appends each day's rounds to
`sgpu-sweep-cron-<date>-<jobid>.out` beside it, and leaves a one-line index entry in the `%j`
file. Run by hand, with no log file to read, it runs the round on the terminal.

Edit the table with `scrontab -e`. A round that measures every two hours:

```
#SCRON --partition=<partition> --time=00:45:00 --cpus-per-task=4 --mem=4G
#SCRON --job-name=sgpu-sweep --open-mode=append
#SCRON --output=<sweep-output>/logs/sgpu-sweep-cron-%j.out
0 */2 * * * <checkout>/bin/sweep/cron.sh
```

Or, in place of that entry, a round that also decides and rehearses the notices. scrontab
does not pass on your login environment, so set `TEST_EMAIL` on the line itself:

```
#SCRON --partition=<partition> --time=00:45:00 --cpus-per-task=4 --mem=4G
#SCRON --job-name=sgpu-sweep-act --open-mode=append
#SCRON --output=<sweep-output>/logs/sgpu-sweep-cron-%j.out
0 */2 * * * TEST_EMAIL=<address> <checkout>/bin/sweep/cron.sh act.sh
```

Add `--account=<account>` to the first `#SCRON` line where your site needs it.
`--open-mode=append` matters on sites where Slurm truncates output files by default
(`JobFileAppend=0`), since every run of an entry reuses one `%j` file. The time limit is the
backstop for a hang that no signal can interrupt.

### With sbatch

`bin/sweep/submit.sh [partition ...]` submits one measuring round, `sweep_run.sh`, as a batch
job, and prints where its log will be:

```bash
SGPU_SLURM_PARTITION=<partition> <checkout>/bin/sweep/submit.sh
```

The job asks for 45 minutes, 4 CPUs and 4 GB, is named `sgpu-sweep`, and logs to
`SGPU_SLURM_LOGS`, or to `<sweep-output>/logs` when that is unset; `submit.sh` creates the
directory first. It submits with `--wrap` rather than submitting `sweep_run.sh` itself,
because Slurm runs a spooled copy of a submitted script, and that copy could not find
`env.sh` beside it. The command in `--wrap` quotes the path and each argument, so the job
runs `sweep_run.sh` with exactly the arguments given to `submit.sh`.

## Store collector

| script | what it does |
|---|---|
| `bin/store/cron_store.sh` | `sgpu store collect --since auto`, then copies: `sgpu store backup`, `sgpu sweep replicate`, and `sgpu store backup --touch-only` |
| `bin/store/backup.sh [options]` | `sgpu store backup` on its own, with any options passed through |
| `bin/store/fslatency.sh` | times five filesystem operations per directory, into a CSV |
| `bin/store/submit.sh [YYYY-MM ...]` | a backfill: one job array over the months named, else every month that overlaps the last 180 days |
| `bin/store/backfill.sh` | one slice of a backfill; the array runs it |
| `bin/store/merge.sh [YYYY-MM ...]` | folds a backfill's part files into the monthly shards, then refreshes identity columns |
| `bin/store/refresh.sh [YYYY-MM ...]` | refreshes identity columns from sacct |

### With scrontab

The collector, every two hours:

```
#SCRON --partition=<partition> --time=2:00:00 --cpus-per-task=2 --mem=4G
#SCRON --job-name=sgpu-store-cron --open-mode=append
#SCRON --output=<store-backfill>/logs/sgpu-store-cron-%j.out
15 */2 * * * <checkout>/bin/store/cron_store.sh
```

A collect takes every run that ended at least `[store] settle` before it starts, so a run
reaches the archive between `settle` and `settle` plus one interval after it ends. Collecting
more often makes the data fresher, at the cost of more sacct queries; the interval does not
have to match `[store] window`. The entry is offset from the sweep's so the two do not query
slurmdbd at the same moment. Its log is dated the same way as the sweep's, as
`sgpu-store-cron-<date>-<jobid>.out`. The lookback, `--since auto`, is asked of the archive,
so the round after an outage fills the gap.
That holds for a Prometheus outage too. A run with a failed or refused Prometheus request, or
with an answer that is not a result as the Prometheus HTTP API writes one (such as a `result`
that is an object or a string where a list of series belongs, or a series without its label
set or samples), is not recorded. A request lost on the way, by a timeout or a failed
connection, ends that run's requests, so a Prometheus that hangs costs one timeout per run. The
run that is not recorded is named with the error on stderr; the collect marks its window
partial and exits 1, and later rounds reach back to the oldest partial window, up to a week,
until a complete round covers it: one whose interval contains that window's and whose
partitions and metrics include its own. A collect of other partitions, or an earlier backfill
slice, does not.
An sacct line that is not one whole record, with more or fewer fields than sgpu asks for or a
field that is not in the form sacct prints, also leaves the window partial and the collect
exits 1: it names the job on stderr and stores the runs it could read. A run that fails in any
other way while it is fetched or stored is treated as a failed request: it is not recorded and
stays due, and the other runs are still collected. Only a shard that cannot be written, such as
a locked, full or read-only one, stops the collect.
The metrics a round asks for are the `[metrics] extended` lists of `scope.toml`, GPU and host
apart, and each run it stores records them; a report that asks a run for a metric outside its
lists measures it from Prometheus instead of reading it from the archive as missing. A round
skips a run it already holds only when the run's lists, or the samples it holds, include every
metric the round asks for. After a metric is added to `[metrics] extended`, the next rounds
collect again the runs of the windows they reach, and `sgpu store collect --month YYYY-MM`
does the same for an older month; until a run is collected again, reports measure the new
metric of that run from Prometheus. Collect an older month again only while Prometheus still
holds it: a run that Prometheus no longer holds keeps the samples and the lists stored for it,
its `expired_at` records when that was found, and each later collect of its window asks about
it again; reports measure its new metric from Prometheus, which no longer has it. A run that
Prometheus holds only in part is collected again from that part, which replaces the longer
series and figures stored for it. A
run stored before runs recorded their lists, including every run of a shard written by an
earlier collector, is read from the archive only for the metrics it holds. A report that asks
it for one it does not hold, such as GPU utilization on a MIG instance or a host series of a
node without the cgroup exporter, measures the run from Prometheus, which shows no samples
once Prometheus has dropped the run, and the first round over its window after an upgrade
collects it again. A round that records its metrics with their catalogs covers a partial
window of an earlier collector whatever that window's list names.
A partial window names the partitions it asked about. When one of them is later removed from
the cluster, no collect can ask about it again, so a collect of the remaining partitions does
not cover that window, and `--since auto` keeps reaching back to it until it is older than the
one-week cap. To end that sooner, run once, by hand,
`sgpu store collect --since auto --retired-partition <name>`: it collects as a scheduled round
does and also records `<name>` as covered. It refuses a partition that sinfo still lists.
A run that Prometheus answers with no GPU samples is recorded as having none and
is not asked about again. When an earlier collection stored samples for that run, they are
deleted only while Prometheus still holds the run's window; otherwise they are kept with the
markers of the collection that stored them (see
[store-schema.md](store-schema.md#archived_jobs)). The collect names each such run and counts
both kinds in its last line. After the collect, the copies run, each bounded by
`REPLICATE_TIMEOUT`, and a failed copy never fails the round. The last copy step only
refreshes the dates of the copies and of their records, so they are not purged on filesystems
that delete files by age even when a full copy did not finish. A refreshed date never makes
an outdated copy current; see below. `REPLICATE=0` turns the copies off.
Keep `COLLECT_FOR` plus two times `REPLICATE_TIMEOUT` plus `TOUCH_TIMEOUT` at least
5 minutes below the Slurm time limit. The margin covers the 60 seconds that each of the
three copy steps can run past its limit before it is killed, the wait for the deploy lock
(up to 10 seconds plus `SGPU_LOCK_PROBE_SECONDS`) and the lock test of the collect.
When set, `COLLECT_FOR` passes that duration to collect as
`--for`; a collect that stops at its deadline with status 75 still runs the copy steps, and
`cron_store.sh` exits 75. When empty, the collect runs without `--for`.

A separate backup, for example once a day:

```
#SCRON --partition=<partition> --time=2:00:00 --cpus-per-task=1 --mem=4G
#SCRON --job-name=sgpu-store-backup --open-mode=append
#SCRON --output=<store-backfill>/logs/sgpu-store-backup-%j.out
30 3 * * * <checkout>/bin/store/backup.sh
```

`sgpu store backup` copies each monthly shard to every `read` location in
`[[store.location]]`, skipping shards whose copy is already current, and does not take the
collector's lock. Readers use those locations as copies of the archive. A reader whose copy
stops answering after it found a run reads that run from another copy only when that copy
holds the metrics, step and span the request needs; otherwise it measures the run from
Prometheus. With no `read`
location it copies into `<archive>/backup`, on the same filesystem as the archive,
which does not protect against losing that filesystem. List at least one location on a
different filesystem. `--into DIR` copies into that one directory instead. A target that is
the archive directory itself under any name, through `..`, a symbolic link or a bind mount, is
refused with exit status 2 before anything is copied: a snapshot renamed over its own shard
would lose whatever the collector commits after the snapshot. A destination that is its shard
through a hard link fails the same way, for that shard alone.

Each copy is written to a staging file beside its destination and verified there, on every
route: SQLite's `quick_check` reads the whole copy, which on another filesystem costs one
read of the copy and none of the shard, and a row count must match the one read from the
snapshot that was copied, not from the live shard. So a shard that still counts right but has
a damaged page is not copied. Only a copy that verified is renamed over the previous one, so a
shard that fails to copy, or whose copy does not verify, keeps its previous copy, and the
next backup copies it again. A later backup removes a staging file that a killed backup left
behind, once that file is 12 hours old. `sgpu store backup --all` copies every shard again,
current or not.

A live shard is copied with SQLite's backup API, which waits while a writer holds the shard's
lock and starts over when the shard changes. `--timeout SECONDS`, default 1800, bounds that
snapshot for each shard, lock waits included. A snapshot that runs out of time is abandoned:
its staging file is removed, the previous copy is kept, the shard counts as failed, and the
next backup copies it again. `sgpu sweep replicate --timeout SECONDS` bounds the snapshot of
the sweep store for each replica the same way. The deadline covers the snapshot alone. The
byte copy of a quiescent shard, the byte copy of a snapshot to another filesystem, and the
`quick_check` of each copy are not bounded by it; a filesystem that hangs during those holds
the command until something outside it, such as `timeout` or the job's time limit, ends it.

SIGTERM, from `timeout` or from Slurm at the end of a job, stops either command cleanly: the
copy under way is abandoned, its staging file is removed and its destination keeps what it
held, and the command exits with status 143. A copy blocked inside one filesystem call takes
the signal only when that call returns. SIGKILL, or a crash, leaves the staging file behind,
and a later backup removes it once it is 12 hours old.

`cron_store.sh` runs `sgpu store backup` and `sgpu sweep replicate` each under
`timeout REPLICATE_TIMEOUT`, and passes each a `--timeout` of `REPLICATE_TIMEOUT` less 5
minutes, or less a quarter of it when that is shorter (1500 seconds for the default 1800),
so that a snapshot stuck on a lock gives up on its own before `timeout` signals the command.
The deadline is per snapshot and `REPLICATE_TIMEOUT` is per command, so with several live
shards the outer bound can still come first; SIGTERM then cleans up as above. A command still
running 60 seconds after SIGTERM, such as one blocked inside a filesystem call, gets SIGKILL,
and the round goes on without waiting for it; its staging file stays until a later backup
removes it.

Whether a copy is current is read from a record written beside it, `<shard>.source`, once
that copy has verified, and never from a file date. The record names the shard's real path,
size, modification time and SQLite change counter as they were when the copy began, and the
inode and size of the copy itself. A shard is skipped only while all of these still match, so
`--touch-only` cannot make an outdated copy current. A shard that changed during its copy, a
copy that failed or did not verify, and a copy that something else replaced are all copied
again by the next backup. A copy with no record, such as one made by an earlier release, is
copied again once.

Filesystem latency, every 15 minutes:

```
#SCRON --partition=<partition> --time=00:15:00 --cpus-per-task=1 --mem=1G
#SCRON --job-name=sgpu-fslatency --open-mode=append
#SCRON --output=<store-backfill>/logs/sgpu-fslatency-%j.out
*/15 * * * * FS_PROBE_PATHS="<dir> <dir>" <checkout>/bin/store/fslatency.sh
```

`fslatency.sh` times `stat`, `flock`, fcntl byte-range locks, a locked SQLite write and a
10 MiB synced write in each directory of `FS_PROBE_PATHS`, and appends one row per probe to
`FSLATENCY_CSV`. There is no built-in list: name the filesystems you care about, such as the
one holding the archive, a scratch filesystem, and node-local disk for comparison. Each word
of `FS_PROBE_PATHS` is expanded as a shell wildcard pattern, so `/scratch/lab*` names every
directory that matches it, and a word that matches nothing is used as written. Each probe
writes only inside its own `.fsprobe-<host>-<pid>` directory, so name the directory that
holds the archive rather than the archive directory itself. A probe that misses
`PROBE_TIMEOUT` (20 seconds by default) is recorded as a timeout and abandoned: each probe
runs in a process group of its own, and the whole group is sent SIGKILL. All the work on one
path, with its directory check and the removal of stale probe directories, runs in a session
of its own and is abandoned after six times `PROBE_TIMEOUT` (two minutes by default): every
process in the session is sent SIGTERM, and SIGKILL 2 seconds later, but none is waited on,
the temporary files of its probes are removed, and each probe it did not finish is recorded
as a timeout. A sweep therefore takes at most two minutes and two seconds per path plus a few
seconds, so the 15-minute slot above fits up to 7 paths. When the sweep itself gets SIGTERM,
SIGINT or SIGHUP, it stops the work on the path under way the same way, removes that path's
temporary files and exits 143, 130 or 129, without appending that path's rows. Writing
`FSLATENCY_CSV` (by default `out/fslatency/latency.csv` in the checkout) and the temporary
files in `TMPDIR` is outside that bound, so keep both off the filesystems you probe.
The sweep exits 1, without its `wrote` line, when it cannot write the header of
`FSLATENCY_CSV`, a temporary file in `TMPDIR`, or the rows of a path. A header it cannot
write stops it before any probe. Rows it measured but could not append stay in `TMPDIR`, and
it names the file. Every row, a timeout included, is quoted as CSV, so a path with a comma or
a double quote stays one field. A path that holds a line break is not measured, since one row
of the CSV cannot hold it, and the sweep then exits 1 as well.
`fslatency.sh --summary --since 24h` prints count, median, 95th percentile, maximum and
failures per path and probe; the failures column is the one that shows an intermittent fault.
`--since` takes a whole number followed by `s`, `m`, `h` or `d`; the summary refuses any other
value, or none, with exit status 2, and without `--since` it reads every row.

### Backfill with sbatch

A backfill fills the archive for months that were never collected, as one job array with
one task per slice of a month. Each slice writes its own SQLite part file, so slices never
wait for each other. Print the plan first:

```bash
DRY=1 <checkout>/bin/store/submit.sh 2026-07
PARTITION=<partition> <checkout>/bin/store/submit.sh
```

With no months, `submit.sh` covers every month that overlaps the last 180 days. That is a
fixed window, not the accounting retention, which each site sets (`PurgeJobAfter` in
`slurmdbd.conf`). To backfill months older than 180 days, name them; sacct must still hold
their jobs. Parts go to `[store] parts_to`, which defaults to a directory beside the archive.
`sgpu store collect --out` checks the lock service of the parts directory before it writes.
Before submitting, `submit.sh`:

- creates a directory of its own in `BACKFILL_DIR`, `submit-<time>.<random>`, so two
  submissions in the same second never share or overwrite each other's files;
- copies `backfill.sh` into that directory as a frozen snapshot, so editing the checkout
  cannot change a running task, and refuses to submit if the snapshot does not parse;
- writes a manifest, `parts.tsv`, into that directory, which maps each array index to a
  month, slice and part file.

Each task stops cleanly before its time limit. `submit.sh` gives each task `--for` of `TIME`
less a margin of a tenth of `TIME`, kept between 5 and 30 minutes. `TIME` takes the forms
`sbatch --time` documents: minutes, minutes:seconds, hours:minutes:seconds, days-hours,
days-hours:minutes and days-hours:minutes:seconds, so `1-00` and `1-00:00` are both one
day. `submit.sh` refuses any other value before it writes anything, and refuses a `TIME`
of 0, which asks Slurm for no limit and so leaves no deadline. The task also reads its
job's actual end time with `scontrol`, bounded by `SCONTROL_TIMEOUT`, so that a time limit
changed with `scontrol` takes effect, and stops at whichever comes first: the `--for` it was
given, counted from its start, or that end time less a tenth of the time left, kept between
5 and 30 minutes. The startup stagger and the time spent on setup count against that
deadline. When less than a minute would be left, the task stops without collecting.
`sgpu store collect --for` checks the deadline before each run, so a run in progress is
never cut off; the runs not reached stay due, the window is recorded as partial, and the
collect exits 75 (1 when a run or an sacct slice failed). A task stopped at the deadline
with work left exits successfully so that later passes still run. Only a pass that finished
its slice leaves a `.done` file beside its part: `sgpu store collect --out` removes that
marker as it takes the part's lock, `<part>.lock`, and writes it back, still holding the
lock, only when it exits 0. A later pass that fails or stops at its deadline therefore
leaves the part unmarked until a pass finishes it. `PASSES`
queues further passes over the same slices, each task waiting for the same index in the
previous pass, and `AFTER` attaches new passes to an array already running.
`sbatch --parsable` answers with the job id, followed by `;` and the cluster when it chose
one, as with `SBATCH_CLUSTERS` or `SLURM_CLUSTERS` set, and `AFTER` takes the same form;
quote it, since `;` ends a shell command: `AFTER='12345;clusterA'`. `submit.sh` refuses any
other `AFTER` with status 2 before it makes anything. It chains each pass on the job id
alone, sends every pass to the cluster of the job it waits for with `--clusters` once that
cluster is known, from `AFTER` or from the first answer, and prints `squeue` and `scancel`
commands that name it with `-M`. Those commands name the arrays of this submission by job id,
never by job name or user: every backfill has the same job name, so `scancel -n` would also
cancel another submission's arrays. Any other answer, or a pass that `sbatch` puts on another
cluster, stops the submission with status 1 before the next pass, and the passes already
submitted stay queued. Each task first
waits its index modulo 12 times `STAGGER` seconds (15 by default), so the tasks' sacct
queries do not reach slurmdbd together.
`MANIFEST` and `TASKS` split one manifest across partitions:

```bash
MANIFEST=<manifest> TASKS=1-5 PARTITION=<partition> <checkout>/bin/store/submit.sh
MANIFEST=<manifest> TASKS=6-34 PARTITION=<other-partition> <checkout>/bin/store/submit.sh
```

When the array has finished, fold the parts into the shards:

```bash
<checkout>/bin/store/merge.sh
```

`merge.sh` runs `sgpu store merge --parts "$SGPU_STORE_PARTS"`, then refreshes identity
columns for the months named on its command line, else for every month that overlaps the
last 210 days. That reaches 30 days past the default window of `submit.sh`, so a month a
default backfill touched is refreshed even near its edge. Name any older month a backfill
reached, as far back as sacct still holds its jobs. It skips the refresh when the merge failed,
since a refresh over a half-folded archive would report success for months the merge never
reached; both halves can be run again safely. The merge takes each part's lock before it
reads the part's `.done` marker, and holds it while it folds and, with `--delete`, removes
the part. A part whose lock a collect holds, or that has no marker, is left for the next
merge and never deleted. Each part is folded in one transaction, so a
merge that fails or is killed part way leaves the shard as it was before that part, with no
run marked collected whose samples did not arrive. The merge leaves the part files in place,
so a later run folds them again; move them aside once a merge has succeeded.

`refresh.sh` fills identity columns from sacct alone, for a column added after runs were
archived. `refresh.sh --help` shows an sbatch line for it.

`sgpu store collect`, `merge` and `refresh-identity` each hold the archive's writer lock,
`.collect.lock` in the archive directory, while they write, and refuse to start while another
holds it, because with SQLite locking off two writers can corrupt a shard. A merge or refresh
that starts during a collect stops with status 2; run it again when the collect has
finished. A collect with `--out` holds only its part's lock, and a merge skips a part whose
lock is held without waiting for it. Their dry runs take no archive lock and write nothing. A
merge's dry run tries each part's lock without waiting and lets it go at once, so it reports a
part that a collect is writing, or whose lock it cannot open, as the merge would. None of them
writes into a location configured `access = "read"`.

### Checking archived runs

`sgpu store verify JOBID ...` fetches each job from Prometheus and compares it with what the
archive holds, sample by sample and figure by figure, on the archive's step. It prints one
line per job and exits 0 only when every job named passes: sacct, the archive and the
endpoint all hold it, at least one of its values was compared, none differs, and the archive
holds no sample the endpoint lacks. A live value that is not a finite number, such as
`+Inf`, counts as missing, as the archive stores it. The archive marks a missing value only
as NULL or NaN, so a stored value that is not a finite number, such as an infinity, is
invalid: it counts as a difference, and the job's line names it. A job that one of the three
does not hold, or whose archived series are empty while the endpoint has samples, makes the
command exit 1 whatever the other jobs show, and the command names each job that did not
pass. Run it only on runs that Prometheus still holds.

Shards written by an earlier collector hold the `gpu` and `node` figures of `job_metrics` with
`samples` and `expected` 0 and no other coverage, though their values are right; see
[store-schema.md](store-schema.md#job_metrics). No sgpu command reads these columns, so
scope, view and report show the same with or without a repair, and `gpu_scrapes` holds the
same counts for each card. `refresh-identity` does not rewrite them. To rewrite them for the
runs of one month, list those runs, collect them again into a part file in `[store] parts_to`
and fold it in. The collect marks the part finished when it exits 0:

```bash
ARCHIVE=$(sgpu store config path archive)
PARTS=$(sgpu store config path parts)
sqlite3 -readonly "$ARCHIVE/series-2026-08.sqlite3" "SELECT jobid_raw FROM job_metrics
  WHERE level = 'node' GROUP BY cluster, jobid_raw, run_start HAVING MAX(samples) = 0" > jobs.txt
sgpu store collect --jobs jobs.txt --month 2026-08 --out "$PARTS/01-2026-08-1.sqlite3"
sgpu store merge --parts "$PARTS"
```

The merge replaces each run's cards, samples and figures with the part's, so list only runs
that started inside Prometheus's retention: for a run that started earlier, the part would
hold fewer samples than the shard. Nothing checks this for a run that Prometheus answers with
samples: the check of the run's window is made only for a run answered with none, so a part
collected from the part of a run that Prometheus still holds replaces the longer series and
the figures the shard holds for it, and leaves its `expired_at` empty. `sgpu scope probe`
shows how far back Prometheus holds data; list only runs that started after that, with a
margin for the retention that passes before the merge. A run that Prometheus answers with no
GPU samples is stored in the part without samples, and the part records whether Prometheus
still held the run's window. If it did, the answer is authoritative and the merge deletes the
run's cards, samples and figures from the shard. If it did not, the merge keeps the rows the
shard held for the run, with the `series_at` and `metrics` of the collection that stored them,
and sets `expired_at`. The merge line counts the runs of each kind.

## Stores on NFS

Keep all locks on for an archive, a sweep store or backfill parts on NFS when the
server provides a filesystem whose lock service works between hosts. A primary that
several commands open keeps its locks. `SGPU_NOLOCK_PATHS` and the `nolock` keys are
only for read-only copies or one writer with no other open connection.

In tests on two NFS version 3 targets with locks on, `flock`, fcntl locks and SQLite
excluded writers between two hosts in every case. Two writers each committed 1000
transactions, leaving 2000 rows with integrity checks reporting ok. Locks were freed
in less than 1 second after SIGKILL of their holder, and no reported transaction was
lost after SIGKILL of a writer. Contention was slower on one target.

These tests did not measure a lock service that stops answering during a run, lock
state after server failover, or node, server or power failure. NFS version 3 locks
live on the server; a client does not detect lock state lost during failover.
With `local_lock=flock`, `local_lock=posix` or `local_lock=all`, other hosts do not
see the locks.

Check the mount options on both hosts as in [the deploy lock](#the-deploy-lock).
Use a new file of your own in the store's filesystem, never a store lock file.
On the first host:

```bash
touch <file>
flock -x <file> -c 'sleep 60'
```

While that lock is held, on the second host:

```bash
flock -n -s <file> -c true; echo $?
```

It must print 1. Remove `<file>` after the first command ends. A result of 0 means
the hosts do not share locks; keep the primary on a filesystem whose lock service
works between hosts.

The writer's lock check and refusal are described under
[`SGPU_LOCK_PROBE_SECONDS`](configuration.md#environment-variables). After a
refusal nothing was written, so the next run goes on from the stored state.
The script deadline and exit status are described in [the deploy lock](#the-deploy-lock).

## Example: the Kempner AI cluster

The Kempner AI cluster is part of the FAS RC Cannon cluster. What differs from the generic
setup above:

- The Kempner GPU partitions do not accept jobs that request no GPU, and none of these jobs
  needs one, so run them in a CPU partition such as `shared`.
- Keep the archive, the sweep store and backfill part files on a filesystem whose lock
  service works between hosts, with all locks on. NFS can hold these stores when its
  server's lock service passes the two-host check above. Logs and round artifacts are
  appends and can live on netscratch.
- The site's Apptainer configuration binds `/n` into every container, so a deployment
  that uses the container image needs no `SGPU_CONTAINER_BINDS` for lab storage.
- `bin/health/fs_health.sh` was written for these filesystems. List the Lustre and VAST
  mounts your configuration uses in `[health] storage_paths`.

With `<lab-account>` for your lab's Slurm account, which you can leave out to charge your
default account:

```
#SCRON --partition=shared --account=<lab-account> --time=00:45:00 --cpus-per-task=4 --mem=4G
#SCRON --job-name=sgpu-sweep --open-mode=append
#SCRON --output=<sweep-output>/logs/sgpu-sweep-cron-%j.out
0 */2 * * * <checkout>/bin/sweep/cron.sh kempner_h100 kempner

#SCRON --partition=shared --account=<lab-account> --time=2:00:00 --cpus-per-task=2 --mem=4G
#SCRON --job-name=sgpu-store-cron --open-mode=append
#SCRON --output=<store-backfill>/logs/sgpu-store-cron-%j.out
15 */2 * * * <checkout>/bin/store/cron_store.sh

#SCRON --partition=shared --account=<lab-account> --time=00:15:00 --cpus-per-task=1 --mem=1G
#SCRON --job-name=sgpu-fslatency --open-mode=append
#SCRON --output=<store-backfill>/logs/sgpu-fslatency-%j.out
*/15 * * * * FS_PROBE_PATHS="<lustre-lab-dir> <netscratch-lab-dir> /scratch" <checkout>/bin/store/fslatency.sh
```

And from a shell:

```bash
SGPU_SLURM_PARTITION=shared SGPU_SLURM_ACCOUNT=<lab-account> <checkout>/bin/sweep/submit.sh kempner_h100
PARTITION=shared ACCOUNT=<lab-account> DRY=1 <checkout>/bin/store/submit.sh 2026-07
SGPU_SUPPORT_CONTACT=<support-address> <checkout>/bin/health/fs_health.sh --mine
```

## The deploy lock

`container/deploy.sh` takes an exclusive lock on `<deployment>/.deploy.lock` with `flock`
before it writes `DEPLOYING`, and holds it until it exits. `bin/*/env.sh` and
`container/sgpu-container` hold a shared lock on the same file for as long as they run. A
second deploy into the same directory says that another deploy is under way, changes nothing
and exits 2. A deploy that finds scripts running waits for them, at most 60 seconds or the
seconds its `--wait` option gives, and otherwise changes nothing and exits 2. A script started
while a deploy holds the lock waits at most 10 seconds, then refuses. When `flock` cannot take
the lock for any other reason, the deploy deploys nothing and exits 1, and the scripts run
nothing. The lock file stays in the deployment.
[container/README.md](../container/README.md#the-deploy-lock) says what to do when long jobs
keep a deploy out, and when a lock is left by a process that cannot end.

Each `flock` call has a deadline of its lock wait plus `SGPU_LOCK_PROBE_SECONDS`, which
defaults to 15 seconds. The variable accepts digits with an optional decimal part, such as
`0.5`; zero disables the deadline, and any other value is refused. `timeout` sends SIGKILL
when the deadline expires. GNU coreutils reports that as status 137, and other `timeout`
implementations can report 124; either status means the lock service did not answer. The
script then closes its lock descriptor and runs nothing, or the deploy deploys nothing, with
exit status 1. A successful lock belongs to the script's open descriptor and stays held until
the script ends, not just until the `flock` process ends.

The lock keeps deploys and scripts apart only when every host that runs either one sees the
others' locks: the deploy runs on a login node and the rounds on compute nodes. So the
filesystem that holds the deployment must give `flock` locks across hosts.

- NFS: the Linux client sends a `flock` lock to the server, so other clients see it, unless the
  mount has `local_lock=flock`, `local_lock=posix` or `local_lock=all`, where other hosts
  do not see the locks.
- Lustre: only a client mounted with the `flock` option sends it to the servers. With
  `localflock` each node sees only its own locks, and with `noflock` `flock` fails, so
  `deploy.sh` and every script in the deployment refuse.

Check the mount options on the host you deploy from and on a compute node that runs the
rounds:

```bash
findmnt -n -o FSTYPE,OPTIONS -T <deployment>
```

Then check that a lock taken on one host stops one on another. Use a new file of your own
on the same filesystem, never `.deploy.lock` itself. On the host you deploy from:

```bash
touch <file>
flock -x <file> -c 'sleep 60'
```

Meanwhile, on a compute node that runs the rounds:

```bash
flock -n -s <file> -c true; echo $?
```

It must print 1 while the first `flock` runs; remove `<file>` afterwards. When it prints 0,
the hosts do not share locks on that filesystem: put the deployment on one that does, or
deploy only while no script runs from it.

## Environment variables

Every variable the scripts read. A variable that is set but empty counts as unset.

### Every script in `bin/sweep` and `bin/store`

| variable | default | meaning |
|---|---|---|
| `SGPU_CMD` | `<checkout>/container/sgpu-container` when `<checkout>/DEPLOYED` exists; otherwise `<checkout>/.venv/bin/sgpu` when it exists, else `<checkout>/container/sgpu-container` when it exists, else `<checkout>/.venv/bin/sgpu` | the sgpu command the scripts run |
| `SGPU_LOCK_PROBE_SECONDS` | `15` | seconds added to each deploy lock wait before its deadline; digits with an optional decimal part, zero disables the deadline; also read by `container/sgpu-container` and `container/deploy.sh` |

`env.sh` always sets `SGPU_ROOT` to the checkout, from its own location, whatever the
environment says. When `SGPU_CMD` is unset and `<checkout>/DEPLOYED` exists but is not a
regular file, such as a directory or a symbolic link, `env.sh` says so and returns 1, and the
script that sourced it stops with exit status 1. It does the same, whether or not `SGPU_CMD`
is set, while `<checkout>/DEPLOYING` exists: `container/deploy.sh` writes that file before it
changes a deployment and removes it only after it has written `DEPLOYED`, so a deploy that did
not finish leaves scripts that refuse to run. Deploy again to clear it.

A deploy and a script never run in one deployment at once, and neither do two deploys: see
[The deploy lock](#the-deploy-lock). In a deployment, `env.sh` takes a shared lock on
`<deployment>/.deploy.lock` before it checks `DEPLOYING` and holds it until the script ends;
it waits at most 10 seconds for a deploy under way, and then says so and returns 1. It also
returns 1 when the deployment's `.deploy.lock` is not a regular file it can read, and when
`flock` cannot take the lock. The scripts therefore need `flock` from util-linux on every
host that runs them from a deployment, plus `awk` and GNU coreutils `timeout` for the
lock service deadline.

`env.sh` asks sgpu for each sweep path that the environment does not already set. If sgpu
cannot resolve one, for example because `SGPU_SWEEP_CONFIG` names a missing or malformed
file, sgpu's error is printed, `env.sh` exports none of the three paths and returns 1, and
the wrapper that sourced it stops with exit status 1 before any stage runs. `enforce.sh` and
`email.sh` answer `--help`, and refuse an unknown mode word, before they read any
configuration.

`bin/store/env.sh` does the same for `SGPU_STORE_PARTS` and `BACKFILL_DIR`. If sgpu cannot
resolve one, for example because `SGPU_STORE_CONFIG` names a missing or malformed file, sgpu's
error is printed, `env.sh` exports neither and returns 1, and the script that sourced it stops
with exit status 1 before it creates or submits anything. `BACKFILL_DIR` falls back to
`<checkout>/out/store_backfill` only when sgpu answers that `[store] backfill_to` is unset.
`fslatency.sh` asks sgpu for neither path, so it measures the filesystems even when the store
configuration or sgpu does not work.

### Sweep scripts

| variable | default | meaning |
|---|---|---|
| `SGPU_SWEEP_CONFIG` | `<checkout>/configfiles/sweep.toml`, else `<checkout>/sweep.toml`, whichever exists first; otherwise sgpu's own search | the round's configuration file |
| `SGPU_SCOPE_CONFIG` | the first of `<checkout>/configfiles/scope.local.toml`, `<checkout>/configfiles/scope.toml`, `<checkout>/scope.local.toml` and `<checkout>/scope.toml` that exists, the order `sgpu scope` searches a checkout in; otherwise sgpu's own search | the measurement configuration: endpoint, labels and thresholds |
| `SGPU_SWEEP_BASE` | `sgpu sweep config path output` | `[paths] base`: round artifacts and, under `logs/`, the job logs |
| `SGPU_SWEEP_DB` | `sgpu sweep config path store` | `[paths] db`: the sweep store |
| `SGPU_SWEEP_DB_REPLICAS` | `sgpu sweep config path replicas` | `[paths] db_replicas`: copies of the sweep store |
| `SGPU_SWEEP_ENFORCE_CONFIG` | `<checkout>/configfiles/sweep-enforce.toml` | `enforce.sh`: the kill stage's configuration |
| `SGPU_SWEEP_EMAIL_CONFIG` | `<checkout>/configfiles/sweep-email.toml` | `email.sh`: the notify stage's configuration |
| `TEST_EMAIL` | none; required by `act.sh` and by `email.sh test` | the one address that receives every notice in test mode. `email.sh` passes it to sgpu as `SGPU_SWEEP_MAIL_TEST_EMAIL`, and `act.sh` passes it to `email.sh` alone |
| `SGPU_SLURM_PARTITION` | unset: no `--partition` | `submit.sh`: the job's partition |
| `SGPU_SLURM_ACCOUNT` | unset: no `--account` | `submit.sh`: the job's account |
| `SGPU_SLURM_LOGS` | `<sweep-output>/logs` | `submit.sh`: the job log's directory |

### Store scripts

| variable | default | meaning |
|---|---|---|
| `SGPU_STORE_CONFIG` | `<checkout>/configfiles/store.toml`, else `<checkout>/store.toml`, whichever exists first; otherwise sgpu's own search | the store's configuration file |
| `SGPU_SCOPE_CONFIG` | as for the sweep scripts | the measurement configuration: endpoint, sampling period and `[store]` locations |
| `SGPU_SWEEP_CONFIG` | as for the sweep scripts | `cron_store.sh`: the sweep configuration that `sgpu sweep replicate` reads, which names the sweep store and its replicas |
| `SGPU_STORE_PARTS` | `sgpu store config path parts` | where a backfill writes part files |
| `BACKFILL_DIR` | `sgpu store config path backfill`, else `<checkout>/out/store_backfill` | backfill manifests, script snapshots and logs |
| `SGPU_PYTHON` | `<checkout>/.venv/bin/python` when it exists, else `python3` on `PATH` | the Python that runs `fs_probe.py`, which needs only the standard library |
| `FS_PROBE_PATHS` | none; `fslatency.sh` refuses to measure without it | directories to probe, separated by spaces; each word is expanded as a shell wildcard pattern |
| `PROBE_TIMEOUT` | `20` | seconds one filesystem probe may take |
| `FSLATENCY_CSV` | `<checkout>/out/fslatency/latency.csv` | the latency CSV |
| `SINCE` | `auto` | `cron_store.sh`: how far back to collect; `auto` asks the archive |
| `COLLECT_FOR` | empty | `cron_store.sh`: collect duration passed as `--for`; empty leaves it unset |
| `REPLICATE` | `1` | `cron_store.sh`: `0` skips the copies after a collect |
| `REPLICATE_TIMEOUT` | `1800` | `cron_store.sh`: whole seconds each copy command may take; each snapshot gets this less 5 minutes, or less a quarter when that is shorter. A value that is not whole seconds above 0 skips the copies |
| `TOUCH_TIMEOUT` | `300` | `cron_store.sh`: seconds the copy-date refresh may take |
| `PARTS` | `$SGPU_STORE_PARTS` | `merge.sh`: the part files to fold |
| `SACCT_TIMEOUT` | `400` in `merge.sh`, `600` in `backfill.sh` | seconds one sacct query may take |
| `EXTRA` | none | `refresh.sh`: further `sgpu store refresh-identity` flags, such as `--dry-run` |
| `PARTITION` | `SGPU_SLURM_PARTITION`, else unset: no `--partition` | `submit.sh`: the array's partition |
| `ACCOUNT` | `SGPU_SLURM_ACCOUNT`, else unset: no `--account` | `submit.sh`: the array's account |
| `TIME` | `12:00:00` | `submit.sh`: each task's time limit as minutes, minutes:seconds, hours:minutes:seconds, days-hours, days-hours:minutes or days-hours:minutes:seconds, and not 0 |
| `JOB_NAME` | `sgpu-store-backfill` | `submit.sh`: the array's job name |
| `CONCURRENCY` | unset: no limit | `submit.sh`: most tasks running at once |
| `PASSES` | `1` | `submit.sh`: passes over the same slices, a whole number from 1 to 100; any other value is refused with status 2 before anything is made |
| `ONLY_PARTITION` | unset: every partition in `store.toml` | `submit.sh`: partitions to collect, separated by spaces; globs are matched against sinfo |
| `AFTER` | unset | `submit.sh`: an array job id, with `;` and its cluster when `sbatch` named one, whose matching tasks the first pass waits for; any other value is refused with status 2 before anything is made |
| `MANIFEST` | unset: write a new manifest | `submit.sh`: reuse a manifest, so each index keeps its slice |
| `TASKS` | `1-<number of slices>` | `submit.sh`: which manifest lines to submit |
| `DRY` | unset | `submit.sh`: print the plan and submit nothing |
| `SGPU_SLURM_LOGS` | `$BACKFILL_DIR/logs` | `submit.sh`: the array's log directory |
| `STAGGER` | `15` | `backfill.sh`: seconds of delay per array index, modulo 12, before the first sacct query |
| `SCONTROL_TIMEOUT` | `30` | `backfill.sh`: seconds the lookup of the job's end time may take; without an answer the task keeps the `--for` it was given |

`env.sh` also sets `STOPPED_EARLY` to 75, the exit status of `sgpu store collect` when it
stopped at its deadline with work left, and unsets `PYTHONPATH`: `sbatch` exports the
submitting shell's environment, and an inherited `PYTHONPATH` could shadow the virtual
environment's packages.

### Container scripts

| variable | default | meaning |
|---|---|---|
| `SGPU_SIF` | `container/sgpu.sif` | the image `build.sh` writes and `sgpu-container` runs; `build.sh` takes a relative path from the directory it is run in |
| `SGPU_SITE` | the directory above `container/` | `sgpu-container`: the tree whose `configfiles/` are bound and used |
| `SGPU_CONTAINER_BINDS` | unset | `sgpu-container`: extra host paths to bind, comma-separated, in `--bind` syntax |
| `JOBSTATS_DIR` | the directory of `jobstats` on `PATH` | `sgpu-container`: where the site's jobstats `config.py` is, and the directory a profile names in `site_prom_config_path` |
| `SLURM_CONF` | `/etc/slurm/slurm.conf` | `sgpu-container`: the Slurm configuration file, bound with its directory, or alone in a system directory such as `/etc` |
| `SGPU_SLURM_BIN` | `/usr/bin` | `sgpu-container`: the directory holding the Slurm commands it binds, `sdiag` among them |
| `SGPU_LCTL` | `/usr/sbin/lctl` | `sgpu-container`: the host's `lctl`, bound to `/usr/bin/lctl` when the file exists |
| `SGPU_LFS` | `/usr/bin/lfs` | `sgpu-container`: the host's `lfs`, bound to `/usr/bin/lfs` when the file exists |
| `SGPU_HOST_LIB` | `/lib64` | `sgpu-container`: the host directory that holds the libraries of `lctl` and `lfs`. When one of the two tools is bound, the wrapper also binds each of these libraries from here that exists: `liblustreapi.so.1`, `liblnetconfig.so.4`, `libnl-genl-3.so.200`, `libnl-3.so.200`, `libyaml-0.so.2`, `libkeyutils.so.1` and `libreadline.so.7` |
| `SGPU_CONTAINER_RUNTIME` | `apptainer` | the runtime command for all three scripts |
| `SGPU_BUILD_PARTITION` | `SGPU_SLURM_PARTITION`, else unset: no `--partition` | `build.sh`: the build job's partition |
| `SGPU_SLURM_ACCOUNT` | unset: no `--account` | `build.sh`: the build job's account |
| `SGPU_SLURM_LOGS` | `<checkout>/out/container` | `build.sh`: the build job's log directory |
| `SGPU_REPO` | the checkout holding `build.sh` | `build.sh`: where to find `sgpu.def` when you submit `build.sh` with `sbatch` yourself and Slurm runs a spooled copy; a build that `build.sh` queued finds its checkout from its frozen inputs |
| `APPTAINER_CACHEDIR` | `sgpu-sif-cache-<user>` under `TMPDIR`, or under `/tmp` | `build.sh`: the runtime's download cache |

`sgpu-container` runs only the image's own Python and packages. It unsets every `PYTHON*`
variable before it starts the runtime, and inside the container it sets `PYTHONNOUSERSITE=1`
and leaves `PYTHONPATH` and the other variables that choose which code Python runs empty, so
neither a checkout on `PYTHONPATH` nor a package in `~/.local` replaces the code in the image.

While `DEPLOYING` exists in the directory above `container/`, the tree the wrapper belongs
to, or in the tree `SGPU_SITE` names, whose configuration it binds, `sgpu-container` says
that a deploy into that tree did not finish and exits 1 before it starts the runtime;
`bin/*/env.sh` refuses by the same rule. Deploy again to clear it. Before that check it takes
a shared lock on each tree's `.deploy.lock` by the rule of `env.sh`, and keeps it in the
runtime and sgpu; see [The deploy lock](#the-deploy-lock).

[container/README.md](../container/README.md) describes the container workflow: building
the image, the host bindings the wrapper makes, and deploying.

### Storage health check

| variable | default | meaning |
|---|---|---|
| `SGPU_SUPPORT_CONTACT` | unset | who should hear about critical findings; an unhealthy summary names it |
| `USER` | `id -un` | whose stuck processes to report |
| `HOME` | none | the home directory whose filesystem is checked |

### Set by Slurm or the system

| variable | read by |
|---|---|
| `SLURM_JOB_ID` | `cron.sh` and `cron_store.sh` put it in the dated log name; `backfill.sh` reads its job's end time; `build.sh` builds in place rather than submitting when it is set; `fs_probe.py` records it |
| `SLURM_ARRAY_TASK_ID`, `SLURM_ARRAY_JOB_ID` | `backfill.sh`: the manifest line, the stagger and the log banner |
| `SLURM_SUBMIT_DIR` | `build.sh`: where to look for `sgpu.def` |
| `TMPDIR` | `fslatency.sh` writes probe output there, `fs_health.sh` keeps the output of its commands there, and `build.sh` puts its default cache there; `/tmp` when unset |

`scripts/make_screenshots.sh --help` lists the variables the documentation screenshot script
reads.

## Storage health check

`bin/health/fs_health.sh` reports whether filesystems are healthy and whether they are
wedging processes. The sweep's health gate runs it before a round may act, and it can be run
by hand from any node, without privileges:

```bash
<checkout>/bin/health/fs_health.sh
<checkout>/bin/health/fs_health.sh -f /path/to/mount -t 30 --no-procs
<checkout>/bin/health/fs_health.sh --help
```

With no options it checks every Lustre mount, the VAST views and your home.

| option | meaning |
|---|---|
| `-f PATH`, `--fs PATH` | check only this mountpoint, whatever its type; repeatable. `PATH` must be a mountpoint as listed in `/proc/mounts`, and `/` names the root filesystem. A `PATH` that is not mounted is critical when another one is checked; when none is, the script exits 1 |
| `-t SECONDS`, `--timeout SECONDS` | timeout for each command that can block on a filesystem (default 25). A command still running 2 seconds later gets SIGKILL, and the script stops waiting for one that not even SIGKILL ends, so keep `TMPDIR`, where their output goes, off the filesystems being checked |
| `--no-procs` | skip the scan for processes stuck in uninterruptible sleep |
| `-w`, `-a`, `-m`, `--all-nfs`, `--all-users`, `--no-home` | window, scope and process options; see `--help` |

The output is a header, a section per filesystem and a summary. Each finding is one line,
indented two spaces, whose first word is `OK`, `WARN`, `CRIT` or `-` for information. The
exit status is 0 when healthy, 1 for warnings or when no filesystem matched, 2 for critical
findings, and 64 for an unknown option.

A Lustre mount is never reported healthy unchecked. The script reads its connections with
`lctl` and its capacity with `lfs`, and a check is critical when its utility is not on `PATH`,
exits with an error, does not answer within the timeout, prints nothing, or prints no target.
The container image holds neither tool. `container/sgpu-container` binds the host's `lctl` and
`lfs` and their libraries into the container (see `SGPU_LCTL`, `SGPU_LFS` and `SGPU_HOST_LIB`).
On a host without them, or when the variables name files that do not exist, every Lustre path
reads as critical inside the container and the health gate refuses the round.
Each connection history that `lctl get_param osc.*.state` prints must be whole: the line
naming the target, a `current_state` line, a `state_history` line, then one event per line
in the form `- [ SECONDS, STATE ]`. A history that is cut short, holds any other line, or gives
an event a time that is not a whole number of seconds is critical, so it never counts as a
history without disconnections; a whole history with no events is healthy.
Each target that `lfs df` or `lfs df -i` lists must also give its three counts as whole
numbers and its use as a whole percentage; a target whose line lacks one, or gives one the
script cannot read, such as an inactive device, is critical even when every other target
reads well. A Lustre mount whose source names no filesystem is critical too. Every other
mount, NFS included, has its capacity read with `df`, and that check is critical in the same
cases, and when `df` prints no line of use, size and inode use that the script can read. A
capacity that could not be read is never left out of the result. `FS_HEALTH_MOUNTS` names a
file in the format of `/proc/mounts` to read in its place.

The sweep runs it for each mount in `[health] storage_paths` of its health gate configuration
(`sweep-health-gate.toml`, or `sweep.toml` when there is none), in parallel, as
`fs_health.sh -f PATH -t T --no-procs`, where `T` is a quarter of `storage_timeout_s` (120 by
default) and at least 5 seconds. Exit 2 refuses the round. Exit 1 with a `WARN` line is
noted, and refuses the round when `storage_refuse_on_warn` is true. Any other outcome leaves
the mount's health unknown and refuses the round: no answer within `storage_timeout_s`, a
signal, another exit status, exit 0 with a `CRIT` line, or exit 1 without a `WARN` line, which
is what the script returns when nothing is mounted at the path.
`storage_scan_procs = true` drops `--no-procs`. `storage_script` names a different program with
the same interface; a relative path is resolved beside the health gate configuration. The
program is executed directly, so it needs execute permission and, when it is a script, a `#!`
line that names its interpreter; it may be written in any language.

The script rates the reconnects of an NFS mount over the whole life of the mount. An NFS path
such as `/n/netscratch` can therefore read critical on a node whose mount is old, and the gate
would then refuse every round. List such a path only after you confirm that it reads OK on the
node that runs the sweep.

The tree that `container/deploy.sh` copies from must hold `configfiles/sweep-health-gate.toml`,
or a `[health` table in `configfiles/sweep.toml`. Without one, the deploy prints a warning that
storage and the status page will not be checked, and the exit status does not change.
`sgpu sweep config` shows which health gate configuration is in use.

The checks themselves are generic: mount responsiveness, Lustre target connection state and
server flapping from `lctl`, NFS transport counters from `/proc/self/mountstats`, capacity,
kernel log errors, and stuck processes. Two defaults follow FAS RC conventions and do nothing
on other sites: NFS mounts served by `netscratch-data01` are labeled VAST and checked by
default, and `--all-nfs` and `--mine` look for NFS mounts under `/n`. On other sites, name the
mounts with `-f`, or use `--all`. System call names of stuck processes are decoded on x86_64
only; elsewhere they print as numbers.
