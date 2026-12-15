# Configuration reference

sgpu is configured with TOML files: one for each tool, a health gate file, and optional
stage files for the acting stages of `sgpu sweep`. This page describes every file, table
and key, how a value is resolved, and where each tool looks for its files.

Two complete sets of files live in the repository: [`examples/generic/`](../examples/generic/)
for any Slurm cluster and [`examples/kempner-fas/`](../examples/kempner-fas/) for the
Kempner AI cluster at FAS Research Computing. [`examples/README.md`](../examples/README.md)
explains how a site starts from them. The example files carry no comments; this page is
their documentation.

## Files at a glance

| File | Read by | Named by |
|---|---|---|
| `scope.toml` | `sgpu scope`; also `sgpu report`, `sgpu view`, `sgpu store` and `sgpu sweep`, which measure through it | `-c` of `sgpu scope`, `SGPU_SCOPE_CONFIG`, or the search order |
| `store.toml` | `sgpu store` | `SGPU_STORE_CONFIG`, or the search order |
| `view.toml` | `sgpu view` | `-c` of `sgpu view`, `SGPU_VIEW_CONFIG`, or the search order |
| `sweep.toml` | `sgpu sweep` | `--config`, `SGPU_SWEEP_CONFIG`, or the search order |
| `sweep-health-gate.toml` | the `sgpu sweep` health gate | `SGPU_SWEEP_HEALTH_CONFIG`, or the search order |
| `sweep-enforce.toml` | `sgpu sweep run --kill` | `--config` or `SGPU_SWEEP_CONFIG` |
| `sweep-email.toml` | `sgpu sweep run --email` and `sgpu sweep recipients` | `--config` or `SGPU_SWEEP_CONFIG` |
| `email_template.txt`, `email_template.html` | the email stage | `[mail] template` and `[mail] html_template` |
| recipients file | the email stage and `sgpu sweep recipients` | `[mail] recipients_file` |

`sgpu report` has no file of its own: it measures through `scope.toml`.

## How a value is resolved

### Precedence

A setting can come from four places, and the first that gives a value wins:

1. a command-line flag,
2. an environment variable,
3. the configuration file,
4. the built-in default.

`sgpu sweep` applies this order through one function, `settings.pick`, for every setting
that has a flag or a variable; `sgpu view` and `sgpu scope` follow the same order. In
`sgpu sweep` and `sgpu view`, an empty string or an empty list in a file, and an
environment variable set to the empty string, count as not given, so the next source is
asked. A file value of `0` or `false` counts as given.

Exceptions, each repeated where the key is described:

- `SGPU_SWEEP_NEVER_MAIL` adds names to `[mail.never]` instead of replacing anything.
- `[store] nolock` takes only `true` or `false`; an empty string there is refused, not
  passed over.
- Whether `sgpu sweep` cancels jobs or sends mail is decided on the command line only
  (`--kill execute`, `--email test`, `--email execute`). No file key arms a stage.
- `[view] all_metrics` and `[select] all_users` of `view.toml` take only `true` or `false`;
  an empty string there is refused, not passed over.

Environment values are text. Where a boolean is expected, `1`, `true`, `yes` and `on`
(in any case) mean true and any other value means false. Where a list is expected, the
items are separated by commas, except `SGPU_SWEEP_DB_REPLICAS` and `SGPU_NOLOCK_PATHS`,
which separate paths with `:`.

### Files are read whole

A tool reads one file of each kind and never merges two of the same kind: the first file
its search order finds is read in full and the others are ignored. A `scope.local.toml`
therefore shadows the `scope.toml` beside it completely, and a stage file named with
`--config` replaces `sweep.toml` for that run. A table left out of a file takes its
built-in defaults. A table written as a value, such as `health = false`, `eff = []`,
`store = ""` or `thresholds = 0`, is not left out: every tool refuses it with an error that
names the table. The same holds for a table inside a table, such as
`[thresholds] power_w_by_model`, `[thresholds.summary]` and `[eff] ceiling` of `scope.toml`.
A `sweep-health-gate.toml` written that way is refused; it does not replace the `[health]`
table of `sweep.toml` with every default.

A file that a tool finds or is named but cannot read, or that is not valid TOML, is refused
with an error that names the file and the cause, such as `cannot read PATH: Permission
denied` or `cannot parse PATH: Invalid value (at line 2, column 9)`. A cause that names a key,
such as `Cannot declare ('https://***@host',) twice`, masks the user and password of a URL in
it as every other message does. In a configured value, key or path, the mask runs to the last
`@`, so a password with a quote or a space is hidden whole, and a value with a `:` or `//`
before an `@` is masked even when it holds no credential. The tool never falls
back to its defaults for it. Each tool passes over a candidate file only when it does not
exist, or when a directory on the way is a file: one it cannot look up, as when a directory
on the way cannot be searched or a mount answers `EIO`, is refused as
`cannot look up PATH: ...`, so another file or the defaults are never used in its place.

### Unknown keys

- `sgpu sweep` refuses an unknown key in every table it reads and names the valid ones.
  Top-level tables it does not read are ignored.
- `sgpu store` refuses an unknown key in `[store]`.
- `sgpu view` refuses an unknown key in `[view]` and `[select]`.
- `sgpu scope` refuses an unknown top-level table and an unknown key in every table of
  `scope.toml`, and names the valid ones. The file is refused when it loads, before
  anything is measured: `sgpu scope config`, `sgpu sweep preflight` and a sweep round stop
  with the error. A renamed or retired key, such as `[prometheus] site_jobstats_config_path`
  or a band edge at the top level of `[thresholds]`, is refused with the form that
  replaces it. A metric name in `[thresholds.VIEW.EDGE]`, `[eff] vote`, `[eff.floor]`,
  `[eff.ceiling]` and `[eff.corroborate]` must be one the catalog knows. Model names in
  `[thresholds.power_w_by_model]` and `[eff.floor.METRIC]`, and the NAME of
  `[metrics.FAMILY.NAME]`, are names you choose and are not checked against a list.
  `sgpu scope config` prints what loaded.

### Value formats

- Duration: a whole number and one unit, `s`, `m`, `h` or `d`, with no space: `30s`, `30m`,
  `3h`, `7d`. `3h` and `180m` are the same duration. The keys of `view.toml` also accept a
  bare number of seconds and fractions such as `1.5h`.
- Number: TOML also writes `nan`, `inf` and `-inf` as numbers. A number must be finite, and
  a limit or a count must not be negative. A key or a flag given any other value is refused
  with an error that names it; none of them turns a limit off. In `scope.toml` a number key
  takes a TOML integer or float such as `100` or `0.5`: `true`, `false` and a quoted number
  such as `"100"` are refused, never read as 1, 0 or 100. The counts of `sgpu sweep query`,
  `--limit` and `--min-strikes`, must be at least 1, and any other value is refused with
  exit status 2: a `--limit` of `0` would show no row, and is not read as no limit.
- Integer: a key documented as an integer takes a TOML integer such as `30`. A fraction such
  as `1.5`, a float such as `30.0`, a quoted number such as `"30"` and `true` are refused
  with an error that names the key; none of them is rounded or converted. A flag or an
  environment variable for such a key takes the digits alone, such as `30`.
- String: a key documented as a string, a path or a duration takes a TOML string. In
  `[prometheus]` of `scope.toml`, `[store]` of `store.toml` and the tables of `view.toml`, a
  key given another type, such as `url = false`, `collect_to = 0` or `window = []`, is
  refused with an error that names the table and the key; it is never read as unset.
- Share: a fraction from 0 to 1. `0.30` means 30 percent.
- File mode: a string of octal digits from `"0000"` to `"0777"`, such as `"0640"`. A prefix
  such as `0o`, a sign, a space, a setuid, setgid or sticky bit, and a value that is not a
  string are refused with an error that names the table and the key. A command that writes
  with the mode refuses it before it queries Slurm or creates or changes a database. A
  filesystem that refuses `chmod` is left as it is.
- Path: absolute paths are clearest. The rule for a relative path is given with each key.
- List: a TOML array of quoted strings, such as `users = ["alice"]`, even for one entry. In
  the `sgpu sweep` tables a list key given anything else, such as `users = "alice"`, is
  refused with an error that names the table and the key; it is never read one character at
  a time.
- Table: in the `sgpu sweep` tables, only the documented sub-tables (such as `[kill.only]`
  and `[health.status]`) and the per-partition tables take a table. A table given for any
  other key, such as `storage_paths = {}` or `max_kills = {}`, is refused with an error that
  names the table, the key and the expected type; it never falls back to the default. A
  per-partition table therefore cannot be named after a key of its own table. Only `[kill]`
  and `[health]` take per-partition tables. In the other tables, a table that is not a
  documented sub-table, such as a misspelled `[mail.onyl]`, is refused with an error that
  names it and the valid sub-tables; it is never passed over.

## Where each tool looks

A source checkout is a clone of the repository that sgpu runs from, for example through
an editable install. sgpu recognizes it by its exact layout (`src/sgpu/...` beside a
`pyproject.toml` or `.git`), so an installed copy has no checkout and skips those
entries. In a source checkout, `configfiles/` is the site directory: put the site's files
there and every tool finds them without a flag or a variable. The repository does not
track `configfiles/`, so a site's partitions, paths and addresses stay out of version
control.

`XDG_CONFIG_HOME` below defaults to `~/.config`.

### sgpu scope

1. `-c PATH` or `--config PATH` of a `sgpu scope` command
2. `SGPU_SCOPE_CONFIG`
3. `<checkout>/configfiles/scope.local.toml`
4. `<checkout>/configfiles/scope.toml`
5. `<checkout>/scope.local.toml`
6. `<checkout>/scope.toml`
7. `$XDG_CONFIG_HOME/sgpu/scope.toml`

A file named by 1 or 2 must exist: a missing one is refused, and `sgpu scope config` does
not show another file in its place. With none of them, the built-in defaults apply.
`sgpu scope config --path` prints the file in use, or the named path whether or not it
exists, and `sgpu scope config` prints what it resolved to. Both show the user and password
of a URL in a path as `***`, as the errors that name a configuration file do. `sgpu report`,
`sgpu view`, `sgpu store` and `sgpu sweep` find `scope.toml` the same way, through
`SGPU_SCOPE_CONFIG` or entries 3 to 7.

### sgpu store

1. `SGPU_STORE_CONFIG`
2. `store.toml` in the current directory
3. `<checkout>/configfiles/store.toml`
4. `<checkout>/store.toml`
5. `$XDG_CONFIG_HOME/sgpu/store.toml`

No flag names the file. `sgpu store config` prints the file and the paths it resolved, with
the user and password of any URL in them shown as `***`. `sgpu store config path NAME`
refuses such a path with status 2 instead of printing it.
`sgpu store` also reads `scope.toml`, for the Prometheus endpoint, the sampling period,
`[defaults] timeout` and the `[store]` locations.

### sgpu view

1. `-c PATH` or `--config PATH`
2. `SGPU_VIEW_CONFIG`
3. `<checkout>/configfiles/view.toml`
4. `<checkout>/view.toml`
5. `$XDG_CONFIG_HOME/sgpu/view.toml`

A file named by 1 or 2 must exist. `sgpu view` measures through `sgpu scope`, so it reads
`scope.toml` as well: through `SGPU_SCOPE_CONFIG` or entries 3 to 7 of the `sgpu scope`
list above. `-c PATH` names `view.toml` only and never replaces `scope.toml`.
`sgpu view config` prints the file in use and each setting as a run resolves it, with its
source: a variable, the file or the built-in default. The user and password of a URL in a
printed path or value are shown as `***`. `sgpu view preflight` prints both files.

### sgpu sweep

1. `--config FILE` of `sgpu sweep run` or `sgpu sweep sweep`
2. `SGPU_SWEEP_CONFIG`
3. `sweep.toml` in the current directory
4. `<checkout>/configfiles/sweep.toml`
5. `<checkout>/sweep.toml`
6. `$XDG_CONFIG_HOME/sgpu/sweep.toml`

A file named by 1 or 2 must exist. With none of them, the built-in defaults apply and a
round writes under `./out`. `sgpu sweep run --config FILE` sets `SGPU_SWEEP_CONFIG` to
FILE for the rest of the run. `sgpu sweep config` prints the file in use; it takes no
`--config`, so point `SGPU_SWEEP_CONFIG` at a stage file to inspect it.

### sgpu sweep health gate

1. `SGPU_SWEEP_HEALTH_CONFIG`
2. `<checkout>/configfiles/sweep-health-gate.toml`
3. `sweep-health-gate.toml` in the directory of the sweep file in use
4. `$XDG_CONFIG_HOME/sgpu/sweep-health-gate.toml`

A file named by 1 must exist. With none of them, the `[health]` table of the sweep file in
use applies. When a health file is found and the sweep file also has a `[health]` table,
the health file wins and a note on standard error says so.

## scope.toml

`scope.toml` holds the measurement: where Prometheus is, how its series are labeled, the
defaults for a report, how metrics become a verdict, and where the finished-job archive
is. Every tool that measures reads it.

### [prometheus]

- `url`: string, no default. The base URL of the Prometheus HTTP API, such as
  `https://prometheus.example.org`; sgpu appends `/api/v1/query`. Running jobs, `--ts`,
  `--verify` and `--no-jobstats` always need an endpoint. Without one, only finished jobs
  can be measured, from what is stored: the jobstats summary that sacct returns, which is
  all that `--no-dcgm` and a finished-job `--cpu` view read, and the archive under
  `[store]` for the GPU columns it holds. `--cpu` selects the CPU and memory columns and
  does not stop the queries: `sgpu scope running --cpu` still asks Prometheus for each
  job's GPUs and host series. Environment: `SGPU_SCOPE_PROM_URL` replaces it, and
  `credentials_file` is then not read. A URL may
  embed a credential (`https://USER:TOKEN@prometheus.example.org`), but the credential
  then sits in a file other people may read; use `credentials_file`. A credential written
  into the URL must have each reserved character percent-encoded, such as `%2F` for `/`
  and `%40` for `@`. Whatever its source, the endpoint must be an `http://` or `https://`
  URL with a host; any other is refused before a request is sent, with its credential
  masked. An empty `url = ""` is refused when the file loads; leave the key out to leave
  it unset.
- `credentials_file`: path, no default. A file holding `USER:TOKEN` on one line, exactly
  as issued, spliced into `url` when the configuration loads. sgpu percent-encodes the
  user and the token, so a token that holds `/`, `:` or `%` reaches the server unchanged.
  A relative path resolves against the directory of `scope.toml`, and `~` is expanded. The
  file must give group and other no permission, must contain a `:`, must not contain
  `://` or `@`, and needs `url` set with a scheme and without a credential of its own. See
  [Credential files](#credential-files). An empty `credentials_file = ""` is refused when
  the file loads; leave the key out to leave it unset.
- `sampling_period`: integer seconds, at least 1, default `60`. The Prometheus scrape
  interval. When it
  is unset and the endpoint comes from a jobstats `config.py`, that file's
  `SAMPLING_PERIOD` is used. The archive collector stores at this period when `[store] step`
  is unset. The archive reader of `sgpu scope` reads a shard at the step pinned in it, or at
  this period, resolved from these files alone, when the shard pins none, so a read the
  archive answers sends no query. `sgpu sweep` re-measures a job at exactly this step, keeps
  a sample only where the metric and the GPU job join were both scraped within the step,
  judges its idle run at it, and breaks its idle run where the metric's scrape came more than
  one and a half steps after the scrape of the sample before. So set it to the real scrape
  interval of the GPU metrics and of the job join, or to a whole multiple of it: a series
  scraped less often never shows unbroken idle time, and one scraped more often than every
  step but less often than every three quarters of a step can show breaks where no scrape
  was missed.
- `site_prom_config_path`: path to a directory, no default. A directory holding a
  jobstats-style `config.py` (not a Prometheus configuration directory), read for
  `PROM_SERVER` and `SAMPLING_PERIOD` when `url` and `SGPU_SCOPE_PROM_URL` are both unset.
  The file is parsed, never run: only plain literal assignments such as
  `PROM_SERVER = "http://host:9090"` are used, and a value the file computes is ignored.
  Unset: the directory of a `jobstats` executable on `PATH`, if there is one. A path named
  here that holds no usable `config.py` is an error. An empty `site_prom_config_path = ""`
  is refused when the file loads; leave the key out to leave it unset and look for
  `jobstats` on `PATH`. The older name `site_jobstats_config_path` is refused, and the
  error names the new one.
- `max_queries_per_second`: number, default `50`. The rate limit on Prometheus queries
  from one process. `0` disables the limit. Must be finite and not negative.
- `query_burst`: integer, default `200`, at least 1. How many queries may go out at once
  before the rate limit applies.

### [site]

These describe how the exporters label their series. The defaults fit the jobstats
exporters. Run `sgpu scope probe` before changing any: a wrong label does not fail, it
finds no data.

- `host_label`: string, default `"host"`. The label that carries the node name. A stock
  Prometheus usually calls it `instance`.
- `jobid_label`: string, default `"jobid"`. The label that carries the job id on the
  `cgroup_*` series.
- `gpu_job_join`: string, default `"nvidia_gpu_jobId"`. The series whose value is the job
  id that holds each GPU.
- `cgroup_selector`: string, default `"step='',task=''"`. The label matchers that pick the
  job-level cgroup series.
- `gpu_job_label`: string, default empty. A label on the DCGM series that carries the job
  id, used as a second job-to-GPU mapping beside `gpu_job_join`. Empty: no second
  mapping. `sgpu scope probe` says when the exporters publish one.
- `gpu_job_label_series`: string, default `"DCGM_FI_PROF_SM_ACTIVE"`. The series that
  carries `gpu_job_label`.
- `cluster_label`: label name, default `"slurm_cluster"`. The label on the
  `gpu_job_join` series that carries the Slurm cluster name. Finding a finished job's GPUs
  asks the join only for series whose label equals the cluster that `sacct` reports, so a
  Prometheus that serves several clusters does not give one cluster's job ids to another.
  Empty (`""`): no cluster filter, for an exporter that serves one cluster and has no such
  label. A label the series do not carry finds no GPU for any finished job. A report then
  finds no Prometheus GPU series for those jobs and prints one note that names this key,
  after asking the join once more without the filter for each job that found no card,
  until one answers. `sgpu store collect` fails each GPU run that the join names without
  the filter, with a message that names this key, so the run stays due. The value must be
  empty or a Prometheus label name: a letter or `_`, then letters, digits or `_`.
  `sgpu scope probe --init` writes the label when the join series carry it and `""` when
  they carry none. The cluster name goes into the selector in single quotes, with its
  backslashes and single quotes escaped. A cluster name with a control character is
  refused with an error that names this key; with `cluster_label = ""` no selector names
  the cluster, so nothing is refused.

Every key must be a string; all but `gpu_job_label` and `cluster_label` must be
non-empty.

### [defaults]

The defaults for a report, each overridden by the flag named.

- `days`: integer, at least 1, default `1`. How many days back a finished-job report looks
  when none
  of `-D`, `-N`, `-S` or `-E` is given. Flag: `-D/--days`.
- `state`: string, default `"completed"`. Which job endings a finished-job report shows:
  `completed`, `failed`, `timeout`, `canceled` (`cancelled` also works), `all`, or several
  of the first four
  separated by commas. Flag: `-t/--state`.
- `min_elapsed`: duration, default `"30m"`. Jobs that ran for less are skipped before any
  metrics are fetched. `"0s"` disables the floor. Jobs named by id are exempt. Flag:
  `--min-elapsed`.
- `running_min_elapsed`: duration, default unset. The same floor for running jobs only.
  Unset: `min_elapsed`. `sgpu view` uses it too when its own `[select] min_elapsed` is
  unset.
- `verdict_window`: duration, default `"180m"`. The default window for `--eff` and
  `--verify`: a running job younger than this is not graded. A plain `--ts` without a
  window still covers the whole run. It is also the default `[sweep] window`.
- `workers`: integer, at least 1, default `8`. Concurrent Prometheus query sets. Flag:
  `--workers`.
- `max_time`: duration, default `"0s"` (no limit). How long a finished-job or job-ID table may
  take; at the limit it shows the jobs measured by then and exits with status 3. Flag:
  `--max-time`.
- `timeout`: seconds, default `60`, finite and not negative. The limit on each `sacct`,
  `squeue` and Prometheus call. A Prometheus call ends within it as a whole: the lookup of
  the host name, connecting, waiting for the answer, reading its headers and body, and any
  retries after a dropped connection; an answer still arriving at the limit, headers
  included, is cut off, a lookup or connection still under way is abandoned, and the call
  fails as a timeout. `sgpu scope probe` reads the server's build info within the same
  limit. `0` removes the limit on the Slurm commands, except those of `sgpu view`; a
  Prometheus request always has a limit. Both then use 60 seconds. Flag: `--timeout`, where
  `0` removes the Slurm limit for one run and Prometheus keeps this value.
- `worst_jobs`: integer, default `3`, at least 1. How many jobs each row of the wasteful
  summary names; the heading gives the total.
- `long_running`: duration, default `"3h"`. Wasteful jobs that have run longer than this
  are highlighted in the problem list, in the `long_running` color.
- `max_running_jobs`: integer, default `2000`, at least 1. The most jobs one running
  selection may hold. The limit is checked before any telemetry is read, on every path that
  selects running jobs: the `sgpu scope` summary and `--ts` series, `sgpu view`,
  `sgpu report` and the sweep. A larger selection is refused with an error; narrow it with
  `-p`, `-u` or `--min-elapsed`, or raise the limit. The sweep refuses such a partition and
  says so on standard error: it measures none of its jobs, writes no observations for it,
  acts on none of them and exits nonzero. It writes a health snapshot of the run that is
  marked unhealthy with the reason and replaces any older snapshot of the partition, so the
  health gate and the kill stage refuse the partition. The other partitions are swept as
  usual.

A duration that is not a string, such as `30` or `false`, is refused when the file is read.

### [gpu] and [host]

- `[gpu] source`: list of strings, default `["jobstats", "dcgm", "nvml"]`. Where GPU
  columns come from, most preferred first, chosen column by column: `jobstats` costs no
  query and serves GPU% and memory; `dcgm` serves SM, tensor and DRAM activity; `nvml`
  serves part of the set. Sources not listed are appended in the default order. A comma
  separated string is accepted. An empty list is an error. Flag: `--gpu-source`.
  `sgpu scope probe --init` writes `["jobstats", "nvml", "dcgm"]` when the job it probes
  has NVML series and no DCGM series.
- `[host] source`: list of strings, default `["jobstats", "cgroup", "slurm"]`. Where CPU
  and memory columns come from: `jobstats` costs no query, `cgroup` is the only Prometheus
  source for a running job, and `slurm` uses the `sacct` totals. A value no source can
  serve shows as `-`, never 0. Same list rules as `[gpu] source`.

### [metrics]

Which metrics each view shows. Names are the short names that `sgpu scope probe --metrics`
lists, such as `gpu`, `sm_act`, `tensor`, `dram`, `power` and `cpu`; GPU and host names
may be mixed in one list. Order does not matter. A list that names no host metric keeps the
built-in host columns, `CPU%` and `MEM%`, and a list that names no GPU metric keeps the
built-in GPU columns.

- `summary`: list or `"all"`. The metrics of the summary view. Unset: the built-in set.
- `timeseries`: list or `"all"`. The GPU and host series of `--ts` and `--verify`, and of
  the series that `sgpu view` and `sgpu report` read. Unset: the built-in set.
- `extended`: list or `"all"`. What `--all-metrics` widens to. Unset: the built-in set.

The GPU columns that jobstats serves are always added to `summary` and `extended`.

An empty list is an error; leave the key out to keep the built-in list. `"all"` means every
GPU and host metric the catalog has. A name that is both a GPU and a host metric is refused
with the two column headers to choose from. `--per-gpu` always shows its own fixed four.

A view list may also be written inside the table of the exporter family that serves GPU
columns first, for example `[metrics.dcgm] summary = [...]`; a top-level list of the same
view wins over it. A view list in the table of any other family, or one that a top-level
list replaces, is not read, and a note on standard error names it when the file loads.

#### Metric definitions

A table `[metrics.dcgm.NAME]`, `[metrics.nvml.NAME]` or `[metrics.cgroup.NAME]` defines a
metric, or changes a built-in one when NAME is a built-in name, in which case only the
keys written change; `query` is required either way. A new metric joins the extended
catalog only. A new NAME or header that another metric already answers to, such as
`[metrics.dcgm.gpu]` beside the built-in `GPU%`, is refused when the file loads; the error
names the key that changes the built-in metric. Run `sgpu scope probe --metrics` first: the
family decides how a series joins to a job.

For `dcgm` and `nvml`:

- `query`: string, required. The series name, exactly as `sgpu scope probe --metrics` lists
  it.
- `header`: string. The column heading. Default: the built-in heading, or NAME in upper
  case.
- `decimals`: integer, at least 0, default `1`.
- `reducer`: `avg`, `max` or `delta`, default `avg`. How the window is reduced.
- `agg`: `mean`, `sum` or `max`, default `mean`. How a job's GPUs are combined.
- `scale`: finite number, default `1`. A multiplier; `100` shows a 0 to 1 fraction as a
  percent.
- `unit`: accepted and not used.

For `cgroup`:

- `query`, `header` and `decimals`: as above.
- `kind`: `gauge` or `rate`, default `gauge`. `rate` is for a counter.
- `denom`: `cpus` or `total_memory`, default `total_memory`. The allocation a value is
  divided by.

### [thresholds]

Band edges turn a percentage into one of five tiers: wasteful, inefficient, needs
improvement, average and good. Every edge, power floor and corroboration minimum here and
under `[eff]` must be a finite number: TOML also accepts `inf` and `nan`, and a cutoff at
either would put every reading on one side of it, so the configuration is refused.

- `edges`: list of four numbers, default `[2, 10, 20, 40]`, in percent. The upper bounds of
  wasteful, inefficient, needs improvement and average. A value below the first edge is
  wasteful; above the last edge is good. The edges must not decrease. They seed both
  views below.
- `power_w`: number of watts, default `100`. A GPU drawing less is treated as idle: the
  power floor can lower a job's verdict, never raise it. Used only when `[eff]` has no
  `floor` table; `[eff.floor.power] default` replaces it. Idle draw varies widely between
  GPU models, so measure before changing it.
- `power_w_by_model`: table of model name to watts, default empty. Per-model power floors,
  used only when `[eff]` has no `floor` table. `[eff.floor.power]` is the current form.

`[thresholds.summary.EDGE]` and `[thresholds.timeslice.EDGE]`, where EDGE is `wasteful`,
`inefficient`, `improvement` or `average`, set that edge for the summary view and for the
time-slice grading that `--ts --eff` and `sgpu sweep` use. Each takes `default` and metric
short names:

```toml
[thresholds.summary.wasteful]
default = 2
cpu = 5
```

The two views inherit nothing from each other; when only one is written, a note says so.
Within a metric the edges must not decrease, counting the defaults it falls back to. A
key other than `default` must name a percentage column the catalog knows; any other
name is refused, such as a misspelled `gpuu`, or `power`, which is in watts. The default
CPU edge is 2, as for every metric; a site that wants 5 writes `cpu = 5` in the `wasteful`
table of each view. The wasteful edge of `CPU%` also decides the classes `cpu-wasteful` and
`wasteful` of `sgpu sweep`, so a site that writes `cpu = 5` there judges jobs with no GPU at
5 percent too. The older top-level keys (`gpu`,
`gmem`, `mem`, `default`, `red`, `cpu`, `wasteful`, `inefficient`, `improvement`,
`average`) are refused, and the error names the per-view tables that replace them.

### [eff]

How metrics become one verdict per job.

- `vote`: list of metric names, default derived. The metrics that vote: the best tier
  among them is the verdict, so a vote can only raise a verdict. Unset: every graded
  percentage that is not a capacity reading votes, so `--all-metrics` adds voters; naming
  the list fixes the ballot. An empty list is an error, and so is a table such as
  `{ gpu = false }`. A metric cannot both vote and have a floor. Only a percentage has
  tiers, so a vote on another metric, such as `power`, is refused when the file loads.
- `[eff.floor.METRIC]`: table with `default` and model names, in the metric's units. A
  floor can only lower a verdict: a GPU whose reading is below its floor caps the job's
  verdict. Model names are the strings the exporter reports, matched exactly; `default`
  covers every other model and is required. Unset: a `POWER_W` floor from
  `[thresholds] power_w`. A bare `[eff.floor]` table with nothing under it disables all
  floors. See
  [Choosing a power floor](scope/admin.md#choosing-a-power-floor) before adding models.
- `[eff.ceiling]`: table of metric name to tier (`wasteful`, `inefficient`,
  `needs improvement`, `average` or `good`). The highest tier that metric may vote for.
  Built in: `cpu = "inefficient"`, because a busy host is not evidence the GPUs were
  needed; set `cpu = "good"` to lift it.
- `[eff.corroborate]`: table of metric name to `{ OTHER = minimum }`, default
  `gpu = { sm_act = 0.1 }`. A second metric that should back the first; a shortfall is
  noted beside the verdict and never changes it. A bare `[eff.corroborate]` checks
  nothing.

### [report]

- `sections`: list, default `["problems", "metrics", "efficiency"]`. The sections printed
  below the job table, in this order. Allowed: `problems`, `metrics`, `efficiency`, each at
  most once. An empty list prints none.
- `legend`: string, default `"short"`. The notes under the summary: `short` (runtime means
  and edge cuts), `full` (every note) or `off`.
- `verify_windows`: list of durations, default `["2h", "30m"]`. Trailing windows that
  `--verify`, and the sweep's confirmation, grade in addition to the whole window. A window
  longer than the measured span is skipped. An empty list grades the whole window only.

### [plot]

Shared by `sgpu scope plot` and `--plot-ts`.

- `metrics`: list, default
  `["GPU%", "DUTY%", "GMEM%", "SM_ACT%", "OCC%", "TENSOR%", "DRAM%"]`. Short names or
  column headings to chart; columns missing from the data are skipped. An empty list, or
  an entry that is not a quoted name, is an error.
- `palette`: list of integers from 0 to 255, default
  `[196, 46, 33, 208, 201, 51, 226, 129, 244, 39]`. 256-color codes, used in turn for
  each series. Neighboring colors should differ. An empty list is an error.
- `max_rows`: integer, default `40`, at least 1. The row limit of a heat map. Flag:
  `--max-rows` of `sgpu scope plot`.
- `panels`: integer, default `12`, at least 1. The most chart panels drawn at once; the
  rest are dropped with a note.

### [colors]

Keys `wasteful`, `inefficient`, `improvement`, `average`, `good` and `long_running`.
Values are ANSI color names (`black`, `red`, `green`, `yellow`, `blue`, `magenta`, `cyan`,
`white`, and each with a `bright_` prefix) or `color(N)` for N from 0 to 255. Defaults:
`red`, `red`, `yellow`, `green`, `green` and `bright_red`. Shared by the tables and
`sgpu scope plot`. Five distinct values make the tiers readable without relying on red
and green.

### [store]

The finished-job archive that reports read before asking Prometheus. Unset: every
report measures live. The collector settings belong in `store.toml`; a collector key here
is refused.

- `path`: path or list of paths, default empty. Archive directories that may be read and
  written, tried in order; the first that holds a job wins. An empty string or an empty
  list means no archive. A list entry that is not a string, or is empty, is refused.
  Cannot be combined with `[[store.location]]`.
- `[[store.location]]`: array of tables, each with:
  - `path`: directory as a string, required.
  - `access`: `read`, `write` or `read-write`, default `read-write`.

  Readable locations are tried in the order listed, and one that does not answer within
  `timeout` is skipped for the rest of the process. `sgpu store collect`, `merge` and
  `refresh-identity` refuse to write into a location whose access is `read`, under any name:
  paths are compared by real path and by device and inode, so a symbolic link or a bind
  mount, in this file or on the command line, does not hide one. A write command asks each
  `read` location what it is once, and waits at most `timeout` for the answer; one that
  does not answer is reported, treated as hung as readers treat it, and not compared.
  `sgpu store backup` copies the archive into every `read` location, and refuses one that
  is the archive itself under another name. A filesystem that cannot take transactional
  writes should only ever be `read`. An empty array means no archive.
- `nolock`: boolean, default unset. Open the archive with SQLite locking off. Unset: off
  only for a path under a directory listed in `SGPU_NOLOCK_PATHS`. Environment:
  `SGPU_SCOPE_STORE_NOLOCK`, which beats the key. Use only for read-only copies or one
  writer with no other open connection. A primary that several commands open keeps its
  locks. A value other than `true` or `false`, such as `"false"` or `0`, is refused.
- `timeout`: whole seconds, default `5`. How long one archive call may take before that
  location is treated as hung and skipped for the rest of the process. `0` means the
  built-in 2 seconds. `sgpu store verify` waits at least 30 seconds. The write commands of
  `sgpu store` wait as long for a location to say what it is, as described above.

### [mcp]

Read-only reports served by `sgpu mcp`. It loads `scope.toml` through the measurement
configuration search order. See [mcp.md](mcp.md) for the tools and stdio connection.

- `other_users`: boolean, default `false`. Allow reports on another user's jobs.
  Otherwise tools taking job IDs resolve their owners and refuse another user's job.
- `timeout`: finite number above 0, default `150`. Timeout in seconds for each
  scope subprocess, including each ownership lookup.
- `max_days`: integer, at least 1, default `14`. Largest `days` accepted by
  `list_my_jobs` and largest window in days accepted by `job_stats`.
- `max_jobs`: integer, at least 1, default `8`. Largest job ID list accepted by
  `compare_jobs`, which needs at least two IDs.

Unknown keys and wrong types are refused. Quoted numbers and booleans are not accepted
as numbers.

```toml
[mcp]
other_users = false
timeout = 150
max_days = 14
max_jobs = 8
```

## store.toml

`store.toml` configures `sgpu store`, the collector that copies finished jobs' series into
the archive. It has one table, `[store]`.

- `collect_to`: directory, default `$XDG_DATA_HOME/sgpu/store` (`~/.local/share/sgpu/store`).
  Where `sgpu store collect` writes the monthly shards, and the archive that `status`,
  `refresh-identity` and `backup` work on. It is not inferred from the `scope.toml` read
  list; make it the read-write location there. Flag: `--store DIR`, and `--into DIR` of
  `sgpu store merge`.
- `parts_to`: directory, default `<collect_to>/parts`. Where a backfill's part databases
  go before `sgpu store merge` folds them in. They are SQLite, so keep them on a
  filesystem that locks. `sgpu store config path parts` prints it. It must not be the
  archive directory, `collect_to` or a `[[store.location]]`, under any name: a part file
  locks only itself, so `sgpu store collect --out` refuses those directories, whichever
  archive `--store` selects, and any name for an existing shard, rather than write past the
  archive's single-writer lock. It also refuses a file with more than one hard link, since
  the lock covers only the name it writes.
- `backfill_to`: directory, default unset. Where a backfill's text artifacts and logs go.
  `sgpu store config path backfill` prints it, empty when unset.
- `partitions`: list of partition names or shell-style patterns (`*`, `?`, `[...]`), no
  default. The partitions to collect, matched against the partitions `sinfo` lists. A
  plain name must exist. `gpu*` matches `gpu` and `gpu_long`; `gpu_*` misses `gpu`. Unset
  or empty: `sgpu store collect` refuses to run. Flag: `--partition NAME`, repeatable,
  which replaces the list.
- `window`: duration above 0, default `"2h"`. The collection grid. A window of `"0s"` is
  refused when `store.toml` loads, before any command takes a lock or asks Slurm. Each
  shard pins its grid and the
  collector refuses a mismatch, because fragments on two grids overlap; changing it means
  a new archive.
- `step`: integer seconds, 0 or more, default unset; `0` is the same as unset. The sample
  step of the stored series. The
  collector queries Prometheus at this step, stores every fragment on it and pins it with the
  grid, and `sgpu store verify` compares at it. Unset: the sampling period `sgpu scope`
  resolves, which is `[prometheus] sampling_period` of `scope.toml`, or the jobstats
  `SAMPLING_PERIOD` when that key is unset. A run longer than 10,000 steps is stored at the
  smallest step that fits it in 10,000 samples, so that one range query can return it.
  `sgpu scope` reads each shard at the step pinned in it, so it needs no `store.toml`; a
  `--step` that differs from the stored one is answered from Prometheus.
- `settle`: duration, default `"20m"`. How long after a run ends to wait before collecting
  it, covering scrape and accounting lag. A collect takes the runs that ended from the start
  of its lookback up to its own start less `settle`, whatever `window` they ended in, so a
  run can be collected before its window closes. Shorter values see the newest jobs as
  still running.
- `max_rows`: integer, default `75000000`, at least 1. The expected row count of one
  shard. This release checks the value and does not otherwise use it.
- `shard`: `month` or `year`, default `month`. How the archive is split into files.
  Changing it migrates nothing; readers use each shard's name.
- `min_elapsed`: duration, default `"0s"`. Runs shorter than this are not recorded. Raising
  it deletes nothing, and a later run at a lower value fetches only what is missing. The
  Prometheus server keeps data for a limited time, so collect old months before they age
  out.
- `series_min_elapsed`: duration, default unset. Runs shorter than this are recorded
  without their series. Unset: every recorded run gets its series. Must not be lower
  than `min_elapsed`. Lowering it later fetches only the missing series.
- `mode`: file mode, default `"0644"`. Applied to every shard a command writes or copies,
  so the archive stays readable whatever umask a scheduled collect inherits.
- `cluster`: string, default empty. A label `sgpu store collect` writes with every run and
  pins in each shard. `sgpu scope`, `sgpu view` and `sgpu report` read the archive under
  the empty label, so leave it unset; only `sgpu store verify` reads with the configured
  value.

## view.toml

`view.toml` configures `sgpu view`. Each key is a default that the flag named can
override.

### [view]

- `window`: duration, default `"1h"`. How much of each series to fetch. Each GPU and each
  metric is one range query, so this is the main cost after the selection. Flag:
  `--window`. Environment: `SGPU_VIEW_WINDOW`.
- `step`: integer seconds, 0 or more, default `0`. The sample step; `0` lets `sgpu scope`
  choose from the window. Flag: `--step`. Environment: `SGPU_VIEW_STEP`. The flag and the
  variable are checked by the same rule as the key, before any query: a negative number, a
  fraction such as `0.5` or a float such as `30.0` is refused with an error that names the
  key, the flag or the variable.
- `all_metrics`: boolean, default `false`. Widen to the `[metrics] extended` list of
  `scope.toml`; more columns mean more queries. In the file, a value other than `true` or
  `false`, such as `"false"`, `""` or `0`, is refused. Flag: `--all-metrics`. Environment:
  `SGPU_VIEW_ALL_METRICS`. `1`, `true`, `yes` and `on`, in any case, turn it on; any other
  non-empty value, such as `0` or `false`, turns it off, also when the file turns it on. An
  empty variable overrides nothing.

### [select]

- `mode`: `running` or `finished`, default `running`. `--finished`, or any of `-D`, `-N`,
  `-S`, `-E` or `-t`, selects finished jobs.
- `partition`: string, default empty (every partition). Flag: `-p/--partition`.
  Environment: `SGPU_VIEW_PARTITION`.
- `account`: string, default empty (every account). Flag: `-A/--account`. Environment:
  `SGPU_VIEW_ACCOUNT`.
- `user`: string, default empty. Empty: the current user, unless `all_users` is on or job
  ids are named. Flag: `-u/--user`. Environment: `SGPU_VIEW_USER`.
- `all_users`: boolean, default `false`. Every user's jobs. In the file, a value other than
  `true` or `false`, such as `"false"`, `""` or `0`, is refused. Flag: `--all-users`.
  Environment: `SGPU_VIEW_ALL_USERS`. `1`, `true`, `yes` and `on`, in any case, turn it on;
  any other non-empty value, such as `0` or `false`, turns it off, also when the file turns
  it on. An empty variable overrides nothing. With `all_users` on and a `user` from another
  source, the one higher in the order above wins and the other is cleared; from the same
  source, two flags, two variables or two keys of the file, they are refused.
- `min_elapsed`: duration, default empty. Skip jobs shorter than this; with a partition it
  is the cheapest way to cut the query count. Empty: the `[defaults]` floor of
  `scope.toml` for the mode, `running_min_elapsed` for running jobs when that is set and
  `min_elapsed` otherwise. Flag: `--min-elapsed`. Environment: `SGPU_VIEW_MIN_ELAPSED`.
- `timeout`: seconds, finite and not negative, default `0`. The limit on each Slurm command
  (`squeue`, `sacct`, `scontrol`) and Prometheus query of a fetch: the first one, the fetch
  of finished jobs that follows when named jobs are not running, and each refresh. `0` sets
  none of `sgpu view`'s own: the calls then use `[defaults] timeout` of `scope.toml`, or 60
  seconds when that is `0` too, so `sgpu view` never waits without a limit. A Slurm command
  still running at the limit is killed. When the fetch needs its answer, the first fetch
  fails with an error that names the command, and a refresh keeps the tree on screen and
  shows the error.
- `workers`: integer, 0 or more, default `8`. Concurrent query sets. `0` means the
  default.

## sweep.toml

`sgpu sweep` finds running jobs whose GPUs sit idle, can cancel them, and can tell their
owners. A round has three stages: `--sweep` measures, `--kill` decides and cancels,
`--email` composes and sends notices. A bare `sgpu sweep run` writes nothing.

### How the sweep files fit together

`sgpu sweep` reads one sweep file per run, so the acting stages get files of their own.
Each file must carry every table its stage reads, because nothing is inherited from
another file. The generic example splits them like this:

| File | Used for | Tables |
|---|---|---|
| `sweep.toml` | the scheduled `sgpu sweep run --sweep`, `sgpu sweep config`, `sgpu sweep query` | `[sweep]`, `[query]`, `[paths]`, `[store]`, `[kill]` (labels only), `[mail]` (addresses and `test_email` only), `[operator]` |
| `sweep-enforce.toml` | `sgpu sweep run --config sweep-enforce.toml --kill ...` | `[sweep]`, `[query]`, `[paths]`, `[store]`, `[kill]`, `[kill.only]`, `[kill.never]`, `[operator]` |
| `sweep-email.toml` | `sgpu sweep run --config sweep-email.toml --email ...` and `sgpu sweep recipients` | `[query]`, `[paths]`, `[store]`, `[mail]`, `[mail.only]`, `[mail.never]`, `[operator]` |
| `sweep-health-gate.toml` | the health gate of every stage | `[health]` and its sub-tables |

Keep these tables identical across the files:

- `[paths]` and `[store]`, so every stage uses the same store. Without them a stage file
  writes under `./out`. Setting `SGPU_SWEEP_BASE`, `SGPU_SWEEP_DB` and
  `SGPU_SWEEP_DB_REPLICAS` once for every round does the same job.
- `[sweep] partitions`, `window`, `min_elapsed`, `min_idle` and `idle_gpus` in `sweep.toml` and the
  kill-stage file. Before it cancels a job, the kill stage measures it again with the
  `[sweep]` settings of its own file.
- `[kill] labels` in `sweep.toml` and the kill-stage file. The health gate runs in the
  sweep round and judges with the labels of `sweep.toml`; the kill stage refuses to act on
  labels wider than the ones judged.
- `[operator]`. The operator check reads `[operator]` from the file `--config` names, or
  else from the file that `SGPU_SWEEP_CONFIG` or the search order finds.

Because `sweep.toml` names no `[kill.only]`, a `--kill` round run with it cannot cancel
anything. Because it sets `test_email`, a `--email execute` round run with it is refused.
Only the stage files can act.

`sgpu sweep recipients` and the email stage read `[mail]` from the file in use, so run them
with `SGPU_SWEEP_CONFIG` pointing at the email-stage file, or give `sweep.toml` the same
`recipients_file`, as both examples do.

### [sweep]

- `partitions`: list of partition names, default empty. The partitions to sweep, in
  order. Empty or unset: a round that sweeps refuses to start, and a `--kill` round without
  `--sweep` walks the partitions of `[kill.only] partitions` instead. Flag:
  `--sweep NAME,...`, which replaces the list (`--partition`, repeatable, for
  `sgpu sweep sweep`).
- `window`: duration above 0, default `[defaults] verdict_window` of `scope.toml`. How far
  back the sweep judges each job. Also the default for `[health] max_evidence_age`. Flag:
  `--window`.
- `min_elapsed`: duration, default `"30m"`. Jobs that have run for less are not judged. The
  floor in force is the longer of this and `window`; `sgpu sweep config` says which.
- `min_idle`: duration, default unset. The idle policy: with `idle_gpus = "all"`, every GPU
  must be idle together; with `"any"`, at least one GPU must have its own unbroken idle run.
  The run must reach the newest scrape, and the idle span,
  measured between the first and last fresh scrape, less one scrape interval for timestamp
  skew, is strictly longer than `min_idle`. Unset: `window`. The idle span never exceeds the
  time since the job started. At a 60-second scrape `3h` takes 183 consecutive idle samples:
  their stamps span 10920 seconds, and 10860 is more than 10800. The re-measurement fetches
  three scrape intervals more than `min_idle` or `window`, whichever is longer, so that such
  a run fits with one sample to spare; the verdict is still judged on `window` alone. A
  missed scrape breaks the idle run, and a job whose evidence cannot be established (a stale
  sample, MIG slices, a GPU count that does not match the allocation) does not qualify.
- `idle_gpus`: `"all"` or `"any"`, default `"all"`. With `"all"`, the sweep confirms a job
  only when every GPU of the job is idle together for longer than `min_idle`. With `"any"`,
  the sweep also confirms a job when one GPU or more is idle: that GPU's own means vote
  wasteful in the first measurement, its own unbroken idle run in the second measurement
  is longer than `min_idle`, and the second verdict over the idle GPUs alone is wasteful.
  A refusal of the whole job applies with both values. CPU use is not read for a job confirmed by its
  idle GPUs with `"any"`: it is `wasteful` whatever its CPU use. Thus a job with every GPU
  idle and busy CPUs is `wasteful` with `"any"`, but only `gpu-wasteful` with `"all"`.
  The re-measurement before a cancellation keeps the CPU check, and a job that uses part
  of its GPUs is never canceled with either value. With `"any"`, a round re-measures more
  jobs and the confirmed share rises. Check `[health] max_confirmed_share` before changing
  the rule. The health gate's history check compares runs of the same rule only and is
  `unchecked` for the first runs after a change. The record keys and store columns
  `idle_rule`, `gpus_idle` and `idle_units` record the rule, count and names of the idle GPUs.
- `cpu_jobs`: `true` or `false`, default `false`. With `true`, the sweep also judges jobs
  with no GPU, on their `CPU%` alone. With `false`, the sweep reads only jobs that hold a
  GPU. The classes then have three bases: cpu (`CPU%` alone), gpu (the GPU metrics alone) and
  cpu and gpu (all metrics); see [Job classes](sweep/admin.md#job-classes).
- `cpu_idle_count`: integer, at least 1, default `1`. A job with no GPU is `cpu-wasteful`
  only when this number of its CPUs, or more, are each below 0.5 of one core. The count of
  idle CPUs is a proven minimum that the sweep works out from the mean CPU use, because
  the telemetry has one CPU series for each job and node, not one for each core. The key
  has an effect only with `cpu_jobs = true`. A job below the edge with fewer idle CPUs than
  this counts as `cpu-bad` and gets no warning. One value serves all partitions.
- `workers`: integer, at least 1, default unset. Concurrent query sets. Unset:
  `SLURM_CPUS_PER_TASK` when `sgpu sweep run` runs in a Slurm job, then
  `[defaults] workers` of `scope.toml`. Flag: `--workers`.
- `out_dir`: directory, default `"out"`. Where the stand-alone `sgpu sweep sweep` step
  writes when `--out` is not given. `sgpu sweep run` ignores it and writes under
  `[paths] base`.

`sgpu sweep run` and `sgpu sweep sweep` check every `[sweep]` key when they read the file,
before they make a directory, take the round lock or measure anything. A value of the wrong
type, a table, an empty string or a duration that does not parse is refused with an error
that names the key, and the command exits with status 2. Only a key that is left out takes
its default: `min_idle = ""` is refused, and never read as unset. A flag that replaces a key
is checked by the same rules and refused under its own name: `--window` and `--workers`, and
for `sgpu sweep sweep` also `--partition` and `--out`. So `--window 0s`, `--window ""` and
`--workers 0` are refused, not passed over. `--sweep` with no names, or with an empty value,
still sweeps every partition `[sweep] partitions` lists.

### [query]

- `timezone`: string, default empty. The zone in which `sgpu sweep query` shows times:
  empty or `local` for the machine's own zone, `UTC`, or an IANA name such as
  `America/New_York`. Display only: the store, run ids and `--csv` output stay in UTC.
  Flag: `--timezone` (or `--tz`) of the `sgpu sweep query` commands. A value that is not a
  string, such as `false`, is refused.

### [paths]

- `base`: directory, default `./out` in the working directory. Where a round writes its
  artifacts (`idle_PARTITION.jsonl`, `.csv` and `.health.json`), its decisions under
  `actions/`, its composed notices under `notices/`, and the lock that keeps two rounds
  from running at once. Also the store's directory when `db` is unset. Set it: the
  default writes wherever a round was started. Environment: `SGPU_SWEEP_BASE`. Flag:
  `--base`.
- `db`: file path, default `idle.sqlite3` under `base`. The SQLite store of observations,
  decisions and notices. A relative path resolves against `base`. Kept apart from `base`
  because SQLite needs a filesystem whose locks work. A round makes its directory as it
  makes `base`, and stops before it measures when that directory cannot be made.
  Environment: `SGPU_SWEEP_DB`. Flag: `--db`.
- `db_replicas`: list of file paths, default empty. Read-only copies of the store.
  `sgpu sweep replicate` writes them (nothing in `sgpu sweep run` does), and
  `sgpu sweep query` falls back to them, in order, when the store does not answer within
  `SGPU_QUERY_TIMEOUT` seconds. Empty or unset: no replicas. A single string is one path.
  A replica that is the store itself under any name, through a symbolic link, a hard link or
  a bind mount, makes `sgpu sweep replicate` copy nothing and exit with status 2, because a
  snapshot renamed over the store would lose what a round writes after the snapshot.
  Environment: `SGPU_SWEEP_DB_REPLICAS`, paths separated by `:`. Flag: `--into DIR` of
  `sgpu sweep replicate` copies to one directory instead. `--timeout SECONDS` of
  `sgpu sweep replicate`, default 1800, bounds the snapshot of the store for each replica,
  waiting for its lock included; a snapshot that runs out of time leaves that replica as it
  was, and the command exits with status 1.

`sgpu sweep config path output|store|replicas|actions|notices` prints one resolved,
absolute path, for scripts. A relative `base` resolves against the working directory and a
relative `db` against `base`, once, so `bin/sweep/env.sh` can export the answer and every
later command reads the same file. A path that holds the user and password of a URL is
refused with status 2 and not printed.

Every command that reads `[paths]` checks it first. A `base` or `db` that is not a string,
such as `false` or `0`, is refused with an error that names the key, and the command exits
with status 2; it never reads as unset. So is a `db_replicas` that is neither a string nor
a list of strings, or a list that holds an empty string. Only a key left out, or set to
`""` (or `[]` for `db_replicas`), takes its default.

### [store]

- `nolock`: boolean, default unset. Open the store with SQLite locking off. Unset: off only
  when `db` is under a directory listed in `SGPU_NOLOCK_PATHS`. Use only for read-only
  copies or one writer with no other open connection. A primary that several commands
  open keeps its locks. A value other than `true` or `false`, such as `"false"`, `""` or
  `0`, is refused before any store is opened. Environment: `SGPU_SWEEP_NOLOCK`.
  Flag: `--nolock` of the `load-jobs`, `load-actions` and `replicate` steps.
- `load_timeout`: integer seconds, 0 or more, default `240`. The limit on each step of
  `sgpu sweep run` other than the measurement, the kill stage and the email stage: loading
  into the store, reading it back and the health gate. A step that runs longer is abandoned
  and the round fails; on a file system that hangs rather than failing, this is what ends
  the wait. The kill and email stages are not bounded by it, because an interruption
  between an action and its record would lose the record; each Slurm, Prometheus and mail
  call they make has its own timeout. `0` removes the limit. Environment: `SGPU_SWEEP_LOAD_TIMEOUT`. Flag:
  `--load-timeout`.
- `mode`: file mode, default `"0640"`. Applied to the store whenever it is opened for
  writing and to every replica. Group-only by default, because the store records whose
  jobs were canceled and who was written to.

### [operator]

Who may run the acting commands: `sgpu sweep run`, `sgpu sweep recipients build`, and the
steps `sweep`, `load-jobs`, `health-gate`, `kill-jobs`, `load-actions`, `group-users` and
`email-users`. The first answer comes from Slurm: an account whose
`sacctmgr show user NAME format=AdminLevel` is Operator or Administrator may run them, and
so may root. These keys are read only when Slurm says no or cannot be asked.

- `users`: list of account names, as `id -un` prints them, default empty.
- `groups`: list of Unix group names, default empty. Membership is enough; the primary
  group counts.

Empty or unset: only Slurm's answer counts. The check uses the account the process runs
as, never `$USER`, and no environment variable or flag sets these keys. A refusal exits
with status 77. The read-only commands, such as `sgpu sweep query` and
`sgpu sweep config`, are open to everybody.

## sweep-health-gate.toml

The health gate judges whether a sweep's measurement is believable enough to act on. Each
sweep writes a health snapshot per partition; the gate refuses the round when a bound is
crossed, and the kill stage cancels nothing in a partition whose snapshot is missing,
unjudged, refused or too old, or that the gate would not judge healthy again with these
bounds. The gate also refuses a snapshot that lacks a check: no
maintenance-reservation, node-disruption, node-state, `slurmctld`, scheduler-load or
silent-node result, no status-page result when components apply, or no storage result
when `storage_paths` is set. Only `--skip-health-gate` on the command line, next to
`--kill execute`, makes the kill stage skip the gate; no file or environment variable can.
sgpu 0.1.0 refuses `--kill execute`, so it never skips the gate.

### [health]

A share is a number from 0 to 1, a number of seconds is above 0, and a boolean is `true` or
`false`. A value of the wrong type, out of its range, NaN or infinite is refused with an error
that names the table and the key, before the sweep measures anything or the gate judges a
snapshot, because a check that compares against NaN never refuses.

- `min_series_ratio`: share, default `0.80`. Refuse when fewer than this share of the
  jobs `squeue` lists have series.
- `max_zero_power_share`: share, default `0.50`. Refuse when more than this share of GPUs
  report under 5 W, which reads as an exporter fault rather than idle GPUs.
- `min_coverage`: share, default `0.50`. Refuse when the confirmed jobs have, in the
  median, less than this share of their expected samples; a gap reads as idle. Only the
  observations of the snapshot's own run count; see
  [The health gate](sweep/admin.md#the-health-gate).
- `max_confirmed_share`: share, default `0.50`. Refuse when more than this share of the
  jobs the sweep classified is confirmed idle.
- `max_history_jump`: number, 1 or more, default `3.0`. Refuse when the confirmed share
  exceeds this multiple of the partition's median over its last 20 recorded runs.
- `min_history_runs`: integer from 1 to 20, default `5`. How many recorded runs the history
  check needs before it applies; more than 20 would never be reached, as the check reads 20.
- `max_evidence_age`: duration above 0, default unset. The kill stage refuses a snapshot
  older than this, when the round begins and again just before each scancel. Unset: the
  window the sweep judged. `--stale-ok`, with `--run`, lifts this bound only.
- `refuse_on_maint_reservation`: boolean, default `true`. Refuse when a maintenance
  reservation overlapped the window or ended less than `maint_grace` before it began.
- `maint_grace`: duration, default `"60m"`. The grace period after maintenance; it also
  extends the window in which status page maintenance counts.
- `max_disrupted_share`: share, default `0.30`. Refuse when this share or more of the
  partition's nodes went down, drained or failed during the window.
- `max_unhealthy_nodes_share`: share, default `0.20`. Refuse when this share or more of the
  partition's nodes is down, draining or not responding now.
- `max_silent_nodes_share`: share, default `0.10`. Refuse when this share or more of the
  nodes running jobs reported no GPU metrics.
- `max_slurm_latency_s`: seconds, default `10.0`. Refuse when `scontrol ping` took longer.
- `max_agent_queue`: integer, 0 or more, default `1000`. Refuse when the `slurmctld` agent
  queue holds more requests, from `sdiag`.
- `max_sched_cycle_s`: seconds, default `10.0`. Refuse when the last scheduler cycle took
  longer, from `sdiag`.
- `storage_paths`: list of paths, default empty. Mount points to check with the storage
  script. Empty or unset: storage is not checked.
- `storage_script`: path as a string, default `""` (unset). The storage check executable, run
  for each entry of `storage_paths`. An absolute path is used as written; a relative path
  resolves beside the health file, or beside the sweep file when there is no health file.
  Unset: `bin/health/fs_health.sh` of a source checkout, and nothing in an installed copy.
  Only the empty string is unset. Any value that is not a string, such as `false`, `0` or
  `[]`, in `[health]` or a `[health.PARTITION]` table, is a configuration error that names
  the table and the key, and a sweep stops on it before it reads anything (see
  `[health.PARTITION]`). `sgpu sweep config` reports such a value in either table. When
  `storage_paths` is set and no script exists, every path is reported critical and the
  gate refuses. The program is executed directly, not through `bash`, so it needs execute
  permission and, when it is a script, a `#!` line that names its interpreter. A file that
  is not executable is reported critical for every path, and the gate refuses.
- `storage_timeout_s`: seconds, default `120`. The wall time allowed per path. A script
  that runs longer is killed, and the sweep then waits at most five seconds for it to exit,
  because a process stuck in uninterruptible I/O can outlive the kill. Either way the path's
  health is unknown and the gate refuses.
- `storage_scan_procs`: boolean, default `false`. Let the script scan processes; when off,
  it is called with `--no-procs`.
- `storage_refuse_on_warn`: boolean, default `false`. Refuse on warnings (exit 1), not only
  on critical findings.
- `required_checks`: list of check names, default empty. A check of the partition scope
  in this list that did not run refuses that partition. A check of the cluster scope that did
  not run refuses the round, with a reason that says it is in `required_checks`. A name that
  is not one of the 18 checks below (the 14 checks and the 4 checks of the cpu class) is a
  configuration error. A check of the cpu class in this list has an effect only when
  `cpu-wasteful` is a kill label. With other labels it does not run and refuses nothing.

The `round-gate` step, which decides once for the whole round, reads `[health]` of the top
table for `max_history_jump` and `min_history_runs`, never a `[health.PARTITION]` table, because
the round has no one partition. The round gate also runs `cpu_pooled_share` beside
`pooled_share` when `cpu-wasteful` is a kill label: the rules of `cpu_confirmed_share` and
`cpu_history_jump` over all partitions of the round. The share rule comes first. When it
passes and the snapshots have different `cpu_idle_count` values, the history rule does not
run and the check is `unchecked`. See [Outcomes, scopes and the round
gate](sweep/admin.md#outcomes-scopes-and-the-round-gate).

The gate runs 14 named checks, in this order: `identity`, `series_ratio`, `dark_gpus`,
`confirmed_share`, `coverage`, `history_jump`, `maint_reservation`, `partition_disruption`,
`nodes_now`, `slurm_control`, `scheduler`, `silent_nodes`, `storage` and `status_page`. The
scope of `maint_reservation`, `slurm_control`, `scheduler`, `storage` and `status_page` is the
cluster, and the scope of the others is the partition.

When `cpu-wasteful` is a kill label, the gate runs 4 more checks, 18 in all, each of the
partition scope: `cpu_series_ratio` after `series_ratio`, `cpu_confirmed_share` after
`confirmed_share`, `cpu_history_jump` after `history_jump` and `cpu_silent_nodes` after
`silent_nodes`. With other labels they do not run.

- `cpu_series_ratio` compares the cpu kind jobs with a CPU series to the cpu kind jobs that
  Slurm lists (`cpu_measured_jobs`, `cpu_slurm_jobs`), with the limit key of `series_ratio`.
- `cpu_silent_nodes` compares the nodes with running cpu kind jobs and no fresh CPU series to
  all nodes with running cpu kind jobs (`cpu_silent_node_count`, `cpu_nodes_with_jobs`), with
  the limit key of `silent_nodes`.
- `cpu_confirmed_share` compares `cpu_qualified_jobs` to the cpu kind jobs that were judged
  (`cpu_good_jobs + cpu_bad_jobs + cpu_candidates`), with the limit `max_confirmed_share`.
- `cpu_history_jump` compares the confirmed share of the cpu class to the median of earlier
  rounds of the same partition and the same `cpu_idle_count`; it is `unchecked` with fewer
  than `min_history_runs` such rounds.

Each check gives one outcome: `pass`,
`refused`, `note` or `unchecked`. The gate writes them as the key `checks` of the health
snapshot. A check is `unchecked` when it had nothing to judge:

- `dark_gpus`: no GPU reported `POWER_W`.
- `history_jump`: fewer than `min_history_runs` runs are recorded.
- `scheduler`: `sdiag` gave no figures.
- `storage`: `storage_paths` is not set.
- `status_page`: no `[health.status]` component applies to the partition, or the page could
  not be read and `[health.status] required` is false.

An unchecked result does not refuse, unless the check is in `required_checks`. A note never
refuses.

The storage script is called as `SCRIPT -f PATH -t SECONDS [--no-procs]`, where SECONDS is a
quarter of `storage_timeout_s` and at least 5. It exits 0 when healthy, 1 with warnings and
2 when critical, and reports findings on lines starting `CRIT` or `WARN`. A path whose
script exits 2 refuses the round. Only those three answers count: exit 0 with no `CRIT`
line, exit 1 with a `WARN` line, and exit 2. Any other outcome leaves the path's health
unknown and refuses the round: the script did not finish, was ended by a signal, exited with
another status, or reported findings that disagree with its exit status.

### [health.PARTITION]

Any `[health]` key except the `[health.status]` table can be set for one partition, for
example `[health.gpu_long]` with `max_confirmed_share = 0.30`. A sweep, or a round that
sweeps, checks `[health]` and every `[health.PARTITION]` table when it loads its
configuration, whichever partitions it sweeps. A key or value that a table cannot use stops it
with an error that names the table. Only the operator check comes first: nothing is read from
squeue, Prometheus or Slurm for the sweep. `sgpu sweep config` checks every such table the
same way; on a table it cannot use, it prints the same error and exits with status 2. A table
for a misspelled partition is checked the same way, but it is never used.

### [health.status]

A public status page whose components can refuse a round. It is read only for the
components listed.

- `url`: string, default empty. The page's base URL, an `http://` or `https://` address
  with a host. sgpu reads `URL/v2/components.json` and `URL/summary.json` without a
  credential, so a URL that carries one (`USER:TOKEN@`) is refused. Required when
  components are listed.
- `timeout_s`: seconds, above 0, default `10`. The limit on each fetch as a whole, from the
  lookup of the address to the last byte of the answer. An answer that is not complete by
  then counts as a page that cannot be read.
- `refuse_on`: list of statuses, default
  `["PARTIALOUTAGE", "MINOROUTAGE", "MAJOROUTAGE", "UNDERMAINTENANCE"]`. The component
  statuses that refuse. Allowed: `OPERATIONAL`, `UNDERMAINTENANCE`, `DEGRADEDPERFORMANCE`,
  `MINOROUTAGE`, `PARTIALOUTAGE`, `MAJOROUTAGE`, in any case. Other statuses above
  operational are noted. An empty list refuses on no status; active maintenance still
  refuses.
- `required`: boolean, default `false`. Refuse when the page cannot be read, when a listed
  component is not on it, when a listed component is shown without a status, with a status
  sgpu does not know or in an entry sgpu cannot use, or when the page's incidents cannot be
  read. When false, each of these is a note. An answer that is not JSON, or has no list of
  components that are objects with text names, is a page that cannot be read. An entry
  cannot be used when its status is not text, when its maintenance is not a list of
  objects, or when a maintenance has no start time, or has an end, a duration in minutes or
  a name that sgpu cannot read. The parts of such an entry that sgpu can read still count,
  whatever `required` says: a refusing status refuses, and so does each maintenance with a
  start time that overlaps the window. A maintenance whose end or duration sgpu cannot read
  counts as one with no end.

### [[health.status.components]]

One table per component:

- `name`: string, required. The component's name exactly as the page shows it. A name the
  page does not list is a note, or a refusal when `required` is true, so a rename shows up.
  When the page shows several components with the name, all of them count: any of them in
  a refusing status refuses, whatever the others show, and any of them without a status or
  with an unknown status makes the state unknown.
- `partitions`: list of partition names, optional. The entry applies to these partitions
  only. Empty or unset: every partition.
- `refuse_on`: list of statuses, optional. Replaces `[health.status] refuse_on` for this
  component. Empty: no status of this component refuses.

Every entry is checked when the file loads, whichever partitions it applies to: an entry that
is not a table, has a key not listed here, a `name` that is not a quoted string with text, or
a `partitions` or `refuse_on` that is not a list of quoted strings, such as `refuse_on = {}`,
is refused with an error that names the entry. So is a status in `refuse_on` not among those
allowed for `[health.status] refuse_on`.

Maintenance listed on a component refuses when it overlaps the window plus `maint_grace`.
Its start and end are read in the zone they name: each must be a date and a time to the
second, joined by `T`, with optional fractional seconds and then `Z` or an offset `+HH:MM`
or `-HH:MM`, such as `2026-11-08T12:00:00.000-05:00`. A time in any other form, one without
a zone included, is a time sgpu cannot read. Active incidents on the page are noted.
Answers are cached for two minutes per process, and just before it cancels, the kill stage
checks the page again with an answer at most that old. With no components listed for a
partition, the page is not fetched for it.

## Kill-stage file

The kill-stage file, `sweep-enforce.toml` in the examples, is named with `--config` for
`sgpu sweep run --kill`. `--kill` alone decides and records. `--kill execute` would cancel, and
sgpu 0.1.0 refuses it with exit status 2 before any Slurm command runs: canceling is
implemented and tested against a faked Slurm, and a later release turns it on after a live
test. The labels and allowlists below still decide what the dry run records.
Two different questions are kept apart: `[sweep] partitions` says where to look, and
`[kill.only]` says what may be touched among the jobs found there.

### [kill]

- `max_kills`: integer, 0 or more, default `20`; anything else is refused. When more jobs
  qualify in a partition than this, the kill stage refuses the whole round for that
  partition: it cancels none of them, not the first `max_kills`. That many at once usually
  means the exporters stopped reporting.
  Applies only with `--kill execute`, which sgpu 0.1.0 refuses. Environment:
  `SGPU_SWEEP_MAX_KILLS`. Flag: `--max-kills` of `sgpu sweep kill-jobs`.
- `labels`: list, default `["wasteful"]`. The verdicts acted on: `wasteful` (the whole
  job, CPU included, was judged wasteful by the sweep and again by the confirmation) and
  `gpu-wasteful` (its GPU metrics alone were), which widens the set, and `cpu-wasteful` (a job
  with no GPU, judged on its `CPU%` alone). A label acts only on its job kind: `wasteful` and
  `gpu-wasteful` select gpu kind jobs, and `cpu-wasteful` selects cpu kind jobs. A gpu kind
  job is never selected on CPU metrics alone. `cpu-wasteful` needs `[sweep] cpu_jobs = true`;
  else the config is refused with `[kill] labels: 'cpu-wasteful' needs [sweep] cpu_jobs = true`.
  Empty or unset:
  `["wasteful"]`. Unknown words are refused. The health gate must have judged the same
  labels; see [How the sweep files fit together](#how-the-sweep-files-fit-together).
  Environment: `SGPU_SWEEP_KILL_LABELS`, comma separated. Flag: `--kill-labels` of
  `sgpu sweep kill-jobs`.
- `cpu_grace`: duration above 0 such as `"6h"`, default `"24h"`. A cpu kind job is selected
  only when a warning of the class `cpu-wasteful` was sent for this job and this start time,
  and that warning is older than `cpu_grace`. Else the job is skipped with `no warning sent`
  or `warned less than GRACE ago`, where GRACE is the value, for example
  `warned less than 24h ago`. A requeued job has a new start time and needs a new warning.
  Only a notice that the email stage sent counts; a notice of its test mode or of a dry run
  does not. The key has no effect on gpu kind jobs. In this version no second source for the
  CPU time exists, so a cpu kind job that passes each check stays a planned decision with the
  detail `no second source for the CPU time`; it is not canceled in any mode.
- `run`: string, default unset. Which stored observations to act on when the round does
  not sweep: a run id, an index from `sgpu sweep query hist` (1 is the newest), a range
  such as `2-5`, a date prefix, or `latest`; several separated by commas. The stage acts
  on one run per partition, the newest of those named. Unset: the round's own sweep, or
  each partition's last loaded artifact. A round with `--sweep` ignores it and says so.
  A value that is not a string, such as `false`, `0` or a list, is refused when the file
  is read. Environment: `SGPU_SWEEP_RUN`. Flag: `--run`.
- `never_kill`: list of names, default empty. The older form of `[kill.never]`: each name
  is matched against the user and the account, so it cannot spare an account without
  sparing a user of the same name. Empty or unset: spares nobody. Environment:
  `SGPU_SWEEP_NEVER_KILL`, comma separated, which adds to the file's list.
- `gres_in_minor_order`: list of node names, default empty. The nodes whose GRES list an
  administrator has verified to be in minor order: on each, the GPU at Slurm's index i has
  minor number i. An entry is a node name or a Slurm hostlist such as `"gpu[01-04,07]"`, which
  sgpu expands itself without asking Slurm; a form that only `scontrol show hostnames` expands,
  such as `"gpu[1-2]a[3-4]"`, a name with a space or a bracket, an empty entry and a bare
  string are refused when the file is read. Just before a cancellation, the kill stage accepts
  a node where the job holds some of the GPUs only when the node is listed here; on a node not
  listed, only a job that holds every GPU of the node may be canceled. Empty or unset: no node
  is listed. How to verify a node:
  [Which GPUs belong to a job](sweep/admin.md#which-gpus-belong-to-a-job). Applies only with
  `--kill execute`, which sgpu 0.1.0 refuses.

### [kill.only]

The allowlist. Keys `partitions`, `accounts` and `users`, each a list of names, default
empty. A job may be canceled when it matches any non-empty list: the three lists are
alternatives, so adding a list widens what may be canceled. Matching is exact and case
sensitive; names are stripped of surrounding spaces, and an empty name is refused, as is a
list written as a bare string (see [Value formats](#value-formats)).

An empty or unset `[kill.only]` permits no cancellation: with no list naming anything,
every job is refused with the reason recorded. To stop canceling, do not run the
stage; to cancel, name at least one partition, account or user.

Write `[kill.only]` and `[kill.never]` after every plain `[kill]` key: in TOML, a key
written below a table heading belongs to that table.

### [kill.never]

Keys `partitions`, `accounts` and `users`, each a list of names, default empty. A job
matching any of them is never canceled, whatever `[kill.only]` says, and the recorded
reason names this table. `never_kill` and `SGPU_SWEEP_NEVER_KILL` add their names to both
`users` and `accounts` here. Empty or unset: spares nobody. Matching is as for
`[kill.only]`.

### [kill.PARTITION]

`max_kills`, `labels`, `never_kill` and `cpu_grace` can be set for one partition, for example
`[kill.gpu]` with `max_kills = 10`. Labels set here can only narrow the `[kill]` list,
because the health gate judges each partition against `[kill] labels`; `never_kill` set
here adds to the `[kill]` list for that partition. Other keys written there have no
effect, and per-partition `only` and `never` tables are refused. The kill stage checks
`[kill]` and every `[kill.PARTITION]` table before it selects any job, whichever partitions it
acts on, and a round checks them when it loads its configuration. A misspelled sub-table is
read as the table of a partition and checked the same way, so `[kill.neevr]` with `users` is
refused: `users` is not a `[kill]` key. `--kill execute` is refused before these checks.
`sgpu sweep config` checks every `[kill.PARTITION]` table as the kill stage does; on a table
the kill stage would refuse, it prints the same error and exits with status 2.

Before canceling, the kill stage checks each job against Slurm again (same user,
partition, account, start time, GPU and node counts, and still running), avoids jobs on
nodes with problems, and measures the job once more; a job that fails any of these is
skipped with the reason.

## Email-stage file

The email-stage file, `sweep-email.toml` in the examples, is named with `--config` for
`sgpu sweep run --email`. `--email` alone composes and records notices and sends nothing;
`--email test` sends every notice to `test_email`; `--email execute` sends to the users.

### [mail]

- `recipients_file`: path, default unset. The file that maps usernames to addresses; see
  [Recipients file](#recipients-file). A relative path resolves against the directory of
  the sweep file in use; prefer an absolute one. A missing file reads as empty, so every
  notice is skipped unless `domain` is set. A file that cannot be looked up or read is
  refused, never read as empty. Unset: no addresses. Environment:
  `SGPU_SWEEP_RECIPIENTS`. Flag: `--recipients` of `sgpu sweep email-users`, and `--out` of
  `sgpu sweep recipients build`.
- `unknown_recipients`: path, default unset. Where usernames with no address are written,
  in the recipients file format with empty addresses, merged and never overwritten; one
  that cannot be looked up or read is left as it is. A
  relative path resolves like `recipients_file`. Unset: nothing is written; the store
  records them either way. Environment: `SGPU_SWEEP_UNKNOWN_RECIPIENTS`.
- `domain`: string, default unset. A fallback address `USER@DOMAIN` for users the
  recipients file does not name. Unset: no fallback, so an unnamed user gets no notice.
  Environment: `SGPU_SWEEP_MAIL_DOMAIN`.
- `from_address`: address, default `sgpu-sweep@localhost`. The sender, and under `oauth`
  the mailbox the message is sent as, which must be the mailbox the application is
  allowed to send as. `oauth` refuses an address without a domain or at `localhost`.
  Environment: `SGPU_SWEEP_MAIL_FROM`.
- `reply_to`: address, default unset. Sent as `Reply-To`, and in the Microsoft Graph
  payload. Unset: no `Reply-To`. Environment: `SGPU_SWEEP_MAIL_REPLY_TO`.
- `transport`: `oauth` or `sendmail`, default `oauth`. `oauth` sends through Microsoft 365
  over the Microsoft Graph API; `sendmail` hands the message to the local mail transfer
  agent. Unknown names are refused. Environment: `SGPU_SWEEP_MAIL_TRANSPORT`.
- `sendmail`: path, default `/usr/sbin/sendmail`. The program `sendmail` runs, as
  `PROGRAM -t -oi`. The sgpu container has no such program, so a round run in it refuses
  this transport unless the program named here was bound in; see
  [Running sgpu from a container](../container/README.md#mail).
  Environment: `SGPU_SWEEP_SENDMAIL`.
- `oauth_credentials`: path, default unset. The file holding the Microsoft 365 tenant,
  client id and client secret; see [Credential files](#credential-files). A relative path
  resolves like `recipients_file`. Unset: the three values must come from the
  environment. Environment: `SGPU_SWEEP_O365_CREDENTIALS`.
- `oauth_token_cache`: path, default unset. Where to keep the access token between rounds.
  Unset: nothing is written and each round asks for a token. A relative path resolves like
  `recipients_file`. Environment: `SGPU_SWEEP_O365_TOKEN_CACHE`.
- `template`: path, default unset. The plain-text notice template; see
  [Notice templates](#notice-templates). A relative path resolves against the directory of
  the sweep file in use, so the same spelling works wherever the files are deployed.
  Unset: the built-in wording. Keep a site's template with its other files, not in
  `examples/`, which an upgrade replaces. Environment: `SGPU_SWEEP_MAIL_TEMPLATE`.
- `html_template`: path, default unset. The HTML half of the notice. Unset: the `.html`
  file beside a `.txt` template, when there is one; with neither, the plain text is sent
  in a fixed-width block. Refused unless `template` is set. A relative path resolves like
  `template`. Environment: `SGPU_SWEEP_MAIL_TEMPLATE_HTML`.
- `template_metrics`: list of column headings, default unset. The measured columns of the
  job table, in order, such as `CPU%`, `GPU%`, `SM_ACT%`, `TENSOR%`, `MEM%`, `DRAM%` and
  `POWER_W`; a heading the jobs do not carry shows `-`. Empty or unset: `CPU%`, `GPU%`,
  `SM_ACT%` and `TENSOR%`, narrowed to those the jobs carry. `MEM%` is shown as `GMEM%`.
  More columns can push a line past the 78 characters a plain-text message is read at.
- `test_email`: address, default unset. The only address `--email test` sends to; the
  intended recipient stays on the message as `X-Waste-Sweep-Would-Go-To`. `--email test`
  is refused while it is unset, and `--email execute` is refused while it is set. A test
  send is recorded `planned`, not `done`, so the user is still owed the notice.
  Environment: `SGPU_SWEEP_MAIL_TEST_EMAIL`.
- `copy_email`: address, default unset. A blind copy of every notice, for an archive. Not
  sent under `--email test`. Environment: `SGPU_SWEEP_MAIL_COPY`.
- `since`: duration or UTC time, default `"24h"`. How far back `--email` without `--kill`
  looks for decisions nobody has been told about, as a duration counted back from now or
  a timestamp such as `2026-11-01T00:00:00Z`. It bounds the first round after the stage is
  switched on. Naming a run, with `run` or `--run`, drops it. Environment:
  `SGPU_SWEEP_SINCE`. Flag: `--since`.
- `run`: string, default unset. Which stored observations the notices are about, in the
  grammar of `[kill] run`. `latest` is the value for a file: the store keeps one row per job
  run and action, so a fixed run id means whatever decision still points there. Unset: every
  pending notice within `since`. Environment: `SGPU_SWEEP_RUN`. Flag: `--run`.
- `notify`: string, or a list of strings, default `decided`. What the notices are about:
  `decided` (a kill was decided, planned or done), `killed` (Slurm confirmed the job canceled
  after `scancel`), `wasteful`, `gpu-wasteful` or `cpu-wasteful` (the sweep confirmed the job,
  whether or not anything was decided). The last three are warnings: they reach jobs no kill
  stage considered and carry their own `${OUTCOME}` sentence. A list may hold only the
  warnings; a job in more than one listed class gets one notice, for the first of `wasteful`,
  `gpu-wasteful`, `cpu-wasteful`. `cpu-wasteful` needs `[sweep] cpu_jobs = true`. A class
  with a warning and no kill label gets its warnings from a round with `--email` and without
  `--kill`. The
  environment variable and the flag take the words separated by commas. Since this release
  cancels no job and records no new cancellation, a `killed` notice is only about a
  confirmed cancellation already in the store, such as one loaded with
  `sgpu sweep load-actions` from earlier history. An `--email` round without `--kill`
  selects such a record within its `since` or `run` whatever `notify` says. Environment:
  `SGPU_SWEEP_NOTIFY`. Flag: `--notify`.

Every key above except `template_metrics` is a string; `notify` can also be a list of
strings. A value of another type, such as `false`, `0` or a list for a key that takes one
string, is refused with an error that names the key, by `sgpu sweep run` before it measures
anything and by `sgpu sweep config`, and the command exits with status 2.
`""` is the same as leaving the key out.

### [mail.only] and [mail.never]

Keys `partitions`, `accounts` and `users`, each a list of names, default empty, matched as
for `[kill.only]`, per job rather than per user. An excluded job is recorded as a skipped
notice naming the table.

- `[mail.only]`: who may be written to. An empty or unset `[mail.only]` restricts
  nothing: everybody with an address may be written to. When any list names something,
  only matching jobs are.
- `[mail.never]`: never written to, whatever `[mail.only]` says. Empty or unset: nobody is
  excluded. Environment: `SGPU_SWEEP_NEVER_MAIL`, comma separated, adds its names to both
  `users` and `accounts`.

Prefer `users` and `partitions`: on the `--email` route without `--kill`, a job's account
comes from its observation row, which a decision may lack. Write these tables after every
plain `[mail]` key. Any other table under `[mail]`, such as a misspelled `[mail.onyl]`, is
refused by every command that reads `[mail]` and by `sgpu sweep config`, with exit status 2.

## Notice templates

A notice is one message with a plain-text part and an HTML part. Templates use Python's
`string.Template`: a placeholder is written `${NAME}` and a literal dollar sign `$$`.
Unknown placeholders are left as written, but a known name is replaced even without the
braces, so a shell line such as `$USER` would show the recipient's name; write `$$USER`.
Without a template, the built-in wording is used.

| Placeholder | Value |
|---|---|
| `${USER}` | the Slurm username |
| `${COUNT}` | how many jobs the notice covers |
| `${JOB_WORD}` | `job` or `jobs`, agreeing with `${COUNT}` |
| `${JOBS}` | the job table as padded text: per partition, a heading, a row per job and the reason it was judged idle |
| `${PARTITIONS}` | the partitions involved, comma separated |
| `${BATCH}` | the notice run this message belongs to, as recorded in the store |
| `${OUTCOME}` | a paragraph saying whether the jobs were canceled, only selected, or only measured |
| `${OUTCOME_BRIEF}` | the same in one or two sentences |
| `${JOBS_TABLE}` | HTML only: the job table as an HTML `<table>` |

### Plain-text template

- A template must contain `${OUTCOME}` or `${OUTCOME_BRIEF}`; one without either is
  refused, because that sentence is what tells a dry run from a cancellation.
- An optional first line `Subject: ...` sets the subject, and is itself substituted.
  Without it, the built-in subject is used.
- HTML tags in the plain template produce a warning: the plain part is not rendered as
  markup.
- Keep lines to 78 characters.

### HTML template

- Must contain `${JOBS_TABLE}` or `${JOBS}`, and is refused unless `[mail] template` is set
  too: one message has one subject and one wording.
- Has no `Subject:` line.
- Every value is HTML-escaped except `${JOBS_TABLE}`.
- Placeholders are substituted inside HTML comments as well, so a template should carry
  none.
- Use inline `style` attributes only: mail clients drop `<style>` blocks and external
  style sheets.

## Recipients file

The recipients file maps Slurm usernames to addresses, one TOML key per user:

```toml
alice = "alice@example.org"
"first.last" = "first.last@example.org"
```

Quote a username containing anything other than letters, digits, `_` and `-`. Tables in
the file are ignored. The file names people, so keep it out of version control; the
`.gitignore` of the repository excludes `recipients.toml`.

`sgpu sweep recipients build ROSTER.csv` writes it from a roster with one
`username,address` pair per line; further columns are ignored, a first row whose first two
cells read like `username` or `email` is skipped as a heading, an address needs exactly one
`@`, no spaces and a dot in its domain, and a username listed twice keeps its first
address. The command merges into the existing file, where an entry already present wins
unless `--force` is given, so a correction made after a bounce survives the next roster
update. `--force` takes the roster's address only for the users the roster names; a user
the roster leaves out stays in the file either way, so remove one by hand. `--no-write`
reports without writing; `--out PATH` writes somewhere other than
`[mail] recipients_file`. The file is written with mode 0640 and holds the entries only,
without comments; standard error says which roster it came from and when. A comment line in
an older file is still read, since it is valid TOML, and is not written back.

`sgpu sweep recipients check [--since 30d]` lists the users whose notices were skipped for
want of an address and the confirmed users the file does not name. `--since` takes an age,
a whole number with `s`, `m`, `h` or `d` (default `30d`), or a UTC instant such as
`2026-11-01` or `2026-11-01T09:00:00Z`.

The `unknown_recipients` file has the same format, with an empty address for each
username and no comments. Fill in an address and move the line into the recipients file.
Each round merges new names into it and never removes one, so delete a line by hand once it
has moved. The store records the same users as skipped notices, and
`sgpu sweep recipients check` reads them back; the store is the authority if the two
disagree.

## Credential files

Credentials never go in a configuration file. `sgpu sweep config` prints every key of
every table, so a secret written in `sweep.toml` would be shown to anyone who runs it.
Keep each credential in a file of its own, outside the checkout and outside any directory
others can read, and name that file in the configuration.

### Prometheus credential

`[prometheus] credentials_file` names a file holding `USER:TOKEN` on one line, exactly as
issued; sgpu percent-encodes each part before it splices them into the URL. Its mode
must allow nobody but the owner (`chmod 600`); a file with any permission for group or
other is refused. `sgpu scope config` shows the endpoint with any credential replaced by
`***`, and so do `sgpu scope probe`, `sgpu sweep preflight` and the errors that name an
endpoint. `SGPU_SCOPE_PROM_URL` may carry a full URL instead, with each reserved
character of its credential percent-encoded.

### Microsoft 365 credentials

`[mail] oauth_credentials` names a TOML file with three keys:

```toml
tenant_id = "..."
client_id = "..."
client_secret = "..."
```

Each value can also come from `SGPU_SWEEP_O365_TENANT_ID`, `SGPU_SWEEP_O365_CLIENT_ID` and
`SGPU_SWEEP_O365_CLIENT_SECRET`, which win over the file. A world-readable file is
refused and a group-readable one draws a warning; use `chmod 600`. The application needs
the Mail.Send application permission, and an Exchange application access policy that
limits it to `from_address`. `sgpu sweep email-users --check-transport` asks for a token
and reports the tenant, the client id and the length of the secret, never the secret.

The token cache named by `oauth_token_cache` holds an access token, never the secret. It
is written with mode 0600, read back only while it is a private regular file owned by the
account running the round, and is always safe to delete. A cache that cannot be read, or
whose token or expiry is not valid, is ignored and replaced.

A token answer is used only when it is a JSON object of at most 1 MiB with an
`access_token`, a `token_type` of `Bearer` when it has one, and an `expires_in`, when it has
one, that is a positive whole number of seconds, as a JSON number or a string of digits. A
lifetime over 86400 seconds is taken as 86400. Any other answer fails the send before mail
goes out: the notice is recorded `failed` and stays owed, and the error names nothing from
the answer. `--check-transport` reports such an answer as unusable, not as a refusal of the
credentials.

## Environment variables

| Variable | Effect |
|---|---|
| `SGPU_SCOPE_CONFIG` | names `scope.toml` |
| `SGPU_SCOPE_PROM_URL` | replaces `[prometheus] url`; `credentials_file` is then not read |
| `SGPU_SCOPE_STORE_NOLOCK` | `[store] nolock` of `scope.toml` |
| `SGPU_STORE_CONFIG` | names `store.toml` |
| `SGPU_VIEW_CONFIG` | names `view.toml` |
| `SGPU_VIEW_WINDOW`, `SGPU_VIEW_STEP`, `SGPU_VIEW_ALL_METRICS` | `[view]` keys |
| `SGPU_VIEW_PARTITION`, `SGPU_VIEW_ACCOUNT`, `SGPU_VIEW_USER`, `SGPU_VIEW_ALL_USERS`, `SGPU_VIEW_MIN_ELAPSED` | `[select]` keys |
| `SGPU_SWEEP_CONFIG` | names the sweep file |
| `SGPU_SWEEP_HEALTH_CONFIG` | names the health gate file |
| `SGPU_SWEEP_BASE`, `SGPU_SWEEP_DB`, `SGPU_SWEEP_DB_REPLICAS` | `[paths]` keys |
| `SGPU_SWEEP_NOLOCK`, `SGPU_SWEEP_LOAD_TIMEOUT` | `[store]` keys of the sweep file |
| `SGPU_SWEEP_MAX_KILLS`, `SGPU_SWEEP_KILL_LABELS`, `SGPU_SWEEP_NEVER_KILL` | `[kill]` keys |
| `SGPU_SWEEP_RUN` | `[kill] run` and `[mail] run` |
| `SGPU_SWEEP_RECIPIENTS`, `SGPU_SWEEP_UNKNOWN_RECIPIENTS`, `SGPU_SWEEP_MAIL_DOMAIN`, `SGPU_SWEEP_MAIL_FROM`, `SGPU_SWEEP_MAIL_REPLY_TO`, `SGPU_SWEEP_MAIL_TRANSPORT`, `SGPU_SWEEP_SENDMAIL` | `[mail]` keys |
| `SGPU_SWEEP_O365_CREDENTIALS`, `SGPU_SWEEP_O365_TOKEN_CACHE`, `SGPU_SWEEP_MAIL_TEMPLATE`, `SGPU_SWEEP_MAIL_TEMPLATE_HTML` | `[mail]` keys |
| `SGPU_SWEEP_MAIL_TEST_EMAIL`, `SGPU_SWEEP_MAIL_COPY`, `SGPU_SWEEP_SINCE`, `SGPU_SWEEP_NOTIFY` | `[mail]` keys |
| `SGPU_SWEEP_NEVER_MAIL` | adds names to `[mail.never]` users and accounts |
| `SGPU_SWEEP_O365_TENANT_ID`, `SGPU_SWEEP_O365_CLIENT_ID`, `SGPU_SWEEP_O365_CLIENT_SECRET` | the Microsoft 365 credentials, over the credentials file |
| `SGPU_QUERY_TIMEOUT` | seconds `sgpu sweep query` waits for each store location, default 60; a value that is not a finite number, 0 or more, is ignored |
| `SGPU_NOLOCK_PATHS` | directories for read-only copies or one writer with no other open connection; see below |
| `SGPU_LOCK_PROBE_SECONDS` | seconds a writer or sweep round waits for a test lock before refusing without writing, default 15; 0 turns the check off; see below for scripts |
| `SLURM_TIME_FORMAT` | none: each Slurm command sgpu reads a timestamp from runs with `standard`, and the calling shell keeps its own value |

`SGPU_NOLOCK_PATHS` lists directories, separated by `:`, for read-only copies or one
writer with no other open connection. A store or archive under one of them is opened
with SQLite locking off unless its `nolock` key or variable says otherwise; the variable
beats the key, and the key beats this list. It has no default: unset, every path locks
normally. A primary that several commands open keeps its locks. NFS stores keep all
locks on with a filesystem whose lock service works between hosts; see
[stores on NFS](deployment.md#stores-on-nfs) for the measurements and two-host check.
With `local_lock=flock`, `local_lock=posix` or `local_lock=all`, other hosts do not
see the locks.

On NFS, a copy that `sgpu store backup` or `sgpu sweep replicate` replaces disappears
for a reader on another host that has it open, and SQLite reports `disk I/O error`.
`sgpu scope` and `sgpu sweep query` then open the copy again and read once more; a
second failure is reported as before.

Before a store writer takes an archive or part lock, `SGPU_LOCK_PROBE_SECONDS` bounds a
test lock on `.sgpu-lockprobe` in that directory in a child process. This covers
`collect`, `collect --out`, `merge` and `refresh-identity`. A sweep round, `load-jobs`,
`load-actions`, `fill-starts --write`, and an armed `kill-jobs` or `email-users` stage
make the same test in the directory of the sweep store, before any round lock is taken.
The round lock is a holder file and needs no lock service; the sweep store does. A sweep
store that is opened with locking off, or whose directory does not exist yet, is not
tested. If the
lock service does not answer within the limit, the command refuses before writing
anything, with a message naming the directory. The default is 15 seconds; 0 turns the
check off. The value is digits with an optional decimal part. The next run of the same
command goes on from the stored state. A dry run of merge tests the lock file of a part
and creates nothing. For the script deadline, message and exit status, see
[the deploy lock](deployment.md#the-deploy-lock).

No environment variable arms a stage. Only the word on the command line does:
`--kill execute` for cancellation (refused in sgpu 0.1.0), `--email test` or `--email execute`
for mail.

## What sgpu sweep config prints

`sgpu sweep config` reports the sweep file in use, the health gate file, the output and
store paths, and then every key of every table, resolved, with a `*` beside the keys the
file sets and a note on what an unset key means. After the `[sweep]` keys comes a table of
the job classes: one line for each class with its job kind, whether `[mail] notify` gives
it a warning, and whether `[kill] labels` and each `[kill.PARTITION]` give it a
cancellation. Values from the file are printed as
written, except that the user and password of a URL are shown as `***`; even so, a
credential must never be a value. The file names and the output and store paths at the top
are masked the same way, also when a path joins such a URL to another directory.
Per-partition tables are printed with their keys and values, and each `[kill.PARTITION]` and
`[health.PARTITION]` table is first checked as the stage that reads it checks it. These two
are the only sections read per partition. A last
section lists the environment variables that are set and the keys they
override, with their values, masked the same way; `SGPU_SWEEP_O365_CLIENT_SECRET` is
shown as `***` whole. The command never opens the credentials file: `oauth_credentials`
is printed as a path. A key that a round would refuse is refused here too, with the same
error, and the command exits with status 2: an unknown or malformed `[sweep]`,
`[kill.PARTITION]`, `[health]` or `[health.PARTITION]` key is never printed as if it were in
force, and neither is a table that no stage reads, such as `[mail.onyl]`.

`sgpu sweep config defaults` prints the built-in values with no file applied, and
`sgpu sweep config path NAME` prints one resolved, absolute path for scripts. A path that
holds the user and password of a URL is not printed: the command names it masked and exits
with status 2, since a masked path would name another file.

## The example profiles

Both profiles have the same nine files: `scope.toml`, `store.toml`, `view.toml`,
`sweep.toml`, `sweep-health-gate.toml`, `sweep-enforce.toml`, `sweep-email.toml`,
`email_template.txt` and `email_template.html`. Every file loads through the real
loaders, which `tests/test_examples.py` checks. `src/sgpu/scope/config.example.toml`,
printed by `sgpu scope config --example`, is the generic `scope.toml`, and
`sgpu view config --example` prints the generic `view.toml`.

### generic

A cluster with two GPU partitions, `gpu` and `gpu_long`. Prometheus is at
`https://prometheus.example.org`; the archive and the sweep store live in
`/srv/sgpu/store`, with a read-only replica in `/scratch/sgpu/store`; round output goes to
`/scratch/sgpu/sweep`. The sweep judges a 3 hour window, the kill stage may cancel only in
`gpu` and never jobs of the `hpc-staff` account, notices go out through the local
`sendmail` from `hpc-notices@example.org`, and the service account `svc-sgpu` may run
rounds. Most other values are the built-in defaults, written out so that each can be
changed in place.

`[site] cluster_label = ""` differs from the default `"slurm_cluster"`: the profile
assumes a Prometheus that serves this one cluster, so finding a job's GPUs puts no cluster
filter on the join series and works whether or not they carry a cluster label. Where one
Prometheus serves several clusters, set it to the label that carries the Slurm cluster name
on the join series, so that equal job ids on two clusters are kept apart.

### How the Kempner profile differs

- Prometheus: no URL and no credential in any file.
  `site_prom_config_path = "/usr/local/bin"` reads the endpoint from the jobstats
  `config.py` there, and `sampling_period = 60` matches the jobstats scrape interval.
- Labels: `cluster_label = "slurm_cluster"`, the label the Kempner exporter puts on
  `nvidia_gpu_jobId`. It is also the built-in default, so a Kempner `scope.toml` that does
  not set the key behaves the same.
- Partitions: the eleven Kempner GPU partitions, swept in the order listed.
  `kempner_interactive` is not swept, because its sessions are too short for a verdict,
  and `kempner_gpu_priority` and `kempner_requeue` are not swept by request. The archive
  collects every partition matching `kempner*`; `kempner_*` would miss `kempner`.
- Policy: a 180 minute window, a 30 minute runtime floor, and `min_idle` left at the
  window. The health bounds are the deployed values, which equal the defaults.
- Storage: three locations, as placeholders that keep the layout. The read-write primary
  is on `/n/holystore01/LABS/<lab>/...`, a Lustre filesystem with working locks; the
  read-only replicas are on `/n/holylfs06/LABS/<lab>/...` and `/n/netscratch/<lab>/...`.
  `store.toml` collects into the primary with parts under it, and the sweep store sits in
  the primary with one replica in each read-only location, in the same order.
  `/n/netscratch` is NFS. The replicas there are read-only copies, the one case for
  `SGPU_NOLOCK_PATHS`; the primary keeps its locks: see
  [stores on NFS](deployment.md#stores-on-nfs).
- Kill stage: `[kill.only] accounts = ["kempner_dev"]`. Only that account's jobs may be
  canceled, with the cap of 20 per partition, acting on the latest stored run.
- Email stage: Microsoft 365 over OAuth, with the credentials file and token cache in a
  lab administration directory, outside any personal directory. `from_address`, `reply_to`
  and `copy_email` are placeholders at `example.org`: the deployment sends as a service
  mailbox and directs replies to the FAS Research Computing help desk. Notices are
  warnings (`notify = "wasteful"`) about the latest run, limited to the eleven partitions.
  There is no `test_email` in the stage file; set `SGPU_SWEEP_MAIL_TEST_EMAIL` for a test
  send.
- Health gate: the FAS RC status page `https://status.rc.fas.harvard.edu`, read for six
  components: `SLURM Scheduler - Cannon`, `Kempner Cluster GPU`,
  `Netscratch (Global Scratch)`, `HolyLFS06 (Tier 0)`, `Infiniband - Holyoke/MGHPCC` and
  `Network - Holyoke/MGHPCC`. The storage check is off. To turn it on, add these lines to
  `[health]`:

  ```toml
  storage_paths = ["/n/netscratch", "/n/holylfs06"]
  storage_timeout_s = 120
  ```

  Each entry of `storage_paths` must be a mount point as listed in `/proc/mounts`, and both
  of these are. The Kempner deployment runs from a source checkout, so the gate runs the
  checkout's `bin/health/fs_health.sh` and needs no `storage_script`. An installed copy has
  no default script: set `storage_script` to a script that follows the interface above, or
  the gate refuses every round. `storage_timeout_s = 120` is the default, written out so
  that it can be changed in place.

- Templates: the Kempner AI Cluster subject, a link to
  `https://github.com/KempnerInstitute/sgpu`, the directory where users find sgpu (with
  `<lab>` for the lab directory), and the support route: a ticket to
  `rchelp@rc.fas.harvard.edu` or Kempner Office Hours.
- `[query]` and `[operator]` are left out: times show in the machine's zone, and Slurm's
  operator list decides who may run rounds. `view.toml` is the generic one.

`<lab>` stands for the lab directory that holds each path. Replace it, and the
`example.org` addresses, before use.

### Supplying another cluster's values

1. Copy `examples/generic/` to `configfiles/` of a source checkout, or to one directory
   that `SGPU_SCOPE_CONFIG`, `SGPU_STORE_CONFIG`, `SGPU_VIEW_CONFIG` and
   `SGPU_SWEEP_CONFIG` point into. A health file beside `sweep.toml` is found without a
   variable.
2. In `scope.toml`, point `[prometheus]` at your endpoint, run `sgpu scope probe` and fix
   `[site]` if the labels differ, and list your archive locations. Keep
   `cluster_label = ""` unless one Prometheus serves several clusters; then name the label
   that carries the Slurm cluster on the join series.
3. Put your partitions in `[sweep] partitions` of `sweep.toml` and the kill-stage file, and
   matching patterns in `[store] partitions` of `store.toml`.
4. Set `[paths]` and `[store]` identically in the three sweep files, and keep each store on
   a filesystem whose lock service works between hosts, including NFS with all locks on.
   Use `SGPU_NOLOCK_PATHS` only for read-only copies or one writer with no other open
   connection. A primary that several commands open keeps its locks.
5. Decide what may be canceled: name it in `[kill.only]`. Until you do, the kill stage
   cancels nothing.
6. Fill in `[mail]`: the recipients file, the sender, the transport and its credential
   file, and edit the two templates.
7. List your status page components in `[health.status]`, or leave the table out.
8. Check each file with `sgpu scope config`, `sgpu store config`, `sgpu view config` and
   `SGPU_SWEEP_CONFIG=FILE sgpu sweep config`, then run `sgpu sweep run --sweep` and the
   dry stages before arming anything.
