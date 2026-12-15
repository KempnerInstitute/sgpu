---
name: sgpu-jobs
description: "Report how Slurm jobs used their CPU, memory and GPUs with the read-only sgpu tools (sgpu scope, sgpu view, sgpu report): one job, a user's running or finished jobs, the jobs of a partition or an account, a time window, or one efficiency category. Use when the user asks how a job or their jobs performed, asks for GPU utilization or efficiency of jobs, or names sgpu scope, sgpu view or sgpu report. Not for sgpu sweep or sgpu store, and not for submitting or canceling jobs."
argument-hint: "[JOBID...] [running|finished] [-p PARTITION] [-u USER] [-A ACCOUNT] [-D DAYS]"
---

# sgpu jobs

Report on Slurm jobs with three read-only tools:

| tool | output |
|---|---|
| `sgpu scope` | tables, CSV and terminal charts: one row per job, node or GPU |
| `sgpu view` | the same measurements as a tree: user, job, node, GPU, sample |
| `sgpu report` | one self-contained HTML page: the table and the series |

Rules:

- Run only `sgpu scope`, `sgpu view` and `sgpu report`. Never run `sgpu sweep` or `sgpu store`.
- Never cancel, hold or change a job.
- The default selection is the current user's jobs. Report another user's jobs only when the
  user asks for them (`-u NAME`, `-a`).
- The installed help is the authority for flags. `sgpu scope ARGS -h` shows only the flags that
  ARGS permit and names the flags it hides. `--help-all` shows every flag.

## Where to run

1. On a cluster node: run `sgpu` directly. Check with `command -v sgpu`.
2. On another machine: run the same command on a login node of the cluster, for example over
   `ssh`.
3. If `sgpu` is not found, say so and stop. Do not install it.

Give each call a timeout. If a call hangs or times out, report that. Do not repeat it in a loop.

## Select the jobs

Flags and job IDs go in any order. `scope`, `view` and `report` use the same selection flags.

| request | command |
|---|---|
| one job, running or finished | `sgpu scope JOBID` |
| several jobs | `sgpu scope ID1 ID2`, or `-j ID1 -j ID2` (spaces, not commas) |
| job IDs from a file, one per line | `xargs -r sgpu scope < FILE` |
| my running jobs | `sgpu scope` |
| my running jobs on one partition | `sgpu scope -p PARTITION` |
| all running jobs on one partition | `sgpu scope -p PARTITION -a` |
| the jobs of one user | `sgpu scope -u NAME` |
| the jobs of one account | `sgpu scope -A ACCOUNT -a` |
| my jobs that finished in the last N days | `sgpu scope finished -D N` |
| my most recent N finished jobs | `sgpu scope finished -N N` |
| one day | `sgpu scope finished -S 2026-11-12` |
| the days FIRST to LAST | `sgpu scope finished -S FIRST -E LAST+1` |
| failed or timed-out jobs | add `-t failed,timeout` (or `-t all`) |
| only one grade | add `--category bad` |

- `-E DATE` means 00:00 of DATE, so the end day is not included.
- `-t` picks the endings `finished` lists: `completed`, `failed`, `timeout`, `canceled`, `all`.
  The default is `[defaults] state` of the site `scope.toml`, else the built-in `completed`.
  The `STATE` column shows each job's ending. A job is listed only when it reached its ending
  inside the window, so `-E` must be after the day it ended.
- Jobs shorter than 30 minutes are left out by default. `--min-elapsed 0s` includes them. Named
  job IDs are exempt. The footer says how many jobs the floor excluded; pass that on.
- Named job IDs are the whole selection. `-p`, `-u`, `-a`, `-A` and the window flags are ignored
  with them, and a note on standard error says so.
- `--category` takes `wasteful`, `inefficient`, `needs-improvement`, `average`, `good`,
  `no-data`, or `bad` (wasteful and inefficient together), separated by commas.
- `-a` and `-u` together are refused.
- A job that `sgpu scope JOBID` shows but a `finished` list does not: compare the job's
  `PARTITION`, `STATE` and `RUNTIME` with the list's `-p`, `-t` and runtime floor. A job
  submitted to several partitions is listed under the one it ran on. Do not pipe a list through
  `grep` before the header and the `Runtime floor:` footer are read.

## Select the detail

| need | add |
|---|---|
| one row per GPU, or per node (whole-run means) | `--per-gpu`, `--per-node` |
| do all GPUs or nodes of one job work, and when does one stop | `JOBID --verify --full` (see below) |
| every metric, not the summary set | `--all-metrics` |
| is this one job idle and wasteful, and since when | `JOBID --verify` (`--full` for the timeline) |
| min, mean, max and last per metric over a window | `JOBID --ts 1h --stats job` |
| jobs sorted into grades, worst first | `--ts --eff` (`--eff all` lists the good jobs too) |
| one pooled row per partition or user | `--group` |
| account, QOS, wait time columns | `--show account,qos,wait` |
| only one node or some cards | `--nodename NODE`, `--gpuid 0,1` |
| output for a script | `--json` (one JSON document, schema `sgpu.scope/1`), or `--csv` |
| what a column means | `sgpu scope describe`, `sgpu scope describe --metrics` |

`--plot-ts` and `--plot-ts-overlay` draw terminal charts. They are for a person at a terminal.
To report numbers, use `--ts WINDOW --stats job` instead. Its `N` column is the sample count;
a low `N` means the window had little data. `--ts` needs GPU samples: on a CPU-only job it
stops with an error about a missing `JOBID` header row.

`--per-gpu`, `--per-node` and `--stats job` do not answer whether every GPU or node works.
Their values are whole-run means or pool the GPUs, so a GPU or node that does no work for one
phase can still show a high mean. For that question, run `JOBID --verify --full`:

- Check the `Runtime` and `Window` lines. If the window does not cover the whole run, pass a
  longer window: `JOBID --verify 6h --full`.
- Each metric panel has one timeline row per unit (`NODE:GPU`), with `.` for idle cells and a
  time axis below. Compare the rows at the same times. A stretch in which one row is idle while
  another row is busy is unequal use. Idle stretches in every row at the same time (start-up,
  pauses) are not.
- The table under each panel gives `ACTIVE`, `IDLE` and `LONGEST IDLE` per unit.
- Answer with the node, the GPU and the start and end of each unequal stretch, read from the
  axis. Quote the cell width (`cell 58s`) as the precision of the times.
- The last lines of `--verify` (`working: ... never below N`) are not evidence for this
  question (see Known limits).

In `--csv` output the first rows are the header block (`User`, `Account`, `Select`, ...). The
job rows start after the row whose first cell is `JOBID`. They end at the first row whose first
cell is not a job ID (`UsedPer...`, `Stat...` are totals).

In `--json` output, read the job data from `rows` and its numeric cells from `values`.
Pass on the notes in `warnings`. If `partial` is true, report that the result is incomplete
and quote `missing_range`.

## Tree: `sgpu view`

`sgpu view` without a text flag opens an interactive tree. Do not start it from a tool call.
Give the user the command to run in their own terminal, for example `sgpu view -j JOBID`.

For text, use:

- `sgpu view --summary [selection]`: bars, GOOD/OK/BAD counts and the jobs ranked worst first.
- `sgpu view --outline [selection]`: the tree as text.

`sgpu view` has `--all-users` but no `-a`. It reads the last hour of each series by default;
`--window 6h` reads more. A job with no GPU prints `(nothing matched ...)`.

## HTML page: `sgpu report`

```
sgpu report -j JOBID -o PATH.html
sgpu report finished -p PARTITION -D 2 -o PATH.html
```

- Always pass `-o`. Without it the page goes to the current directory, which can be a git
  working copy. Use the path the user names, else `~/sgpu-pages/NAME.html`.
- One named job gets the table and the series. A wider selection gets the averaged table only;
  a series covers one job.
- A page is large: about 1.7 MB for a 44-minute job with one GPU. `--no-grid` leaves out the
  whole-job grid (4 % smaller for that job; the gain grows with the GPU count). `--ts 90m`
  draws only the last 90 minutes.
- Tell the user the full path of the page. Copy it to another machine only when asked.

## Cost

A query on named jobs, on the user's own jobs, or on the running jobs of one partition takes
seconds. A wide query is expensive at Prometheus: each GPU job costs about two queries, and one
week of all users on one GPU partition took about four minutes.

- On a login node, add `--max-time 2m` to each `finished` query with `-a`, `-A` or more than
  two days. The table then stops by itself and exits with status 3. Status 3 means the table is
  partial: say so, and say which range is missing (the note on standard error names it).
- To get the rest, narrow the selection (`-p`, a shorter window, `-N`, `--min-elapsed 1h`), or
  add `--no-dcgm` (keeps `CPU%`, `MEM%`, `GPU%`, `GMEM%`; drops `SM_ACT%`, `TENSOR%`, `DRAM%`,
  `POWER_W`; queries nothing).
- A query that needs more than a few minutes goes to a Slurm batch job or an interactive
  session, with `--csv` output to a file. Follow the user's Slurm rules for that job.
- A running-job query with `-a` and no partition can be refused above 2000 jobs. Add `-p`.
- A report is a snapshot. Do not poll.

## Read the output

- The header block states the selection, the window and which source served each column. Quote
  the window when the user asked about a period.
- `-` in a cell means no data: a CPU-only job, or a job not scraped yet.
  `No GPU data in Prometheus for these jobs` means the same for the whole selection.
- Percent columns are averages over the whole runtime of each job, unless the header's
  `Sampled` line says otherwise.
- Bands: `BAD` at or below 10 %, `OK` up to 20 %, `GOOD` above. `GOOD` does not mean efficient.
  For efficiency, read the `USED` column of `Summary by metric`: the resource-time that did work
  over the resource-time allocated.
- One job ends with a grade line, for example `Efficiency: good (>40%)`; `--verify` ends with
  `Verdict:`. The grades are `wasteful`, `inefficient`, `needs improvement`, `average`, `good`.
  The line above the grade names the metrics that voted.
- A `note:` under the grade qualifies it. Always pass it on. Example: `GPU% 69.0 is not borne
  out by SM_ACT% 0.0` means the profiling counters of that GPU are dark or the card reports
  itself busy; the grade then rests on `GPU%` alone.
- `--all-metrics` makes a table of more than 400 columns of text. Add `--csv` to read it.
- A `Store:` line says if the numbers came from the local archive or were measured online. It
  does not change the numbers.
- `1. Problem jobs` lists who and what, worst first: CPU only, GPU only, and both.
- A job that still loads data reads as idle. Do not call a young running job wasteful; use
  `--verify` on it.
- Exit status 3 means a partial table (`--max-time`). Another non-zero status means the command
  was refused or failed. The message names the correction.
- If numbers look wrong for every job, run `sgpu scope probe`. It checks Slurm, jobstats and the
  Prometheus endpoint, and says which of them answered.

Known limits:

- The last line of `--verify` can say `working: ... never below N` for a GPU whose `MIN` is
  below N. Report the `MIN`, `IDLE` and `IDLEMAX` columns, not that phrase.

## Answer the user

- Give the answer first: the grade or the main numbers, with units.
- For up to about 15 jobs, show a small table with the columns that the question needs. For
  more jobs, give the totals from `Summary by metric` and the worst jobs.
- Copy numbers exactly. Do not add a judgment that the tool did not print.
- Name the command that produced the numbers, so the user can run it again.
- Pass on each note from standard error that changes the meaning: ignored flags, excluded jobs,
  a partial table.
- Do not write other users' job data to a file unless the user asks for a file.
