# Using `sgpu view`: the measurements as a tree

`sgpu view` shows the per-scrape output of `sgpu scope` as a terminal tree: user, then job,
then node, then GPU, then the samples. It is read-only: it measures and displays, and never
cancels a job or sends mail.

```
sgpu view                        your running jobs, as a tree
sgpu view -j 76978909            one job, running or finished
sgpu view --outline              print the tree as text and exit
sgpu view --summary              bars, GOOD/OK/BAD counts, worst jobs first
sgpu view --from capture.csv     replay a captured `sgpu scope --ts --csv`
```

With no command, `sgpu view` opens the tree (the `show` command). `sgpu view running` and
`sgpu view finished` name the mode explicitly, as `sgpu scope` does. A bare word that is not
a command is refused rather than guessed at: `sgpu view prefligt` exits with status 2 instead
of fetching the default selection.

<p>
  <code>sgpu view --outline -j 40971534_0 -j 40675947_0</code><br>
  <img src="../figures/view-outline.svg" alt="The measurement tree as text: user, job, node, GPU, then samples" width="800">
</p>

Every level is there: the user, their jobs, the nodes each job ran on, the GPUs on each node,
then the scrapes. After the first few samples of a GPU the outline prints how many more there
are instead of listing them, so a partition-wide outline stays readable.

## Selection

The selection flags are the ones `sgpu scope` uses: `-j`, `-u`, `-A`, `-p`, `-D`, `-N`, `-S`,
`-E`, `-t` and `--min-elapsed`, so a selection moves between the two tools unchanged.
`--all-users` is the long form of `sgpu scope -a`; there is no short form here. `--finished`
selects finished jobs, and so does any of `-D`, `-N`, `-S`, `-E` or `-t`. `sgpu view finished`
and `sgpu view` with no command use these six. `sgpu view running` cannot honor them, so it
refuses each of them with status 2, whatever its value, rather than ignoring it.

`-j` names the jobs outright, so it overrides `-p`, `-u`, `--all-users`, `-A` and
`--min-elapsed` in either mode, and `-D`, `-N`, `-S`, `-E` and `-t` where they are accepted.
As `sgpu scope` does, a note on stderr names each of them given with `-j`:

```
sgpu view: note: explicit job ids given; ignoring -p/--partition
```

`--all-users` and `-u` together are refused with status 2, as `sgpu scope -a -u` is: they are
mutually exclusive. Set in different places, they follow the usual order of a flag, then a
variable, then `view.toml`: `--all-users` clears a user from `SGPU_VIEW_USER` or `[select]`,
`-u` clears an `all_users` from either, and a variable clears the other key of the file. Set
in one place, both variables or both keys of one file, they are refused with status 2 by a
message that names the two as mutually exclusive. `sgpu scope` is never asked for one user
and all users at once.

Two flags set how much is fetched: `--window` (default `1h`) is how much of each series to read,
and `--step` the sample step, which `sgpu scope` chooses when it is omitted. Each GPU and each
metric is one Prometheus range query, so the selection and the window decide the cost;
`--min-elapsed` with a partition is the cheapest way to cut it.

`--from FILE` replays a capture of `sgpu scope --ts --csv` and costs no queries. `-j`, `-u`,
`-A`, `-p`, `--all-users`, `--finished`, `-D`, `-N`, `-S`, `-E`, `-t`, `--min-elapsed`,
`--window`, `--step`, `--all-metrics` and `-c`, and the `running` and `finished` commands,
cannot apply to a file that was already fetched. Giving any of them with `--from` is refused
with status 2 rather than ignored, whatever its value: `-D 0`, `--step 0` and `-u ""` are
refused too. Without `--from`, `-D` or `-N` below 1 is refused with status 2 before the
measurement layer is checked or queried.

Refresh is manual: press `r` in the tree to fetch again. A wide selection is many queries, and a
tree that refreshed itself would spend them repeatedly while nobody is looking.

A query that fails leaves its readings blank, but they are unknown, not absent. When the metric
is one the grade reads, a voting metric or a floor, the job is never graded on its other
metrics: the summary, in the tree and with `--summary`, labels it
`no-data (a query failed: REASON)`, for example
`no-data (a query failed: the SM_ACT% range query failed: query timed out)`. `--outline`, which
grades nothing, prints each failure under its job as `unknown, not absent: REASON`. A metric
the grade reads whose readings are all invalid, such as a GPU reading that is not a number
(`nan` in a capture), a DCGM blank sentinel or an impossible percentage, is unknown too: the
summary labels the job `no-data (no valid reading)` rather than grading it on its other
metrics. The finished-job archive keeps no reading that is not a number, so a run it serves
shows such a reading blank.

Each Slurm command and Prometheus query of a fetch has a time limit: `[select] timeout` of
`view.toml`, else `[defaults] timeout` of `scope.toml`, else 60 seconds. A `squeue` or `sacct`
that does not answer within it is killed. The first fetch then exits with an error that names
the command; a refresh keeps the tree on screen and shows the error. For named jobs, a `squeue`
that does not answer is such an error: the view does not take the jobs for finished and does
not read the historical view instead.

## Without the `view` extra

The interactive tree needs `textual`, `textual-plotext` and `plotext`, which come with the
optional `view` extra (see the installation section of the [README](../../README.md#installation)).
Without them, `sgpu view` says so and points at the two text outputs:

```
sgpu view: the terminal interface needs textual, textual-plotext and plotext,
           which the optional view extra of sgpu provides. Install sgpu with its
           [view] extra.

           Or, needing none of them:
             sgpu view --outline    the tree as text
             sgpu view --summary    bars and rankings as text
```

`--outline` and `--summary` (with or without `--from`), `sgpu view preflight` and
`sgpu view config` all work without the extra.

## Configuration

Optional. `sgpu view` reads `view.toml` for its defaults and measures through `sgpu scope`, so
it also reads `scope.toml`. `sgpu view config` prints the file in use and each setting with the
variable, file or default it came from, `sgpu view config --example` prints a template, and
`sgpu view preflight` checks the measurement configuration and the endpoint behind it. The
search order and every key are in the [configuration reference](../configuration.md#sgpu-view).
