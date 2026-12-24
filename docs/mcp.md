# sgpu mcp

`sgpu mcp` serves read-only job reports to an MCP client over stdio. It uses the calling
user's Slurm access and `scope.toml` configuration.

## Install and connect

Install the optional extra on the host that runs sgpu:

```bash
pip install "sgpu-tools[mcp]"
```

The container image built from `container/sgpu.def` includes the extra. `sgpu mcp --help`
prints the steps below.

Register the server on the host where the agent runs. With sgpu on that host:

```bash
claude mcp add -s user sgpu -- sgpu mcp
codex mcp add sgpu -- sgpu mcp
```

With sgpu on another host, start the server over SSH. `ssh` must log in without a prompt, with
a key or an open ControlMaster connection:

```bash
claude mcp add -s user sgpu -- ssh -T LOGIN sgpu mcp
codex mcp add sgpu -- ssh -T LOGIN sgpu mcp
```

Replace `LOGIN` with the login host. `sgpu` must be on the PATH of a non-interactive shell
on that host. Otherwise replace `sgpu` with its full path. `-s user` registers the server for
every project of the `claude` client; without it the entry covers only the current
directory. `codex mcp add` writes the entry to `~/.codex/config.toml`.

Another MCP client takes the same command in its server entry:

```json
{
  "command": "ssh",
  "args": ["-T", "LOGIN", "sgpu", "mcp"]
}
```

A tool that takes job IDs first runs one scope call per job to check its owner (none with
`other_users = true`), then one report call; `list_my_jobs` and `resolve_job` make one call.
Each scope call is limited to `[mcp] timeout` seconds (150 by default), so a call on N jobs
can take up to N + 1 times that. Give the client a tool timeout that covers the calls you
make, for example 300 seconds for a one-job report and 1350 seconds for `compare_jobs` on 8
jobs. For `codex`, set `tool_timeout_sec` under `[mcp_servers.sgpu]` in
`~/.codex/config.toml`.

## Use it in a session

In a new agent session, `/mcp` lists the `sgpu` server and its tools. Then ask in plain words;
the agent picks the tool:

| request | tool call |
|---|---|
| List my jobs that finished in the last 2 days. | `list_my_jobs` with `state` `"finished"` and `days` `2` |
| Summarize job 12345678 per GPU. | `job_summary` with `level` `"gpu"` |
| Is job 12345678 idle? Verify it. | `verify_job` |
| Compare jobs 12345678 and 12345679. | `compare_jobs` with both IDs |
| Which GPU metrics are there, and in which units? | `describe_metrics` |

`list_my_jobs` lists only the calling user's jobs (see "Ownership and configuration").

## Tools

All job IDs are strings containing digits or `digits_digits` for an array task.

| tool | inputs, defaults and limits | scope arguments |
|---|---|---|
| `list_my_jobs` | `state`: `"running"` (default) or `"finished"`; `days`: positive integer, default `1`, at most `max_days`; `limit`: non-negative integer, default `50`; `partition`: string, default `""` | always `-u CALLER`; finished: `finished -D DAYS` and `--max-time 2m`; adds `-p PARTITION` when set |
| `resolve_job` | `jobid`: required | `JOBID --no-dcgm`; returns identity without querying Prometheus |
| `job_summary` | `jobid`: required; `level`: `"job"` (default), `"gpu"` or `"node"`; `all_metrics`: boolean, default `false` | `JOBID`; adds `--per-gpu` or `--per-node` for that level and `--all-metrics` when requested |
| `job_stats` | `jobid`: required; `window`: default `"1h"`, digits followed by `s`, `m`, `h` or `d`, at most `max_days` days; longer windows are refused before any scope call; `level`: `"job"` (default) or `"gpu"` | `JOBID --ts WINDOW --stats LEVEL` |
| `verify_job` | `jobid`: required | `JOBID --verify` |
| `compare_jobs` | `jobids`: required list of 2 to `max_jobs` IDs, default maximum `8` | the job IDs in one summary |
| `describe_metrics` | `names`: list of metric names, default `null` for all; unknown names are refused | none; reads metric names, units and descriptions in process |

`list_my_jobs` checks `days` even for running jobs; `days` narrows only finished jobs.
`limit` keeps the most recent rows, by end time for finished jobs and start time for
running jobs, and adds a note to `warnings`; the totals still cover every job the selection
found. `limit = 0` keeps every row. Partition names use letters, digits,
underscores, dots, commas or hyphens, with a letter, digit, underscore or dot first.

Each scope invocation runs as the calling user without a shell, using
`python -m sgpu scope ... --json` with the server's Python executable. A job report first
resolves ownership with separate scope calls, then makes one report call. Scope stdout
above 2 MB (2,097,152 bytes) is refused. Exit status 3 returns the partial document rather
than a tool error. Read `warnings`, `partial` and `missing_range` as described in the
[JSON reference](scope/reference.md#json-document).

## Ownership and configuration

By default, a tool taking job IDs resolves each job's owner before reporting its measurements.
It refuses another user's job with `job N belongs to another user`. `resolve_job` applies the
same check to the identity it reads. With `[mcp] other_users = true`, these owner restrictions
are disabled. The server still runs as the calling user.

The `[mcp]` section of `scope.toml` has four keys:

| key | type | default | meaning |
|---|---|---|---|
| `other_users` | boolean | `false` | allow reports on other users' jobs |
| `timeout` | finite number above 0 | `150` | seconds allowed for each scope call |
| `max_days` | positive integer | `14` | largest `days` accepted by `list_my_jobs` and largest window in days accepted by `job_stats` |
| `max_jobs` | positive integer | `8` | largest list accepted by `compare_jobs` |

Unknown keys and wrong types are refused. See [configuration.md](configuration.md#mcp)
for the section and [configuration search order](configuration.md#sgpu-scope).

## What the server does not do

The server never cancels, holds or changes a job. It never sends email, runs `sgpu sweep`
or runs `sgpu store`. It does not listen on a network port.
