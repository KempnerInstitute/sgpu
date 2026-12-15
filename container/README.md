# Running sgpu from a container

The container is an alternative to a virtual environment: one image file holds sgpu and its
Python dependencies. `bin/sweep/env.sh` and `bin/store/env.sh` use `.venv/bin/sgpu` when the
checkout has one and `container/sgpu-container` when it does not, so the same scripts run
either way. A deployment always uses the container; see [Deploying](#deploying).

A virtual environment is thousands of small files, and on a parallel filesystem the first
import after its metadata cache goes cold can take a long time. An image is a single file
read sequentially, so its start-up time does not depend on that cache. In exchange, the
image has to be rebuilt to pick up a change to the Python code, and it needs the host
bindings described below.

## Requirements

- Apptainer, with `--fakeroot` builds allowed for your account. The scripts run `apptainer`;
  set `SGPU_CONTAINER_RUNTIME` to name another command. This workflow was tested with
  Apptainer 1.6.
- Network access from the build host to Docker Hub, for the `python:3.14-slim` base image
  that `sgpu.def` starts from, and to the Python Package Index, for sgpu's dependencies.
- For the build job: a Slurm partition that accepts CPU-only jobs, if your site's default
  partition does not.
- For `deploy.sh`, on the host you deploy from: `git`, `rsync`, GNU coreutils and `flock`
  from util-linux.
- For a deployment: `flock` on every host that runs its scripts, and a filesystem that gives
  `flock` locks across those hosts and the host you deploy from; see
  [The deploy lock](#the-deploy-lock).

## Building

```bash
./container/build.sh
```

Outside a Slurm allocation, `build.sh` does no build work itself. It writes the files of the
commit that `HEAD` names, with `git archive`, and that commit's `sgpu.def` into a new
directory of its own, `container/.build-<time>.<random>/`, so builds started in the same
second do not share one, submits a batch job that builds from that copy, and exits. Inside an
allocation it freezes the inputs and builds straight away. The frozen copy is what makes a
queued build safe: editing, committing or checking out files while the job waits cannot
change what gets built. The queued job is given the frozen directory's full path in
`SGPU_FROZEN` and finds the checkout from it, wherever `build.sh` was run from. Before it
builds, it checks that the directory still holds the files of the commit `build.sh` froze
there, named in its `commit` file, and that commit's `sgpu.def` with its labels, and otherwise
builds nothing and exits with status 2.

The build job asks for one hour, four CPUs and 16 GB of memory. Submitting the script
yourself also works, with the same request:

```bash
sbatch --time=01:00:00 --cpus-per-task=4 --mem=16G container/build.sh
```

The inputs are then frozen when the job starts rather than when it is submitted. Options for
`build.sh` go after its name.

The image is written to `container/sgpu.sif`, or to `SGPU_SIF`. A relative `SGPU_SIF` is
taken from the directory `build.sh` is run in, and the queued job is given that absolute
path. Images are not tracked (`.gitignore` excludes `*.sif`), and one can be rebuilt from
`sgpu.def` at any time. A build that the runtime reports as a success but that leaves no image
at the output path exits with status 1.

A build removes its own frozen inputs when it ends, whether it succeeds or fails, and says so
on its `removed:` line; `git archive` of the commit in its log gives them again. No run
removes the frozen inputs of another build, however long that build has been queued. A build
that is canceled or killed before it ends leaves its directory, and so does a submission that
`sbatch` refuses: `build.sh` then names the directory, and each build's log names its own on
the `frozen :` line. Remove such a `container/.build-*` directory by hand once `squeue` shows
no `sgpu-sif-build` job that uses it.

The image holds the files of one commit and nothing else. Its `Built_from_commit` label is
the full id of that commit, and its `Source_files committed` label says that no untracked,
ignored or modified file went in; `deploy.sh` checks both. `build.sh` therefore needs a git
checkout. The files the image is built from are `src/`, `pyproject.toml`, `setup.py`,
`setup.cfg`, `MANIFEST.in`, `README.md`, `LICENSE` and `container/sgpu.def`: everything pip
reads to install sgpu, and the definition. `build.sh` refuses to build when one of them has
uncommitted changes or is not tracked, and lists them, because the image would leave them
out. Commit them first, or build the commit without them:

```bash
./container/build.sh --ignore-uncommitted
```

An image made by an earlier `build.sh`, which copied the working tree, has no `Source_files`
label, and `deploy.sh` refuses it until it is rebuilt or `--force` is given.

Attributes can change what `git archive` writes: it leaves out files marked
`export-ignore`, rewrites files marked `export-subst`, and converts line endings and runs
filters as `text`, `eol` and `filter` say. So `build.sh` and `deploy.sh` compare every file
`git archive` wrote with the commit, its content byte for byte and its mode, and refuse on any
difference, even with `--force`, wherever the attribute is set: in the repository, in
`.git/info/attributes`, or in git's global or system attributes file on the host. Remove the
attribute to build or deploy again. The repository sets neither export attribute, and a test
fails when one is added.

The build unpacks a root filesystem in a new directory of its own on the build node,
`/tmp/sgpu-sif-<job id>.<random>`, and removes that directory afterwards, so two builds in one
allocation do not remove each other's. It has to be local disk: NFS cannot hold the file
ownership and device nodes a root filesystem needs.

| variable | default | meaning |
|---|---|---|
| `SGPU_BUILD_PARTITION` | `SGPU_SLURM_PARTITION`, else unset | partition for the build job; no `--partition` is passed when it is empty |
| `SGPU_SLURM_ACCOUNT` | unset | account for the build job; no `--account` is passed when it is empty |
| `SGPU_SLURM_LOGS` | `out/container` in the checkout | directory for the build job's log |
| `SGPU_SIF` | `container/sgpu.sif` | the image to write; a relative path is taken from the directory `build.sh` is run in |
| `SGPU_REPO` | the checkout that holds `build.sh` | where to find `sgpu.def` when you submit `build.sh` with `sbatch` yourself and Slurm runs it from its spool directory; a build that `build.sh` queued needs none |
| `APPTAINER_CACHEDIR` | `sgpu-sif-cache-<user>` under `$TMPDIR`, or under `/tmp` | the runtime's download cache; point it at lasting storage to reuse downloads between builds |
| `SGPU_CONTAINER_RUNTIME` | `apptainer` | the runtime command |

## Running

```bash
./container/sgpu-container scope finished -D 1
./container/sgpu-container sweep config
```

A symbolic link named `sgpu-scope` (or `sgpu-sweep`, and so on) to
`container/sgpu-container` runs that subcommand. The link may sit in another directory.

Use the wrapper rather than calling `apptainer exec` yourself. The image carries the tool
and nothing about the site: sgpu runs Slurm's client commands and reads the site's
configuration files, and neither is inside the image. The wrapper hands both in, and runs the
image's own entry point, `/usr/local/bin/sgpu`, by its full path.

The wrapper also keeps the host's Python settings out of the image, so sgpu runs only the
image's Python and packages. Before it starts the runtime, it unsets every `PYTHON*` variable,
and every `APPTAINERENV_PYTHON*` and `SINGULARITYENV_PYTHON*` variable, which would set one
inside, since Apptainer still reads the older `SINGULARITYENV_` names. In the container it sets
`PYTHONNOUSERSITE=1`, because the runtime binds your home directory and Python would otherwise
import packages from `~/.local`. It also sets
`PYTHONPATH`, `PYTHONHOME`, `PYTHONSTARTUP`, `PYTHONUSERBASE`, `PYTHONPLATLIBDIR`,
`PYTHONPYCACHEPREFIX`, `PYTHONINSPECT`, `PYTHONBREAKPOINT`, `PYTHONWARNINGS` and
`PYTHONOPTIMIZE` to empty values, which Python reads as unset. The worker processes that sgpu
starts inherit these settings, and import sgpu from the same place as the process that starts
them, never from the working directory. To run changed Python code, rebuild the image or use a
virtual environment: `PYTHONPATH` cannot point the image at a checkout.

### Host bindings

The wrapper binds each of these host paths when it exists on the host, and skips the rest:

| host path | why |
|---|---|
| `slurm.conf` (`SLURM_CONF`, default `/etc/slurm/slurm.conf`) and the file a symbolic link at that path points to, each by the rule for configuration files below: the directory that holds it, or the file alone in a system directory such as `/etc` | Slurm's client configuration |
| `sacct`, `sacctmgr`, `scancel`, `scontrol`, `sdiag`, `sinfo` and `squeue` from `/usr/bin`, or from `SGPU_SLURM_BIN`, each at `/usr/bin` inside; and `/usr/lib64/slurm` | the client commands and their plugins; the health gate's scheduler-load check runs `sdiag` |
| `/var/run/munge` (at `/run/munge`) and `/usr/lib64/libmunge.so.2` | authentication to the Slurm daemons |
| `/etc/passwd`, `/etc/group`, `/etc/nsswitch.conf`, `/var/lib/sss` and `/lib64/libnss_sss.so.2` | user and group lookups |
| `/usr/lib64/libreadline.so.7` and `/usr/lib64/libhistory.so.7`, into the image's library directory | libraries `sacctmgr` and `scontrol` load on RHEL 8 compatible hosts |
| `/etc/localtime` | timestamps in the host's time zone |
| the directory holding `jobstats` (`JOBSTATS_DIR`), at `/opt/site-bin`, when it has a readable `config.py`; it comes last on the container's `PATH` | the site's Prometheus endpoint, which sgpu reads from that `config.py` when it finds `jobstats` on `PATH` |
| that `config.py` alone, at its own path | the same endpoint for a profile that names the directory in `[prometheus] site_prom_config_path`, as the Kempner profile names `/usr/local/bin` |
| the site tree (`SGPU_SITE`) | the configuration files in its `configfiles/` |

Only the file is bound at its own path, never its directory: a jobstats directory such as
`/usr/local/bin` also holds the image's Python, and binding the host's copy over it would hide
that. When a profile names a directory other than the one that holds `jobstats` on `PATH`, set
`JOBSTATS_DIR` to the directory the profile names. The image's own directories come before
`/opt/site-bin` on `PATH`, so a program in the host's jobstats directory, such as an `sgpu` or
a `python3`, never runs in place of the image's.

Two of these fail quietly when they are missing. Without `slurm.conf`, the client cannot read
its configuration and reports a DNS lookup error instead. When `slurm.conf` is bound alone,
because it sits directly in `/etc` or another system directory, the files beside it are not
bound: add the files it names with `Include` to `SGPU_CONTAINER_BINDS`. Without
`/etc/passwd` and `/etc/group`, the client cannot resolve Slurm's local service account, and
`sacct` returns no rows while still exiting 0.

Everything else sgpu reads or writes must also be visible inside the container: the archive
locations in `[[store.location]]`, the sweep's `[paths]` directories, and the log
directories. Many sites bind their shared filesystems into every container through the
runtime's own configuration (`bind path` in `apptainer.conf`). Slurm
commands kept somewhere other than `/usr/bin` need only `SGPU_SLURM_BIN`, the directory that
holds them. For anything that is not bound that way, and for Slurm libraries installed
somewhere other than the paths above, set `SGPU_CONTAINER_BINDS` to a comma-separated list in
the runtime's `--bind` syntax:

```bash
export SGPU_CONTAINER_BINDS=/path/to/archive,/path/to/sweep-output
```

Do not bind the host's `/etc/ssl/certs`. The image carries its own CA bundle at
`/etc/ssl/certs/ca-certificates.crt`, and the wrapper points `SSL_CERT_FILE`,
`REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` at it. A host directory bound over it can hide that
file, and then every HTTPS request fails.

### Configuration files

A configuration file you choose yourself wins. When `SGPU_SCOPE_CONFIG`, `SGPU_STORE_CONFIG`,
`SGPU_SWEEP_CONFIG`, `SGPU_VIEW_CONFIG` or `SGPU_SWEEP_HEALTH_CONFIG` is set, the wrapper passes
it in as an absolute path and binds the directory that holds the file, and the directory the
file points into when it is a symbolic link, so the files sgpu reads beside it are there too. A
file named on the command line with `-c FILE`, `-cFILE`, `--config FILE` or `--config=FILE` is
bound the same way. A file directly in `/` or in a
top-level directory such as `/etc`, or anywhere under `/usr`, `/lib`, `/lib64` or `/etc/ssl`,
is bound alone, so that none of the image's own directories is replaced. Binding the host's
`/etc` would hide the image's CA bundle, and every HTTPS request would fail.

For each of the first four that is unset or empty, the wrapper uses the matching file in the
site tree's `configfiles/`: `scope.local.toml` (or `scope.toml` when there is no local file),
`store.toml`, `sweep.toml` and `view.toml`. It sets a variable only when its file exists,
because sgpu refuses an explicit path to a missing file rather than falling back to its
defaults. A site file that is a symbolic link is bound like a file you choose, so the
directory it points into is there too, even outside the site tree. `SGPU_SCOPE_PROM_URL` is
passed in when it is set.

| variable | default | meaning |
|---|---|---|
| `SGPU_SIF` | `sgpu.sif` beside the wrapper | the image to run |
| `SGPU_SITE` | the directory above `container/` | the tree whose `configfiles/` are bound and used |
| `SGPU_CONTAINER_BINDS` | unset | extra bindings, comma-separated, in `--bind` syntax |
| `JOBSTATS_DIR` | the directory of `jobstats` on `PATH` | where the site's jobstats `config.py` is |
| `SLURM_CONF` | `/etc/slurm/slurm.conf` | the Slurm configuration file, bound with its directory, or alone in a system directory |
| `SGPU_SLURM_BIN` | `/usr/bin` | the directory holding the Slurm commands the wrapper binds |
| `SGPU_CONTAINER_RUNTIME` | `apptainer` | the runtime command |

### Mail

The image carries no mail transfer agent. Binding the host's `sendmail` in does not help in
general: on a typical host it hands each message on through a privileged helper, such as
Postfix's setgid `postdrop`, and a container does not grant that privilege. In the container,
notices go out through the `oauth` transport, which needs only HTTPS and the image's CA bundle.

A round run in the container with `transport = "sendmail"` exits with status 1 and says that
this transport cannot send, naming the program `[mail] sendmail` names; its notices are recorded
as failed. To send through another program, bind a sendmail-compatible one in with
`SGPU_CONTAINER_BINDS` and name it in `[mail] sendmail`.

## Deploying

```bash
./container/deploy.sh --dry-run /path/to/deployment
./container/deploy.sh /path/to/deployment
```

A deployment is `bin/`, `configfiles/` and `container/`, copied unedited: the scripts, the
site's configuration, the wrapper and the image. `src/` is not copied, because the Python is
inside the image. `bin/` and the tracked files of `container/` (`sgpu-container`, `sgpu.def`,
`build.sh` and this file) are the files of the commit that `HEAD` names, taken with
`git archive`, so no untracked, ignored or modified file reaches a deployment, and a file
that is in the deployment's `bin/` but not in the commit is removed. `configfiles/` is the
site's configuration, which is not committed, so it is copied as it is in the tree. These files
are compared by content, never by size and modification time, so a changed file is always
copied. The image is `container/sgpu.sif`, or the file it links to, and the checks below
verify it. It is copied whole to a new file in the destination's `container/`, which must have
the image's SHA-256 and, when the image's labels could be read, show the same labels; only then
is it renamed to `container/sgpu.sif`, so the deployment holds the image itself, never a link.
Otherwise the deploy deploys nothing and exits with status 1. The destination needs room for a
second copy of the image while it deploys. In a tree that holds `DEPLOYED`, `bin/*/env.sh` uses
`container/sgpu-container` and ignores any `.venv`, so the deployed scripts run the image that
`deploy.sh` checked and stay byte-identical to the committed ones. To run another command
there, set `SGPU_CMD`, for example to a virtual environment's `sgpu`; that command then runs
instead of the checked image.

`deploy.sh` needs a git checkout. It refuses to deploy when `bin/`, a tracked file of
`container/` or a file the image is built from has uncommitted changes or is not tracked,
and lists them, because the deployment would leave them out. Commit them first, or deploy the
commit without them:

```bash
./container/deploy.sh --ignore-uncommitted /path/to/deployment
```

`--force` does not skip this check. Changes to other files, such as the documentation or the
tests, are not deployed and do not stop a deploy.

`deploy.sh` refuses an image that is out of date, even with `--force`: one whose
`Built_from_commit` label names a commit in which a file the image is built from, listed
under [Building](#building), differs from the commit being deployed. It names those files.
Rebuild, then deploy. A change to any other file, such as the documentation or the tests,
needs no new image. The check compares commits, not file times, so a checkout or a pull that
only touches files does not stop a deploy, and an uncommitted file is reported by the check
above, never as a reason to rebuild.

Unless `--force` is given, `deploy.sh` also refuses an image when nothing shows that it holds
the Python of the commit being deployed:

- `apptainer` is not on `PATH` and `SGPU_CONTAINER_RUNTIME` is unset,
  so the image's labels cannot be read;
- `inspect` of the image fails;
- the image has no `Built_from_commit` label;
- the label ends in `-dirty`, which an earlier `build.sh` wrote for an image built from
  uncommitted changes;
- the label names no commit in this checkout;
- the image has no `Source_files: committed` label, so it may hold files that the labeled
  commit does not, as an image from an earlier `build.sh` may.

`--force` skips these checks, and the deploy then says so.

`deploy.sh` also refuses a destination that holds `.venv`, because an `sgpu` there need not
hold the Python of the checked image. Remove it before you deploy. With `--force` the deploy
goes ahead and says that `.venv` stays; the deployed scripts still do not use it.

Each deploy writes `DEPLOYED` with the full id of the commit whose files it deployed, the
`Built_from_commit` label read from the deployed copy of the image, that copy's SHA-256
(`image_sha256`), the file it was copied from (`image_from`), a `provenance` line that is
`verified`, or `unverified (--force)` with the
reason, an `uncommitted` line that is `none`, or lists the files `--ignore-uncommitted` left
out, who deployed it and from where, and removes access for other users from the whole
deployment, which holds site configuration. It writes the record to a new file in the
destination and renames that over `DEPLOYED`, so the record is always one whole deploy's,
even when the old one was read-only. When it cannot write the record, it says so and exits
with status 1. It refuses a destination whose `DEPLOYED` is not a regular file, such as a
directory or a symbolic link, even with `--force`, before it copies anything. In such a tree,
`bin/*/env.sh` also refuses to run unless `SGPU_CMD` is set.

Before it changes anything in the destination, `deploy.sh` writes `DEPLOYING` there, and it
removes that file only after `DEPLOYED` is written. While `DEPLOYING` exists, `bin/*/env.sh`
says that a deploy did not finish and runs nothing, even when `SGPU_CMD` is set, and
`container/sgpu-container`, run directly, says the same and exits 1 before it starts the
runtime, whatever `SGPU_SITE` and `SGPU_SIF` name. It does the same while the tree that
`SGPU_SITE` names holds `DEPLOYING`, since it binds that tree's configuration. A deploy that
fails part way, for example while it puts the image in place or writes `DEPLOYED`, therefore
leaves scripts that refuse to run, never new scripts, configuration or image under an old
record. Deploy again to clear it.

Output and secrets stay outside a deployment, wherever the configuration names them: the
archive and its copies, the sweep store, backfill part files, round artifacts, logs, mail
credentials and recipient lists.

Scheduling the scripts from a deployment works the same way as from a checkout; see
[docs/deployment.md](../docs/deployment.md).

### The deploy lock

Before it writes `DEPLOYING`, `deploy.sh` takes an exclusive lock on `.deploy.lock` in the
destination with `flock` and holds it until it exits. The lock file stays in the destination.
`bin/*/env.sh` and `container/sgpu-container` take a shared lock on the same file before they
check `DEPLOYING`, in the deployment they belong to and in the tree `SGPU_SITE` names, and
hold it for as long as they run: `env.sh` in the script that sources it and every command
that script starts, and `sgpu-container` in the runtime and sgpu, which it runs with `exec`.
So a deploy never changes a deployment while sgpu runs from it, and sgpu never starts from a
deployment while a deploy changes it.

Each lock call has a deadline of its wait plus `SGPU_LOCK_PROBE_SECONDS`, which defaults
to 15 seconds and accepts digits with an optional decimal part. Zero disables the deadline;
invalid values are refused. GNU coreutils `timeout` sends SIGKILL at the deadline. If the
lock service does not answer, the script closes its lock descriptor and runs nothing, or
the deploy deploys nothing, with exit status 1. The lock remains owned by the script's open
descriptor after a successful `flock` call.

- A second deploy into the same destination says that another deploy is under way, changes
  nothing and exits 2.
- A deploy that finds sgpu commands running from the destination says so and waits for them
  to finish, at most 60 seconds or the seconds that `--wait` gives (`--wait 0` does not wait).
  When the lock is still held after that, it changes nothing and exits 2.
- A launcher that finds a deploy under way waits at most 10 seconds for it, then says so and
  exits 1 (`sgpu-container`) or returns 1 (`env.sh`), before it runs anything.
- A tree that holds `DEPLOYED` or `.deploy.lock` is a deployment, and a launcher there refuses
  to run when `.deploy.lock` is not a regular file that it can read. A checkout that was never
  deployed into needs no lock.
- `fslatency.sh` lets go of the lock right after it sources `env.sh`: it runs no sgpu, and a
  probe stuck on a stalled filesystem would otherwise keep every deploy out for as long as it
  is stuck.
- The check that `deploy.sh` prints at the end sources `env.sh` in a subshell, so the lock is
  released when the check ends. An interactive shell that sources `env.sh` itself holds the
  lock until that shell exits.

Long jobs hold the lock for as long as they run: a backfill array, a merge, a store round
with its replication. When a deploy reports that sgpu commands still hold the lock:

1. Find them. The scheduled rounds run as Slurm jobs: `squeue -u <account> -o '%i %j %M'`
   lists them with their names and run times. On the host you deploy from,
   `lslocks | grep deploy.lock` or `fuser -v <deployment>/.deploy.lock` shows the processes
   there that hold the file.
2. Keep new rounds from starting: comment out their entries with `scrontab -e`, or hold
   queued jobs with `scontrol hold <jobid>`.
3. Let the running jobs finish, then deploy, with a longer `--wait` if one is about to end.
   Stop a job you cannot wait for with `scancel <jobid>`, as you would for any other change.
4. Restore the schedule: uncomment the entries, or `scontrol release <jobid>`.

When no sgpu runs from the deployment and the deploy still finds the lock held, a process
that holds it cannot end, for example one stuck on a stalled filesystem, or a node that
failed while it held the lock (a network filesystem can keep a failed client's lock until it
recovers it). Then remove `<deployment>/.deploy.lock` and deploy again: the deploy makes a
new lock file. Until then every launcher of that deployment refuses to run, because a
deployment without its lock file runs nothing.

The lock keeps launchers and deploys apart only when every host that runs either one sees
the others' locks on that file. [docs/deployment.md](../docs/deployment.md#the-deploy-lock)
says what the filesystem must provide and how to check it.
