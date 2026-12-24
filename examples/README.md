# Example configurations

Two complete sets of sgpu configuration files. Both directories hold the same nine files,
and the [configuration reference](../docs/configuration.md) documents every key in them.
The files carry no comments; the reference is their documentation.

| Directory | What it is |
|---|---|
| [`generic/`](generic/) | A starting point for any Slurm cluster with GPU partitions: two partitions, `gpu` and `gpu_long`, paths under `/srv/sgpu` and `/scratch/sgpu`, and addresses at `example.org`. |
| [`kempner-fas/`](kempner-fas/) | The deployment on the Kempner AI cluster at FAS Research Computing, with lab directories shown as `<lab>` and addresses replaced by placeholders at `example.org`. |

| File | Purpose |
|---|---|
| `scope.toml` | measurement: the Prometheus endpoint, series labels, report defaults, grading and the archive locations |
| `store.toml` | the collector that fills the finished-job archive |
| `view.toml` | defaults for `sgpu view` |
| `sweep.toml` | the scheduled sweep round, and the settings every sweep stage shares |
| `sweep-health-gate.toml` | the bounds a sweep must meet before anything acts on it |
| `sweep-enforce.toml` | the kill stage: which jobs may be canceled |
| `sweep-email.toml` | the email stage: who is written to, and how |
| `email_template.txt`, `email_template.html` | the notice sent to the owner of an idle job |

## Using a profile

1. Copy one directory to `configfiles/` in a source checkout, where every tool finds the
   files without a flag, or to a directory of your own and point `SGPU_SCOPE_CONFIG`,
   `SGPU_STORE_CONFIG`, `SGPU_VIEW_CONFIG` and `SGPU_SWEEP_CONFIG` at the files in it.
2. Replace the partitions, paths, addresses and placeholders with your own, as described in
   [Supplying another cluster's values](../docs/configuration.md#supplying-another-clusters-values).
3. Check what loaded with `sgpu scope config`, `sgpu store config`, `sgpu view config` and
   `sgpu sweep config`.
4. Run each sweep stage with its own file:

   ```bash
   sgpu sweep run --sweep
   sgpu sweep run --config configfiles/sweep-enforce.toml --kill
   sgpu sweep run --config configfiles/sweep-email.toml --email
   ```

   Without an arming word these cancel nothing and send nothing; they record what they
   would do. `--email test` sends every notice to the test address, and `--email execute`
   sends to the users. `--kill execute` would cancel jobs, and sgpu 0.1.1 refuses it:
   canceling is tested against a faked Slurm only, pending a live test in a later release.

The files name credential files, never credentials. Keep the credential files, the
recipients file and any edited copy of these examples out of version control.
