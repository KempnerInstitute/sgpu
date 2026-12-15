# Site configuration directory

When sgpu runs from a source checkout, each tool also looks for its configuration file in this
directory: `scope.toml`, `store.toml`, `view.toml`, `sweep.toml` and `sweep-health-gate.toml`,
and the deployment scripts in `bin/sweep/` read `sweep-enforce.toml` and `sweep-email.toml`
from here. The repository tracks only this README; every other file here is ignored by git so
that a site's paths, allowlists and mail settings never enter version control.

Start from `examples/generic/` or, on the Kempner AI cluster, `examples/kempner-fas/`, copy the
files you need into this directory, and fill in the placeholders. An installed copy of sgpu
does not read this directory; see [docs/configuration.md](../docs/configuration.md) for the
search order of each tool.
