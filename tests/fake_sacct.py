"""sacct's ``-o`` answer as the real one prints it, for tests that hand rows to a parser."""


def delimiter_of(cmd: list[str]) -> str:
    """The field delimiter ``cmd`` asks sacct for: its ``--delimiter``, or sacct's ``|``."""
    return next((arg.split("=", 1)[1] for arg in cmd if arg.startswith("--delimiter=")), "|")


def answer(cmd: list[str], rows: list[dict[str, str]]) -> str:
    """``rows`` as sacct prints them for ``cmd``: the fields its ``-o`` names, in that order,
    joined by :func:`delimiter_of` with nothing escaped, one row a line."""
    fields = cmd[cmd.index("-o") + 1].split(",")
    delimiter = delimiter_of(cmd)
    return "".join(delimiter.join(row.get(name, "") for name in fields) + "\n" for row in rows)


def gpu_row(jobid: str, **fields: str) -> dict[str, str]:
    """A finished four-GPU job, with ``fields`` in place of its own."""
    row = {"JobID": jobid, "State": "COMPLETED", "JobName": "train", "Elapsed": "01:00:00",
           "NNodes": "1", "AllocTRES": "billing=8,cpu=8,gres/gpu=4,mem=64G,node=1",
           "Start": "2026-08-02T00:00:00", "End": "2026-08-02T01:00:00", "JobIDRaw": jobid,
           "Cluster": "odyssey", "User": "alice", "Account": "lab", "Partition": "gpu",
           "QOS": "normal", "Submit": "2026-08-01T23:00:00", "Eligible": "2026-08-01T23:00:00",
           "Timelimit": "1-00:00:00", "NodeList": "node01", "AdminComment": ""}
    row.update(fields)
    return row
