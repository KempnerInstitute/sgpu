"""The sgpu a bin/ script runs under test: this interpreter on the sgpu under test, no .venv."""
import pathlib
import shlex
import sys

import sgpu


def environment(directory: pathlib.Path) -> dict[str, str]:
    """SGPU_CMD and SGPU_PYTHON for env.sh; the command sets PYTHONPATH, which env.sh unsets."""
    directory.mkdir(parents=True, exist_ok=True)
    command = directory / "sgpu"
    source = pathlib.Path(sgpu.__file__).resolve().parents[1]
    command.write_text('#!/bin/sh\nPYTHONPATH=%s\nexport PYTHONPATH\nexec %s -m sgpu "$@"\n'
                       % (shlex.quote(str(source)), shlex.quote(sys.executable)))
    command.chmod(0o755)
    return {"SGPU_CMD": str(command), "SGPU_PYTHON": sys.executable}
