import contextlib
import io
import sys

from .. import _bounded


def answer(args):
    from . import query

    query.connect(args.db).close()

    try:
        return _capture(args, last=False)
    except query.StaleRead:
        return _capture(args, last=True)


def _capture(args, *, last: bool):
    from . import query

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = query.answer_here(args, last=last)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 2
            if exc.code and not isinstance(exc.code, int):
                print(exc.code, file=err)
    return code, out.getvalue(), err.getvalue()


def handler(op, args):
    if op == "setup":
        return None
    if op == "answer":
        return answer(*args)
    raise KeyError(op)


if __name__ == "__main__":
    from sgpu.sweep.query_worker import handler as canonical

    sys.exit(_bounded.serve(canonical))
