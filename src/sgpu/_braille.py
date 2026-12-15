"""Braille sparklines, drawn by the plot of sgpu scope and the tree of sgpu view alike."""
import math
from collections.abc import Iterable

_DOTS = {(0, 0): 0x01, (0, 1): 0x02, (0, 2): 0x04, (0, 3): 0x40,
         (1, 0): 0x08, (1, 1): 0x10, (1, 2): 0x20, (1, 3): 0x80}


def braille_spark(values: Iterable[float | None],
                  cells: int) -> tuple[str, float | None, float | None]:
    """The sparkline; a nonfinite value is dropped, and a span that overflows draws nothing."""
    present: list[float] = [v for v in values if v is not None and math.isfinite(v)]
    if not present:
        return "", None, None
    lo, hi = min(present), max(present)
    span = (hi - lo) or 1.0
    if not math.isfinite(span):
        return "", None, None
    cells = max(1, cells)
    cols, n = cells * 2, len(present)
    out = []
    for col in range(cells):
        char = 0
        for sub in (0, 1):
            value = present[min(n - 1, (col * 2 + sub) * n // cols)]
            row = 3 - int(round((value - lo) / span * 3))
            char |= _DOTS[(sub, row)]
        out.append(chr(0x2800 + char))
    return "".join(out), lo, hi
