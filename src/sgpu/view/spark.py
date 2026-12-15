from collections.abc import Sequence

from sgpu._braille import braille_spark


def spark_row(label: str, values: Sequence[float | None], cells: int,
              width: int = 10) -> str:
    spark, lo, hi = braille_spark(values, cells)
    if not spark:
        return "%-*s %s" % (width, label, "-")
    return "%-*s %s  %.1f-%.1f" % (width, label, spark, lo, hi)
