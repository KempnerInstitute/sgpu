from sgpu import _braille


def test_scope_and_view_draw_the_one_sparkline():
    from sgpu.scope import plot
    from sgpu.view import spark
    assert plot.braille_spark is spark.braille_spark is _braille.braille_spark


def test_a_sparkline_is_as_wide_as_asked_and_spans_the_readings():
    line, lo, hi = _braille.braille_spark([3.0, None, 1.0, 2.0], 5)
    assert len(line) == 5 and (lo, hi) == (1.0, 3.0)
    assert all(0x2800 <= ord(ch) <= 0x28FF for ch in line)
