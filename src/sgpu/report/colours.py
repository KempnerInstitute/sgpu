
ANSI_NAMED = frozenset(list(range(30, 38)) + list(range(90, 98)))

CUBE_LEVELS = (0, 95, 135, 175, 215, 255)
GREY_START, GREY_STEP = 8, 10

_SGR_BASE, _SGR_BRIGHT_BASE = 30, 90

NAMED_END = 15
CUBE_START, CUBE_END = 16, 231
GREY_START_CODE, GREY_END_CODE = 232, 255


def cube_colour(number: int) -> str:
    if CUBE_START <= number <= CUBE_END:
        offset = number - CUBE_START
        return "#%02x%02x%02x" % (CUBE_LEVELS[offset // 36],
                                  CUBE_LEVELS[(offset % 36) // 6],
                                  CUBE_LEVELS[offset % 6])
    if GREY_START_CODE <= number <= GREY_END_CODE:
        level = GREY_START + (number - GREY_START_CODE) * GREY_STEP
        return "#%02x%02x%02x" % (level, level, level)
    return ""


def named_class(number: int) -> str:
    if 0 <= number < 8:
        return "a%d" % (_SGR_BASE + number)
    if 8 <= number <= NAMED_END:
        return "a%d" % (_SGR_BRIGHT_BASE + number - 8)
    return ""


def plot_colour(number: int) -> str:
    cube = cube_colour(number)
    if cube:
        return cube
    return _NAMED_RGB.get(number, _FALLBACK)


_NAMED_RGB = {
    0: "#4d4d4d", 1: "#c0392b", 2: "#1e8449", 3: "#b8860b",
    4: "#2874a6", 5: "#8e44ad", 6: "#17a2b8", 7: "#909090",
    8: "#6b6b6b", 9: "#e74c3c", 10: "#2ecc71", 11: "#f1c40f",
    12: "#5dade2", 13: "#bb8fce", 14: "#48c9b0", 15: "#c8c8c8",
}
_FALLBACK = "#7f7f7f"


DASHES = ("solid", "dashed", "dotted", "dotdash", "dashdot")


def series_dashes(keys: list[str]) -> dict[str, str]:
    return {key: DASHES[i % len(DASHES)] for i, key in enumerate(keys)}


def series_colours(keys: list[str], palette) -> dict[str, str]:
    codes = list(palette or ())
    if not codes:
        return {key: _FALLBACK for key in keys}
    return {key: plot_colour(codes[i % len(codes)]) for i, key in enumerate(keys)}
