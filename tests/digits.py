"""Numbers spelled in digits other than ASCII, which no reader takes as a number."""

FULL_WIDTH = str.maketrans("0123456789", "".join(chr(0xFF10 + n) for n in range(10)))

ARABIC_INDIC = str.maketrans("0123456789", "".join(chr(0x0660 + n) for n in range(10)))

SUPERSCRIPT = str.maketrans("0123456789", "".join(map(chr, (
    0x2070, 0xB9, 0xB2, 0xB3, 0x2074, 0x2075, 0x2076, 0x2077, 0x2078, 0x2079))))


def spelled(text: str) -> list[str]:
    """``text`` with its digits full-width, then with them Arabic-Indic."""
    return [text.translate(FULL_WIDTH), text.translate(ARABIC_INDIC)]


def year_spelled(text: str) -> list[str]:
    """``text``, a time that starts with its four-digit year, with the year in each set of
    digits :func:`spelled` gives, which ``time.strptime`` still reads as a year."""
    return [year + text[4:] for year in spelled(text[:4])]


def isdigit_spellings(text: str) -> list[str]:
    """``text`` in each set of digits that ``str.isdigit`` takes beyond ASCII: full-width,
    Arabic-Indic and superscript, which ``int`` refuses."""
    return spelled(text) + [text.translate(SUPERSCRIPT)]
