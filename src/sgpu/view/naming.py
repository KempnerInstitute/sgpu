import re

_ALIASES: tuple[tuple[str, ...], ...] = (
    ("rtx", "6000", "RTX6K"),
)

_TOKEN = re.compile(r"[a-z]+\d+[a-z]*")


def short_model(model: str | None) -> str:
    text = str(model or "").strip().lower()
    if not text:
        return ""
    for entry in _ALIASES:
        needles, short = entry[:-1], entry[-1]
        if all(needle in text for needle in needles):
            return short
    found = _TOKEN.search(text)
    if found:
        return found.group(0).upper()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_").upper()[:11]


def joined_models(models) -> str:
    seen = []
    for model in models:
        short = short_model(model)
        if short and short not in seen:
            seen.append(short)
    return "+".join(seen)
