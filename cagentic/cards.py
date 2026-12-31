"""A card in words, for the terminal, which can't draw one.

The app draws a ```hud block in a reply, and what `show_widget` is given, as a chart, a table or a few
figures. In the terminal the first came out as the JSON it is written in, and the second as the line
"Showed a card" and no card: whoever asked for a chart there never saw one.

What comes out is Markdown, so that the terminal lays it out like any other table. The shapes are the
ones that models write (`chartData` and `cardOf` in app.js read the same). A card that isn't
understood is shown as it was written, never left out.
"""

from __future__ import annotations

import re
from typing import Any

_BAR = 24  # characters of the longest bar
_CHARTS = {"bar", "line", "pie", "column", "area", "donut", "doughnut", "histogram"}
_NUMBER = re.compile(r"-?\d[\d.,]*")
_VALUES = ("values", "value", "data", "y", "points")
_NAMES = ("label", "name", "category", "x", "title", "key", "day", "date", "month", "year")
# What an entry of a list is, and what is said about it.
_HEADS = ("title", "label", "name", "home", "day", "date", "text", "item")


# The kinds that `gateway._HUD_INSTRUCTIONS` names.
_BEGINS = re.compile(
    r"\s*\{\s*\"panel\"\s*:\s*\"(?:stats|metric|list|table|image|web|alert|progress|map|bar|line|pie"
    r"|actions|choices|form|checklist)\"",
    re.IGNORECASE,
)
# A block that is marked as JSON, or not at all, up to where one of those would begin.
MARKED_RX = re.compile(r"```(?:json)?[ \t]*\n(?=" + _BEGINS.pattern + ")", re.IGNORECASE)


def begins_card(text: str) -> bool | None:
    """Whether what stands in a block marked `json`, or not marked, is a card after all: models write
    it there as well. None when *text*, the beginning of it, doesn't say yet."""
    if _BEGINS.match(text):
        return True
    so_far = re.sub(r"\s", "", text)
    begun = '{"panel":"'.startswith(so_far) or re.fullmatch(r'\{"panel":"\w*', so_far)
    return None if begun else False


def from_block(source: str) -> str:
    """What a ```hud block shows, or "" when it can't be read."""
    from .written_calls import arguments

    # A comma too many before a bracket is the slip that small models make most.
    card = arguments(source) or arguments(re.sub(r",(\s*[}\]])", r"\1", source))
    kind = str(card.get("panel") or card.get("type") or "")
    if kind.lower() in ("chart", "graph"):
        kind = str(card.get("chart_type") or card.get("kind") or "bar")
    if isinstance(card.get("data"), dict):
        card = {**card["data"], **{k: v for k, v in card.items() if k != "data"}}
    said = {k: v for k, v in card.items() if k not in ("panel", "type", "title")}
    return as_markdown(kind, str(card.get("title") or ""), said) if said else ""


def as_markdown(kind: str, title: str, data: Any) -> str:
    """The card, or "" when there is nothing in it that could be shown."""
    kind = re.sub(r"[\s_-]*(?:chart|graph|plot)$", "", kind.strip().lower())
    data = data if isinstance(data, dict) else {"items": data}
    unit = _words(data.get("unit"))
    if kind in _CHARTS or (not kind and ("labels" in data or "datasets" in data)):
        body = _chart(data, unit, share=kind in ("pie", "donut", "doughnut"))
    else:
        body = _table(data) or _entries(data)
    if not body:
        return ""
    return f"**{_words(title)}**\n\n{body}" if title.strip() else body


def _words(value: Any) -> str:
    """One value in one line of Markdown."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "✓" if value else "✗"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, dict):
        value = " · ".join(filter(None, (_words(v) for v in value.values())))
    elif isinstance(value, list):
        value = ", ".join(filter(None, (_words(v) for v in value)))
    return " ".join(str(value).split()).replace("|", "\\|")


def _counted(value: Any) -> str:
    """1,200 and not 1200, unless the model has written it as text."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{value:,}" if isinstance(value, (int, float)) and value is not True else _words(value)


def _number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    found = _NUMBER.search(str(value or ""))
    try:
        return float(found[0].replace(",", "")) if found else None
    except ValueError:
        return None


def _series(data: dict) -> tuple[list[Any], list[tuple[str, list[Any]]]]:
    """The names below a chart, and its rows of numbers, each with a name of its own."""
    names: Any = next((data[k] for k in ("labels", "categories", "names") if data.get(k)), [])
    names = names if isinstance(names, list) else []
    for key in ("datasets", "series", "items", "data", "values", "points", "slices", "rows"):
        found = data.get(key)
        if isinstance(found, dict):
            return list(found), [("", list(found.values()))]
        if not isinstance(found, list) or not found:
            continue
        if all(isinstance(one, dict) for one in found):
            values: list[Any] = [next((one[k] for k in _VALUES if k in one), None) for one in found]
            called = [next((one[k] for k in _NAMES if k in one), "") for one in found]
            if all(isinstance(v, list) for v in values):
                return names, [(_words(n), v) for n, v in zip(called, values)]
            return called, [("", values)]
        if all(isinstance(one, list) and len(one) > 1 for one in found):
            return [one[0] for one in found], [("", [one[1] for one in found])]
        return names, [("", found)]
    return names, []


def _chart(data: dict, unit: str, share: bool) -> str:
    names, series = _series(data)
    count = max([len(names), *(len(values) for _, values in series)], default=0)
    if not series or not count:
        return ""
    names = [_words(n) for n in names] + [str(n + 1) for n in range(len(names), count)]
    columns = [[*values, *[None] * (count - len(values))] for _, values in series]
    if len(series) > 1:
        head = ["", *(f"{name} ({unit})" if unit else name for name, _ in series)]
        rows = [[name, *(_counted(v) for v in row)] for name, *row in zip(names, *columns)]
        return _rows(head, rows, numbers=len(series))
    numbers = [_number(value) for value in columns[0]]
    known = [abs(n) for n in numbers if n is not None]
    longest, whole = max(known, default=0) or 1, sum(known) or 1
    rows = []
    for name, value, number in zip(names, columns[0], numbers):
        long = abs(number or 0) / longest * _BAR
        bar = "█" * int(long) + ("▌" if long % 1 >= 0.5 else "")
        said = _counted(value)
        said += f" ({abs(number or 0) / whole:.0%})" if share and "%" not in f"{said}{unit}" else ""
        rows.append([name, said, bar])
    return _rows(["", series[0][0] or unit, ""], rows, numbers=1)


def _table(data: dict) -> str:
    rows, columns = data.get("rows"), data.get("columns") or data.get("headers") or []
    if not isinstance(rows, list) or not rows:
        return ""
    if all(isinstance(row, dict) for row in rows):
        keys = list(dict.fromkeys(key for row in rows for key in row))
        rows, columns = [[row.get(key) for key in keys] for row in rows], columns or keys
    head = [
        _words(c.get("label") or c.get("name")) if isinstance(c, dict) else _words(c)
        for c in columns
    ]
    return _rows(
        head, [[_words(c) for c in row] if isinstance(row, list) else [_words(row)] for row in rows]
    )


def _rows(head: list[str], rows: list[list[str]], numbers: int = 0) -> str:
    wide = max(len(head), *(len(row) for row in rows))
    lines = [[*line, *[""] * (wide - len(line))] for line in (head, *rows)]
    rule = ["---:" if 0 < n <= numbers else "---" for n in range(wide)]
    return "\n".join(f"| {' | '.join(line)} |" for line in (lines[0], rule, *lines[1:]))


def _entries(data: dict) -> str:
    """Everything that is no chart and no table: a list, some figures, search hits, the weather."""
    out: list[str] = []
    for key, value in data.items():
        if key in ("color", "colors", "level", "prompt", "submit", "button") or value in (
            None,
            "",
            [],
            {},
        ):
            continue
        if isinstance(value, list):
            out += [f"- {_entry(one)}" for one in value]
        elif key in ("text", "caption", "sub", "value", "delta"):
            unit = data.get("unit") if key == "value" else ""
            out.append(f"{_words(value)} {_words(unit)}".strip() + "\n")
        elif key != "unit":
            out.append(f"- {key.replace('_', ' ')}: {_words(value)}")
    return "\n".join(out)


def _entry(one: Any) -> str:
    if not isinstance(one, dict):
        return _words(one)
    head = next((key for key in _HEADS if one.get(key)), "")
    link = str(one.get("url") or "")
    said = _words(one.get(head)) if head else ""
    if link:
        said = f"[{said or link}]({link})"
    rest = [
        f"{_words(value)}%" if key in ("pct", "percent") else _words(value)
        for key, value in one.items()
        if key not in (head, "url", "prompt", "color") and value not in (None, "")
    ]
    return ": ".join(filter(None, (said, " · ".join(filter(None, rest)))))
