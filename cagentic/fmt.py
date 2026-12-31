"""Small display helpers shared by the persistence modules and the REPL.

These used to live in storage.py, which is now the SQLite object store — and
storage.py imports config, so anything importing it back (config did) closes an
import cycle. This module imports nothing from the package, so it is safe for
every layer to use.
"""

from __future__ import annotations

import time


def fmt_duration(seconds: float) -> str:
    """Compact "<n>s|m|h|d" duration. Negative values get the same magnitude,
    so an overdue reminder reads "2m" rather than "0m"."""
    s = abs(int(seconds))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h"
    return f"{s // 86400}d"


def fmt_left(seconds: float) -> str:
    """The time until something: "2h", "1h 50m", "5m".

    To the nearest minute. A reminder "in 2 hours" was confirmed with "in 1h", because a moment
    later 1 hour and 59 minutes are left, and so was one in 1 hour and 50 minutes.
    """
    hours, minutes = divmod(max(1, round(seconds / 60)), 60)
    return f"{hours}h {minutes}m" if hours and minutes else f"{hours}h" if hours else f"{minutes}m"


def fmt_ago(ts: int | float | None) -> str:
    """Relative time string ("3m ago", "2d ago"). Returns "?" for falsy input."""
    if not ts:
        return "?"
    delta = int(time.time()) - int(ts)
    return f"{fmt_duration(delta)} ago"


# Shared status glyph map. Keys are the canonical status strings used by
# reminders (pending/done/snoozed/cancelled), tasks (pending/active/done/
# blocked/failed/cancelled), and the REPL's /todo command.
STATUS_MARK: dict[str, str] = {
    "done": "✓",
    "pending": " ",
    "active": "→",
    "blocked": "✗",
    "snoozed": "z",
    "failed": "!",
    "cancelled": "✗",
}


def status_mark(status: str, default: str = "?") -> str:
    return STATUS_MARK.get(status or "", default)


def fmt_tokens(n: int) -> str:
    """Compact token count: 1200 -> '1.2k', 340 -> '340'.

    A per-turn line competes with the reply for attention, so the exact digit
    count matters less than the magnitude being readable at a glance.
    """
    n = int(n)
    if abs(n) < 1000:
        return str(n)
    if abs(n) < 1_000_000:
        return f"{n / 1000:.1f}k".replace(".0k", "k")
    return f"{n / 1_000_000:.1f}M".replace(".0M", "M")


def fmt_bytes(n: float) -> str:
    """ "5.2 GB", "36 GB", "167 MB", "12 KB". Decimal, as Ollama and Hugging Face count, and
    written as in the page (`fmtSize` in app.js)."""
    for unit, name in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
        # What rounds up to the next unit belongs to it: never "1000 MB".
        if n >= unit * 0.9995:
            digits = 1 if unit == 1e9 and n < 1e11 else 0
            return f"{n / unit:.{digits}f}".removesuffix(".0") + f" {name}"
    return f"{int(n)} bytes"


def fmt_cost(usd: float | None) -> str:
    """USD for display. Sub-cent turns are the common case on cached traffic,
    so round to 4dp there rather than showing an uninformative '$0.00'."""
    if usd is None:
        return ""
    if usd == 0:
        return "$0.00"
    if usd < 0.01:
        return f"${usd:.4f}"
    return f"${usd:,.2f}"


def fmt_reply_line(stats: dict) -> str:
    """The line under a reply, "28 tokens/s · 1m 4s · $0.01 (saved $0.03)", as in the app.

    The speed counts the writing only, not the loading and reading before it. No price for a
    model that runs on this computer, and none where the rate isn't known."""
    parts = []
    written, writing = int(stats.get("output") or 0), int(stats.get("write_ms") or 0) / 1000
    if written >= 20 and writing >= 0.2:
        speed = written / writing
        parts.append(f"{speed:.1f} tokens/s" if speed < 10 else f"{speed:.0f} tokens/s")
    seconds = float(stats.get("seconds") or 0)
    if seconds >= 1:
        minutes, rest = divmod(round(seconds), 60)
        parts.append(" ".join(f"{n}{unit}" for n, unit in ((minutes, "m"), (rest, "s")) if n))
    cost = stats.get("cost") or {}
    if (cost.get("spent") or 0) > 0:
        saved = cost.get("saved") or 0.0
        # Only claim a saving worth a cent — rounding noise reads as spin.
        less = f" (saved {fmt_cost(saved)})" if saved >= 0.005 else ""
        parts.append(fmt_cost(cost["spent"]) + less)
    return " · ".join(parts)
