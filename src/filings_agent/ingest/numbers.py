"""Turn financial-statement cell text into numbers.

Annual reports write negatives as "(1,234)" or "(7)%", use dashes for
zero/empty, and mix in currency symbols, percentages and unit suffixes
("169m"). The agent's SQL tool needs a clean NUMERIC plus its unit, while
the raw text is kept for citations.

Safety rule: anything ambiguous returns None rather than a guess. In
particular, digits separated by a space ("97 28") are two values fused by
the table detector, never one number.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_DASHES = {"-", "–", "—", "−", "nil", "n/a", "na", ""}
_CURRENCY = re.compile(r"[€$£¥]\s*")
_SUFFIX = re.compile(r"(?<=\d)\s*(%|bn|m|k)$", re.IGNORECASE)
_GROUPED = re.compile(r"^[+-]?\d{1,3}(,\d{3})*(\.\d+)?$|^[+-]?\d+(\.\d+)?$")


def parse_cell(raw: str | None) -> tuple[Decimal | None, str | None]:
    """Return (value, unit) for a table cell; (None, None) if not a number.

    >>> parse_cell("(1,234.5)")
    (Decimal('-1234.5'), None)
    >>> parse_cell("(7)%")
    (Decimal('-7'), '%')
    >>> parse_cell("97 28")
    (None, None)
    """
    if raw is None:
        return None, None
    text = raw.strip().replace("−", "-").replace("–", "-")
    if text.lower() in _DASHES:
        return None, None

    unit = None
    if text.endswith(")%"):  # "(7)%" -> "(7)" with unit %
        text, unit = text[:-1], "%"

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative, text = True, text[1:-1].strip()

    text = _CURRENCY.sub("", text).strip()
    match = _SUFFIX.search(text)
    if match:
        if unit is None:
            unit = match.group(1).lower()
        text = text[: match.start()].strip()

    if text.startswith("-") and negative:
        return None, None
    if not _GROUPED.match(text):  # rejects "97 28", "12,34", "abc"
        return None, None
    try:
        value = Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None, None
    return (-value if negative else value), unit


def parse_number(raw: str | None) -> Decimal | None:
    """Value only, for callers that don't need the unit.

    >>> parse_number("€ 2,016")
    Decimal('2016')
    """
    return parse_cell(raw)[0]
