"""Turn raw table rows from a PDF into a clean header + data rows.

Real annual-report tables (e.g. Ryanair's 20-F) need three fixes that a
naive "first row is the header" approach gets wrong:

1. Multi-row headers. A typical header is
       |            | Fiscal Year ended March 31, |      |
       |            | 2024 | 2023 | 2022 |
       |            | €M   | €M   | €M   |
   All leading rows with no real numbers in them are header rows. Each value
   column gets a `period` (the year in its header) and a `unit` (€M, %, ...).

2. Merged columns. The table detector sometimes fuses two columns, giving a
   header cell "2022 2021" and data cells like "97 28". When a header cell
   holds k years and a data cell holds exactly k numbers, the column is split.
   Otherwise the cell is left as-is and the number parser rejects it, so a
   bad split can never become a wrong number.

3. Spanning captions. A header row with a single non-empty cell ("Fiscal Year
   ended March 31,") describes every column, so it becomes the table caption
   rather than being glued onto one column's label.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .numbers import parse_cell

# A year token in a header: "2024" or the "FY24" / "FY 24" / "FY'24" style.
YEAR = re.compile(r"(?<![\w,.])(?:FY\s?'?\d{2}|(?:19|20)\d{2})(?![\d,.])", re.IGNORECASE)


def to_year(token: str) -> int:
    digits = re.sub(r"\D", "", token)
    return 2000 + int(digits) if len(digits) == 2 else int(digits)


def years_in(text: str) -> list[int]:
    return [to_year(t) for t in YEAR.findall(text)]
UNIT_CELL = re.compile(
    r"^(?:[€$£]\s?(?:m|bn|k|000s?|'000)?|%|m|bn|(?:€|\$|£)?'?000s?|millions?|thousands?)$",
    re.IGNORECASE,
)
# One numeric token: optional bracket/sign/currency, digits with separators, optional %/suffix.
NUM_TOKEN = re.compile(r"\(?[-−–]?[€$£]?\d[\d,]*(?:\.\d+)?\)?(?:\s?%|m|bn|k)?(?:\)%)?")
MAX_HEADER_ROWS = 5


@dataclass
class CleanTable:
    caption: str | None
    header: list[str]           # one label per column; header[0] labels the row-label column
    periods: list[int | None]   # fiscal year per column, from the header
    units: list[str | None]     # unit per column (€M, %, ...), from the header
    rows: list[list[str]]       # data rows, same width as header
    table_level_period: bool = False  # periods came from one table-wide year, not per column


def _is_year(text: str) -> bool:
    return bool(YEAR.fullmatch(text.strip()))


def _is_header_row(row: list[str]) -> bool:
    """True if no value cell holds a real number (years and units don't count)."""
    for cell in row[1:]:
        cell = cell.strip()
        if not cell or UNIT_CELL.match(cell):
            continue
        if YEAR.sub("", cell).strip() == "" or all(_is_year(t) for t in cell.split()):
            continue
        value, _ = parse_cell(cell)
        if value is not None:
            return False
    return True


def _split_merged_columns(
    header_rows: list[list[str]], data_rows: list[list[str]]
) -> tuple[list[list[str]], list[list[str]]]:
    width = max(len(r) for r in header_rows + data_rows)
    pad = lambda r: r + [""] * (width - len(r))
    header_rows = [pad(r) for r in header_rows]
    data_rows = [pad(r) for r in data_rows]

    for j in reversed(range(1, width)):  # right to left so indices stay valid
        k = max((len(YEAR.findall(r[j])) for r in header_rows), default=0)
        if k < 2:
            continue

        def split(cell: str, tokens: list[str], k: int = k) -> list[str]:
            return tokens if len(tokens) == k else [cell] + [""] * (k - 1)

        for r in header_rows:
            years = YEAR.findall(r[j])
            r[j : j + 1] = split(r[j], years) if years else [r[j]] + [""] * (k - 1)
        for r in data_rows:
            tokens = NUM_TOKEN.findall(r[j])
            leftover = NUM_TOKEN.sub("", r[j]).strip()
            r[j : j + 1] = split(r[j], tokens if not leftover else [])
    return header_rows, data_rows


def normalise(raw_rows: list[list[str | None]]) -> CleanTable | None:
    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in raw_rows]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2 or max(len(r) for r in rows) < 2:
        return None

    n_header = 0
    while n_header < min(MAX_HEADER_ROWS, len(rows)) and _is_header_row(rows[n_header]):
        n_header += 1
    if n_header == len(rows):  # a text-only table (e.g. board attendance): first row is header
        n_header = 1

    header_rows, data_rows = rows[:n_header], rows[n_header:]

    # Spanning captions: header rows with one non-empty cell (outside column 0) and no year.
    def is_caption(r: list[str]) -> bool:
        filled = [c for c in r if c]
        return len(filled) == 1 and not r[0] and not YEAR.search(filled[0])

    captions = [next(c for c in r if c) for r in header_rows if is_caption(r)]
    header_rows = [r for r in header_rows if not is_caption(r)]

    if header_rows:
        header_rows, data_rows = _split_merged_columns(header_rows, data_rows)
    width = max(len(r) for r in header_rows + data_rows)
    header_rows = [r + [""] * (width - len(r)) for r in header_rows]
    data_rows = [r + [""] * (width - len(r)) for r in data_rows]

    header, periods, units = [], [], []
    for j in range(width):
        cells = [r[j] for r in header_rows if r[j]]
        header.append(" ".join(cells))
        years = [y for c in cells for y in years_in(c)]
        periods.append(years[0] if j > 0 and years else None)
        unit = next((c for c in cells if UNIT_CELL.match(c)), None)
        units.append(unit)

    # Category-column tables (asset classes, segments, fair-value levels) state one
    # year for the whole table, e.g. "Year ended March 31, 2024 Cost". Apply it to every
    # value column; if the header mentions several years we can't tell, so leave None.
    table_level = False
    if all(p is None for p in periods[1:]):
        header_years = {y for h in header for y in years_in(h)}
        if len(header_years) == 1:
            year = header_years.pop()
            periods = [None] + [year] * (width - 1)
            table_level = True

    # "Percentage of revenue" tables only put % on the first row ("Total revenues | 100 %"),
    # leaving "Staff costs | 11" looking like €11m. A row that is 100% in every value
    # column marks the whole table as percentages.
    hundred = re.compile(r"^100(?:\.0+)?\s?%$")
    if any(
        all(hundred.match(c) for c in r[1:] if c) and any(r[1:]) for r in data_rows
    ):
        units = [units[0]] + [u or "%" for u in units[1:]]

    # A unit in the row-label column header (e.g. "€m") applies to every value column.
    if units[0]:
        units = [units[0]] + [u or units[0] for u in units[1:]]
    units[0] = None

    return CleanTable(
        caption=" ".join(captions) or None,
        header=header,
        periods=periods,
        units=units,
        rows=data_rows,
        table_level_period=table_level,
    )


def row_period(label: str) -> int | None:
    """The year in a row label like "Balance at March 31, 2021", if exactly one."""
    years = set(years_in(label))
    return years.pop() if len(years) == 1 else None


def cell_period(col_period: int | None, table_level: bool, label: str) -> int | None:
    """A real year column always wins; otherwise a dated row label is more specific."""
    if col_period is not None and not table_level:
        return col_period
    return row_period(label) or col_period
