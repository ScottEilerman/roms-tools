"""Read the releases of a CDR forcing from a table with one row per release."""

import csv
import math
import numbers
import re
from collections import Counter
from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError

from roms_tools.setup.bgc_model import BGCCdrLite
from roms_tools.setup.cdr_release import TracerPerturbation

#: Kind of release -> the tracer it feeds and the sign of its flux.
_KINDS = {
    "oae": (BGCCdrLite.ROLE_ALK, 1.0),  # adds alkalinity
    "dor": (BGCCdrLite.ROLE_DIC, -1.0),  # removes DIC
}

#: Columns with the names, units and meaning of the :class:`Release` fields.
_RELEASE_NUMBERS = ("lat", "lon", "depth", "hsc", "vsc")

_REQUIRED = ("name", "kind", *_RELEASE_NUMBERS, "start", "end")

#: The two ways to say how much; each row uses exactly one.
_SIZES = ("rate", "amount")


def read_release_table(
    table: str | Path | pd.DataFrame, where: Mapping[str, Any] | None = None
) -> list[TracerPerturbation]:
    """Build one release per row of a table.

    See :meth:`roms_tools.CDRForcing.from_table` for the columns and the rules.

    Parameters
    ----------
    table : str, Path or pd.DataFrame
        The table, or the path of a CSV file that holds it.
    where : mapping, optional
        Column names and values: only rows that match all of them are read.

    Returns
    -------
    list of TracerPerturbation
        The releases, in the order of the rows.
    """
    columns, rows = _read_rows(table)
    missing = [column for column in _REQUIRED if column not in columns]
    if not any(column in columns for column in _SIZES):
        missing.append(" or ".join(_SIZES))
    if missing:
        raise ValueError(
            f"The release table has no column {', '.join(map(repr, missing))}. "
            f"Its columns are {columns}."
        )
    return [
        _build_release(number, cells)
        for number, cells in _select(columns, rows, where or {}).items()
    ]


def _read_rows(
    table: str | Path | pd.DataFrame,
) -> tuple[list[str], dict[int, dict[str, Any]]]:
    """Return the column names, and the cells of each row that is not blank.

    Rows are keyed by their number as a spreadsheet shows it (the header is row
    1). Text is stripped of surrounding spaces and a blank cell is ``None``.
    """
    if isinstance(table, pd.DataFrame):
        header = list(table.columns)
        body = table.astype(object).values.tolist()
    else:
        # Not pandas: it renames a repeated column, takes the first column as an
        # index when the rows are longer than the header, and reads "NA" as blank.
        # strict: otherwise an unclosed quote swallows the rows after it.
        with open(table, newline="", encoding="utf-8-sig") as file:
            try:
                header, *body = list(csv.reader(file, strict=True)) or [[]]
            except (csv.Error, UnicodeDecodeError) as error:
                raise ValueError(
                    f"Cannot read the release table {table} as comma-separated "
                    f"UTF-8 text: {error}."
                ) from error

    header = [str(column).strip() for column in header]
    columns = [column for column in header if column]
    repeated = [column for column, count in Counter(columns).items() if count > 1]
    if repeated:
        raise ValueError(f"The release table repeats the column(s) {repeated}.")

    rows = {}
    for number, values in enumerate(body, start=2):
        cells = [_clean(value) for value in values]
        if all(cell is None for cell in cells):
            continue
        # A comma too many or too few moves numbers into the wrong column.
        if len(cells) != len(header):
            raise ValueError(
                f"Release table row {number} has {len(cells)} cells, but the header "
                f"has {len(header)}. A cell with a comma in it needs quotes, and a "
                "blank cell needs its comma: if a spreadsheet left out the blank "
                "cells at the end of the row, put a column last that is never blank."
            )
        if any(cell is not None for name, cell in zip(header, cells) if not name):
            raise ValueError(
                f"Release table row {number} has a value in a column without a name. "
                "Name the column or leave it out (`index=False` in pandas' `to_csv`)."
            )
        rows[number] = {name: cell for name, cell in zip(header, cells) if name}
    return columns, rows


def _clean(value: Any) -> Any:
    """Strip text; return ``None`` for a blank cell, and 1 for 1.0.

    pandas turns a column of whole numbers into floats when one of them is blank,
    which would rename a release or a run from ``1`` to ``1.0``.
    """
    if isinstance(value, str):
        return value.strip() or None
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    return int(value) if isinstance(value, float) and value.is_integer() else value


def _select(
    columns: list[str], rows: dict[int, dict[str, Any]], where: Mapping[str, Any]
) -> dict[int, dict[str, Any]]:
    """Return the rows that match every item of ``where``."""
    if not rows:
        raise ValueError("The release table has no rows.")
    for column in where:
        if column not in columns:
            raise ValueError(
                f"`where` names the column {column!r}, which the release table "
                f"does not have. Its columns are {columns}."
            )
        # Of all rows, so that the order of the columns in `where` does not matter
        blank = [number for number, cells in rows.items() if cells[column] is None]
        if blank:
            raise ValueError(
                f"`where` cannot select by {column!r}: it is blank in row(s) "
                f"{blank} of the release table."
            )
    for column, value in where.items():
        found = sorted({str(cells[column]) for cells in rows.values()})
        rows = {n: cells for n, cells in rows.items() if _matches(cells[column], value)}
        if not rows:
            raise ValueError(
                f"No row of the release table has {column!r} equal to {value!r}. "
                f"Values found: {found}."
            )
    return rows


def _matches(cell: Any, wanted: Any) -> bool:
    """Whether a cell has the value that ``where`` asks for.

    A number matches the cells that are the same number, and text matches as text.
    """
    if isinstance(wanted, numbers.Real) and not isinstance(wanted, bool):
        return _as_number(cell) == wanted
    return str(cell) == str(_clean(wanted))


def _as_number(value: Any) -> float | None:
    """Read a value as a number; return ``None`` if it is not one."""
    # float() reads True as 1, and "1_000" as 1000
    if isinstance(value, bool | np.bool_) or "_" in str(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_release(number: int, cells: dict[str, Any]) -> TracerPerturbation:
    """Build the release of one row: a constant flux from ``start`` to ``end``."""
    row = f"Release table row {number}"
    if cells["name"] is not None:
        row += f" ({cells['name']})"
    blank = [column for column in _REQUIRED if cells[column] is None]
    if blank:
        raise ValueError(f"{row}: {', '.join(map(repr, blank))} is blank.")

    kind = str(cells["kind"]).lower()
    if kind not in _KINDS:
        raise ValueError(
            f"{row}: unknown kind {cells['kind']!r}. Valid kinds: {list(_KINDS)}."
        )
    tracer, sign = _KINDS[kind]

    start = _to_datetime(row, "start", cells["start"])
    end = _to_datetime(row, "end", cells["end"])
    if end <= start:
        raise ValueError(f"{row}: 'end' ({end}) is not after 'start' ({start}).")

    given = [column for column in _SIZES if cells.get(column) is not None]
    if len(given) != 1:
        raise ValueError(
            f"{row}: give either 'rate' or 'amount', got "
            f"{'both' if given else 'neither'}."
        )
    size = _to_number(row, given[0], cells[given[0]])
    if size <= 0:
        raise ValueError(
            f"{row}: {given[0]!r} must be positive for every kind, got {size}. "
            "The kind sets the sign of the flux."
        )
    rate = size if given[0] == "rate" else size / (end - start).total_seconds()

    numbers = {
        column: _to_number(row, column, cells[column]) for column in _RELEASE_NUMBERS
    }
    try:
        return TracerPerturbation(
            name=str(cells["name"]),
            **numbers,
            times=[start, end],
            tracer_set="cdr_lite",
            tracer_fluxes={tracer: [sign * rate, 0.0]},
        )
    except ValidationError as error:
        raise ValueError(f"{row}: {error}") from error


def _to_number(row: str, column: str, value: Any) -> float:
    """Convert a cell to a finite float."""
    number = _as_number(value)
    if number is None or not math.isfinite(number):
        raise ValueError(f"{row}: {column!r} is not a finite number: {value!r}.")
    return number


def _to_datetime(row: str, column: str, value: Any) -> datetime:
    """Convert a cell to a datetime.

    Text must be an ISO date: ``1/2/2020`` is January or February, depending on
    who reads it, and spreadsheets write dates that way.
    """
    if isinstance(value, str):
        try:
            # fromisoformat takes any character between the date and the time, so it
            # would read the zone in "2012-05-01+05:30" as the time of day.
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}([T ].*)?", value):
                raise ValueError
            time = datetime.fromisoformat(value)
        except ValueError:
            raise ValueError(
                f"{row}: {column!r} is not an ISO date (YYYY-MM-DD or "
                f"YYYY-MM-DD HH:MM:SS): {value!r}."
            ) from None
    elif isinstance(value, date):  # datetime and pd.Timestamp are dates too
        time = pd.Timestamp(value).to_pydatetime()
    else:
        raise ValueError(f"{row}: {column!r} is not a date: {value!r}.")
    if time.tzinfo is not None:
        raise ValueError(
            f"{row}: {column!r} has a time zone ({value}). Give model time without one."
        )
    return time
