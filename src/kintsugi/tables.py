"""From two tables, a history and a menu, to the flat tensors of one request.

Any table that speaks the Arrow PyCapsule interface is read: pandas, Polars, PyArrow, DuckDB and others. Every column that is not named
below is a feature. Features need no description, order or unit: numbers are read by rank, text by how common it is, gaps as gaps.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyarrow as pa
import torch

from .request import SOURCES, Rows, from_long, thin

ITEM, DATE, QUANTITY, UNIT_COST, PROFIT = "item", "date", "quantity", "unit_cost", "profit"
PRICE, TAKEN, SOURCE = "expected_price", "taken", "profit_source"
RESERVED = (ITEM, DATE, QUANTITY, UNIT_COST, PROFIT, PRICE, TAKEN, SOURCE)
BUDGET = 150_000_000  # numbers of history that are read; a longer history is thinned by whole offers, evenly over time


def as_table(data: Any, what: str) -> pa.Table:
    if isinstance(data, pa.Table):
        table = data
    elif type(data).__module__.startswith("pandas"):
        table = pa.Table.from_pandas(data, preserve_index=False)
    elif isinstance(data, dict) or hasattr(data, "__arrow_c_stream__"):
        table = pa.table(data)
    else:
        raise TypeError(
            f"{what} must be a table (pandas, Polars, PyArrow, a dict of columns, or anything with __arrow_c_stream__), "
            f"not {type(data).__name__}"
        )
    # Polars hands over text as string views, which many Arrow functions cannot index yet
    fields = [f.with_type(pa.large_string()) if pa.types.is_string_view(f.type) else f for f in table.schema]
    return table.cast(pa.schema(fields))


def numbers(column: pa.ChunkedArray) -> np.ndarray | None:
    """A column as float64 with NaN for gaps, or None when it holds text."""
    kind = column.type
    if pa.types.is_dictionary(kind):
        return numbers(column.cast(kind.value_type))
    if pa.types.is_null(kind):
        return np.full(len(column), np.nan)
    if pa.types.is_temporal(kind) and not pa.types.is_duration(kind) and not pa.types.is_time(kind):
        return days(column)
    values = column.to_numpy(zero_copy_only=False)
    if values.dtype.kind == "m":
        return np.where(np.isnat(values), np.nan, values.astype(np.int64).astype(np.float64))
    try:
        return values.astype(np.float64)
    except (TypeError, ValueError):
        return None


def days(column: pa.ChunkedArray) -> np.ndarray:
    """Dates and times as days since 1970."""
    micros = (
        column.cast(pa.timestamp("us"), safe=False)
        if getattr(column.type, "tz", None) is None
        else column.cast(pa.timestamp("us", column.type.tz), safe=False)
    )
    raw = micros.cast(pa.int64()).to_numpy(zero_copy_only=False).astype(np.float64)
    return raw / 86_400e6


def dates(column: pa.ChunkedArray, what: str) -> np.ndarray:
    """The date column: numbers of any unit, dates, timestamps, or ISO text."""
    kind = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
    if pa.types.is_string(kind) or pa.types.is_large_string(kind) or pa.types.is_string_view(kind):
        try:
            return days(column.cast(pa.string()).cast(pa.timestamp("us")))
        except pa.ArrowInvalid as e:
            raise ValueError(f"the column {DATE!r} of the {what} holds text that is no ISO date: {e}") from None
    values = numbers(column)
    if values is None:
        raise ValueError(f"the column {DATE!r} of the {what} holds neither numbers nor dates")
    return values


def words(parts: list[list]) -> np.ndarray:
    """Text as numbers: how common a value is in the request, rarest first. Gaps stay gaps."""
    text = np.concatenate([np.array(["" if x is None else str(x) for x in p], dtype=str) for p in parts])
    none = np.concatenate([np.array([x is None for x in p], dtype=bool) for p in parts])
    kinds, of, n = np.unique(text[~none], return_inverse=True, return_counts=True)
    place = np.empty(len(kinds))
    place[np.argsort(n, kind="stable")] = np.arange(len(kinds))
    out = np.full(len(text), np.nan)
    out[~none] = place[of]
    return out


def origins(column: pa.ChunkedArray) -> np.ndarray:
    """``profit_source`` as codes. A gap says nothing; an unknown word is an error rather than a silent gap."""
    known = {w: i for i, w in enumerate(SOURCES) if w}
    said = [None if v is None else str(v).strip().lower() for v in column.to_pylist()]
    if strange := sorted({v for v in said if v and v not in known}):
        raise ValueError(f"unknown values in {SOURCE!r}: {strange[:5]}; known are {sorted(known)}")
    return np.array([known.get(v, 0) if v else 0 for v in said], np.uint8)


def _items(history: pa.Table, menu: pa.Table) -> tuple[np.ndarray, np.ndarray]:
    """The distinct items, in their own type, and the place of every row's item among them."""
    parts = []
    for t, what in ((history, "history"), (menu, "menu")):
        column = t[ITEM]
        if column.null_count:
            raise ValueError(f"the column {ITEM!r} of the {what} has gaps")
        parts.append(column.cast(column.type.value_type) if pa.types.is_dictionary(column.type) else column)
    values = [p.to_numpy(zero_copy_only=False) for p in parts]
    texts = [v.dtype.kind in "OUST" for v in values]
    if texts[0] != texts[1]:
        raise TypeError(
            f"the column {ITEM!r} is {parts[0].type} in the history and {parts[1].type} in the menu; use one type"
        )
    return np.unique(np.concatenate(values), return_inverse=True)


class Tables:
    """A checked history and menu. ``rows(day)`` is the request for the menu of one date."""

    def __init__(self, history: Any, menu: Any):
        self.history, self.menu = as_table(history, "the history"), as_table(menu, "the menu")
        for t, what, needed in (
            (self.history, "history", (ITEM, DATE, QUANTITY, UNIT_COST, PROFIT)),
            (self.menu, "menu", (ITEM, DATE, QUANTITY, UNIT_COST)),
        ):
            if missing := [c for c in needed if c not in t.column_names]:
                raise ValueError(f"the {what} lacks the column(s) {', '.join(missing)}")
            if len(set(t.column_names)) < len(t.column_names):
                raise ValueError(f"the {what} has two columns of the same name")
        if not len(self.menu):
            raise ValueError("the menu is empty")
        self.items, self.item = _items(self.history, self.menu)
        n = len(self.history)
        self.task = np.arange(len(self.item)) >= n
        self.date = np.concatenate([dates(self.history[DATE], "history"), dates(self.menu[DATE], "menu")])
        if not np.isfinite(self.date[n:]).all():
            raise ValueError(f"the column {DATE!r} of the menu has gaps")
        self.quantity, self.cost, self.price = (self._both(c) for c in (QUANTITY, UNIT_COST, PRICE))
        self.quantity = np.where(
            np.isfinite(self.date), self.quantity, np.nan
        )  # history without a date belongs to no menu
        self.profit = np.concatenate(
            [self._number(self.history, PROFIT), np.full(len(self.menu), np.nan)]
        )  # outcomes on the menu are never read
        self.taken = np.nan_to_num(np.concatenate([self._number(self.history, TAKEN), np.zeros(len(self.menu))])) > 0
        self.source = np.zeros(len(self.item), np.uint8)
        if SOURCE in self.history.column_names:
            self.source[:n] = np.where(np.isfinite(self.profit[:n]), origins(self.history[SOURCE]), 0)
        self.features = [c for c in self.history.column_names if c not in RESERVED]

    def _number(self, t: pa.Table, name: str) -> np.ndarray:
        if name not in t.column_names:
            return np.full(len(t), np.nan)
        if (values := numbers(t[name])) is None:
            raise ValueError(f"the column {name!r} must hold numbers")
        return values

    def _both(self, name: str) -> np.ndarray:
        return np.concatenate([self._number(self.history, name), self._number(self.menu, name)])

    @property
    def days(self) -> list[float]:
        return np.unique(self.date[self.task]).tolist()

    def rows(self, day: float, as_of: float | None = None, seed: int = 0) -> Rows:
        """The request for the menu of ``day``. ``meta["order"]`` holds the place of every row in history + menu."""
        mine = np.nonzero(~self.task | (self.date == day))[0]
        now = day if as_of is None else max(day, as_of)
        v = [a[mine] for a in (self.item, self.date, self.quantity, self.cost, self.price)]
        source = self.source[mine]
        r = from_long(
            *v,
            np.zeros((len(mine), 0)),
            self.profit[mine],
            self.task[mine],
            chosen=self.taken[mine],
            now=now,
            source=source if source.any() else None,
        )
        r = thin(r, BUDGET // max(len(self.features), 1), seed)
        order = mine[r.meta["order"].numpy()]
        past, n = order < len(self.history), len(self.history)
        x = np.empty((len(order), len(self.features)))
        for j, name in enumerate(self.features):
            parts = [(past, self.history[name].take(pa.array(order[past])))]
            if name in self.menu.column_names:
                parts.append((~past, self.menu[name].take(pa.array(order[~past] - n))))
            else:
                x[~past, j] = np.nan
            values = [numbers(c) for _, c in parts]
            if any(p is None for p in values):
                x[np.concatenate([np.nonzero(m)[0] for m, _ in parts]), j] = words([c.to_pylist() for _, c in parts])
                continue
            for (m, _), p in zip(parts, values, strict=True):
                x[m, j] = p
        r.x, r.names = torch.as_tensor(x), self.features
        r.meta["order"] = torch.as_tensor(order)
        return r
