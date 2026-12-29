import datetime as dt

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

from kintsugi.tables import Tables, dates, numbers, words


def small(**more):
    t = {"item": ["a", "a", "b"], "date": [1.0, 1.0, 2.0], "quantity": [1.0, 5.0, 2.0], "unit_cost": [2.0, 2.0, 3.0]}
    return t | {"profit": [1.0, None, -2.0]} | more


def menu(**more):
    return {"item": ["a", "c"], "date": [3.0, 3.0], "quantity": [1.0, 2.0], "unit_cost": [2.0, 1.0]} | more


@pytest.mark.parametrize("kind", [pa.table, pd.DataFrame, pl.DataFrame, dict])
def test_every_table_library_gives_the_same_request(kind):
    r = Tables(kind(small(color=["red", "red", "blue"])), kind(menu(color=["blue", None]))).rows(3.0)
    assert r.names == ["color"] and r.task[r.offer].tolist() == [False, False, False, True, True]
    np.testing.assert_array_equal(
        r.x[:, 0].numpy(), [1.0, 1.0, 0.0, 0.0, np.nan]
    )  # rarest first, ties by name; a gap stays a gap


def test_dates_as_timestamps_dates_and_text_are_days():
    day = dt.date(2026, 3, 1)
    want = [(day - dt.date(1970, 1, 1)).days]
    for column in (pa.array([day]), pa.array([dt.datetime(2026, 3, 1)]), pa.array(["2026-03-01"])):
        assert dates(pa.chunked_array([column]), "menu").tolist() == want
    with pytest.raises(ValueError, match="no ISO date"):
        dates(pa.chunked_array([["soon"]]), "menu")


def test_numbers_and_words():
    np.testing.assert_array_equal(numbers(pa.chunked_array([[True, None, False]])), [1.0, np.nan, 0.0])
    assert numbers(pa.chunked_array([["x"]])) is None
    np.testing.assert_array_equal(words([["b", "a", None], ["b"]]), [1.0, 0.0, np.nan, 1.0])


@pytest.mark.parametrize(
    ("history", "today", "message"),
    [
        ({k: v for k, v in small().items() if k != "profit"}, menu(), "lacks the column"),
        (small(profit_source=["market", "guess", None]), menu(), "unknown values"),
        (small(quantity=["x", "y", "z"]), menu(), "must hold numbers"),
        (small(item=["a", None, "b"]), menu(), "has gaps"),
        (small(), {k: v[:0] for k, v in menu().items()}, "menu is empty"),
        (small(), menu(date=[3.0, None]), "has gaps"),
    ],
)
def test_wrong_tables_are_refused_with_a_reason(history, today, message):
    with pytest.raises(ValueError, match=message):
        Tables(history, today)


def test_items_of_two_types_are_refused():
    with pytest.raises(TypeError, match="use one type"):
        Tables(small(), menu(item=[1, 2]))


def test_outcomes_on_the_menu_are_never_read():
    r = Tables(small(), menu(profit=[100.0, 100.0])).rows(3.0)
    assert np.isnan(r.y[r.task[r.offer]].numpy()).all()
