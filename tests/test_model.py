import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kintsugi import Kintsugi, NotEnoughHistory
from kintsugi.cli import main

pytestmark = pytest.mark.weights
EXPECTED = Path(__file__).with_name("expected.json")


@pytest.fixture(scope="module")
def decision(model, market):
    return model.decide(market.history, market.menu)


def test_the_release_has_the_published_size(model):
    assert sum(p.numel() for p in model.parameters()) == 2 * 4_888_645
    assert not model.training


def test_known_answer(decision):
    """The answer that the code gave when it was released. The numbers move by rounding between processors, not by more."""
    want, got = json.loads(EXPECTED.read_text()), decision.summary().to_pydict()
    assert got["orders"] == pytest.approx(want["orders"], abs=2)
    assert got["expected_profit"] == pytest.approx(want["expected_profit"], rel=0.05)


def test_more_caution_never_orders_more(decision):
    assert (np.diff(decision.quantities, axis=0) <= 0).all()


def test_orders_are_sizes_of_the_menu(decision, market):
    offered = set(zip(market.menu["item"].to_pylist(), market.menu["quantity"].to_pylist(), strict=True))
    for caution in range(1, 10):
        o = decision.orders(caution)
        assert set(zip(o["item"].to_pylist(), o["quantity"].to_pylist(), strict=True)) <= offered
        assert len(set(o["item"].to_pylist())) == len(o)
    assert len(decision.orders(3, all_items=True)) == len(set(market.menu["item"].to_pylist()))


def test_the_same_request_gets_the_same_answer(model, market, decision):
    again = model.decide(market.history, market.menu)
    np.testing.assert_array_equal(again.quantities, decision.quantities)
    np.testing.assert_array_equal(again.scenarios, decision.scenarios)


def test_every_menu_date_is_decided_as_if_alone(model, market, decision):
    h, m = market.history.to_pandas(), market.menu.to_pandas()
    both = model.decide(h, pd.concat([m, m.assign(date=m.date + 1)]))
    first = both.dates.to_numpy() == m.date.iloc[0]
    assert first.sum() * 2 == len(first)
    np.testing.assert_array_equal(both.quantities[:, first], decision.quantities)


def test_too_little_history_is_refused(model, market):
    h = market.history.to_pandas()
    h.loc[h.index[h.profit.notna()][11:], "profit"] = np.nan
    with pytest.raises(NotEnoughHistory):
        model.decide(h, market.menu)


@pytest.mark.parametrize("caution", [0, 10, 2.5, True])
def test_caution_out_of_range(decision, caution):
    with pytest.raises(ValueError, match="caution"):
        decision.orders(caution)


def test_save_and_load(model, market, decision, tmp_path):
    model.save_pretrained(tmp_path)
    again = Kintsugi.from_pretrained(tmp_path).decide(market.history, market.menu)
    np.testing.assert_array_equal(again.quantities, decision.quantities)


def test_command_line(model, market, decision, tmp_path):
    model.save_pretrained(tmp_path / "model")
    market.history.to_pandas().to_csv(tmp_path / "history.csv", index=False)
    market.menu.to_pandas().to_parquet(tmp_path / "menu.parquet")
    out = tmp_path / "orders.csv"
    assert (
        main(
            [
                str(tmp_path / "history.csv"),
                str(tmp_path / "menu.parquet"),
                "-o",
                str(out),
                "--model",
                str(tmp_path / "model"),
            ]
        )
        == 0
    )
    assert pd.read_csv(out)["quantity"].tolist() == decision.orders()["quantity"].to_pylist()
