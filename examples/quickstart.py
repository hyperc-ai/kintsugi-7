"""A made-up shop: 40 past menus, one outcome in five known, one menu to decide."""

import numpy as np
import pandas as pd

from kintsugi import Kintsugi

g = np.random.default_rng(1)
offers = pd.DataFrame(
    {
        "item": [f"item-{i}" for i in g.integers(120, size=41 * 25)],
        "date": np.repeat(pd.date_range("2026-01-05", periods=41, freq="W-MON"), 25),
        "unit_cost": g.lognormal(3, 0.6, 41 * 25).round(2),
        "stars": g.uniform(2, 5, 41 * 25).round(1),
        "color": g.choice(["red", "blue", "green"], 41 * 25),
    }
).drop_duplicates(["item", "date"])
offers["expected_price"] = (offers.unit_cost * g.normal(1.2, 0.2, len(offers))).round(2)
rows = offers.merge(pd.DataFrame({"quantity": [1, 5, 25]}), how="cross")

sold = np.minimum(rows.quantity, g.poisson(4 * (rows.stars - 1.5)))
rows["profit"] = sold * rows.expected_price * 0.95 - rows.quantity * rows.unit_cost
today = rows.date == rows.date.max()
history, menu = rows[~today].copy(), rows[today].drop(columns="profit")
history.loc[g.random(len(history)) > 0.2, "profit"] = np.nan  # most outcomes were never recorded

model = Kintsugi.from_pretrained("hyperc/kintsugi-7")
decision = model.decide(history, menu)
print(decision.orders(caution=3).to_pandas())
print(decision.summary().to_pandas().round(2))
