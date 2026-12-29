"""Small simulated markets with incomplete records. Everything the benchmark needs is in this file; NumPy and PyArrow are enough to run it.

An offer is one item on one date, in four order sizes. An order sells until the item's demand is used up; what is left is written off at 60% of its
cost. The price that is finally paid differs from the expected one by the item's hidden quality, by the date, and by luck.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

KINDS = ("random", "chosen", "hidden", "winners", "few")
SIZES = np.array([1.0, 4.0, 16.0, 64.0])
ITEMS, DATES, WIDTH, TODAY = 200, 60, 40, 80
TAKEN = 0.25  # share of past offers with a known outcome
FEW = 50


@dataclass(frozen=True)
class Market:
    kind: str
    seed: int
    history: pa.Table
    menu: pa.Table
    truth: np.ndarray  # true profit of every row of the menu

    def best(self) -> float:
        """The profit of perfect hindsight: the best size of every offer, or none."""
        return float(np.maximum(self.truth.reshape(-1, len(SIZES)).max(1), 0).sum())


def make(kind: str, seed: int) -> Market:
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; known are {KINDS}")
    g = np.random.default_rng([20261229, KINDS.index(kind), seed])
    # ---- items
    quality = g.normal(size=ITEMS)  # never recorded
    demand = np.exp(g.normal(2.3, 1.1, ITEMS))
    cost = np.exp(g.normal(3.0, 0.8, ITEMS))
    rating = np.clip(3.8 + 0.5 * (0.5 * quality + g.normal(size=ITEMS)), 1, 5)
    # ---- offers: all past menus, then today's
    n_past = DATES * WIDTH
    item = np.concatenate(
        [g.choice(ITEMS, WIDTH, replace=False) for _ in range(DATES)] + [g.choice(ITEMS, TODAY, replace=False)]
    )
    date = np.concatenate([np.repeat(np.arange(DATES), WIDTH), np.full(TODAY, DATES + 6)]).astype(float)
    n = len(item)
    season = np.cumsum(g.normal(0, 0.012, DATES + 7))  # the level of prices wanders
    unit = cost[item] * np.exp(g.normal(0, 0.12, n))
    rivals = g.poisson(3, n).astype(float)
    margin = g.normal(0.22, 0.18, n)
    price = unit * (1 + margin)
    paid = price * (
        1 + 0.07 * quality[item] - 0.025 * (rivals - 3) + season[date.astype(int)] + g.normal(0, 0.08, n) - 0.05
    )
    sold = g.poisson(demand[item] * np.exp(g.normal(0, 0.4, n)) * np.exp(-0.08 * (rivals - 3)))
    qty = np.tile(SIZES, (n, 1))
    units = np.minimum(qty, sold[:, None])
    profit = units * (0.92 * paid - unit)[:, None] - (qty - units) * 0.6 * unit[:, None]
    # ---- which size of which past offer has a known outcome
    seen_demand = demand[item] * np.exp(g.normal(0, 0.35, n))
    past = np.arange(n_past)
    looks = 6 * margin + 0.5 * (rating[item] - 3.8) - 0.15 * (rivals - 3)
    wish = {"random": 0 * looks, "hidden": 0.5 * looks + 1.5 * quality[item]}.get(kind, looks)[past]
    want = FEW if kind == "few" else round(TAKEN * n_past)
    size = np.abs(np.log(SIZES)[None] - np.log(np.maximum(seen_demand[past], 1))[:, None]).argmin(
        1
    )  # near the demand that the buyer saw
    size = np.where(g.random(n_past) < 0.3, g.integers(len(SIZES), size=n_past), size)
    luck = g.gumbel(size=n_past)
    if kind == "winners":  # losses mostly do not reach the record
        lost = profit[past, size] < 0
        wish = wish - 2.5 * lost
    taken = np.argsort(-(wish + luck))[:want]
    known = np.zeros((n, len(SIZES)), bool)
    known[taken, size[taken]] = True
    # ---- the tables
    rows = lambda v: np.repeat(v, len(SIZES))
    gaps = lambda v: np.where(g.random(n) < 0.1, np.nan, v)
    columns = {
        "item": rows(item),
        "date": rows(date),
        "quantity": qty.ravel(),
        "unit_cost": rows(np.round(unit, 2)),
        "expected_price": rows(np.round(price, 2)),
        "demand_estimate": rows(gaps(np.round(seen_demand, 1))),
        "rating": rows(gaps(np.round(rating[item], 1))),
        "rivals": rows(rivals),
        "weight": rows(np.round(np.exp(g.normal(size=ITEMS))[item], 2)),
        "views": rows(gaps(np.round(np.exp(g.normal(4, 1, n))))),
    }
    table = pa.table({k: pa.array(v, from_pandas=True) for k, v in columns.items()})
    cut = n_past * len(SIZES)
    outcome = pa.array(np.where(known, profit, np.nan).ravel()[:cut], from_pandas=True)
    history = (
        table.slice(0, cut)
        .append_column("profit", outcome)
        .append_column("taken", pa.array(known.ravel()[:cut].astype(float)))
    )
    return Market(kind, seed, history, table.slice(cut), profit.ravel()[cut:])
