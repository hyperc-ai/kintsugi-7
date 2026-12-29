"""The public interface: ``Kintsugi.from_pretrained(...)``, ``decide(history, menu)`` and the ``Decision`` it returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import torch
from huggingface_hub import PyTorchModelHubMixin
from torch import nn

from . import tables
from .answer import RARE, answer
from .encode import MIN_KNOWN, Effort, build
from .network import Config, Network
from .orders import CHARGES

LEVELS = len(CHARGES)
DEFAULT_CAUTION = 3


class NotEnoughHistory(ValueError):
    """Fewer than ``MIN_KNOWN`` past offers have a known outcome, so there is nothing to learn from."""


def _level(caution: int) -> int:
    if isinstance(caution, bool) or caution not in range(1, LEVELS + 1):
        raise ValueError(
            f"caution must be a whole number from 1 (most daring) to {LEVELS} (most careful), not {caution!r}"
        )
    return int(caution) - 1


@dataclass(frozen=True)
class Decision:
    """The orders for every item on the menu at each of the nine levels of caution."""

    items: pa.Array  # one entry per item and date on the menu that has a valid size
    dates: pa.Array  # in the type of the menu
    quantities: np.ndarray  # (levels, entries), 0 = no order
    unit_costs: np.ndarray  # (levels, entries), NaN where nothing is ordered
    profits: np.ndarray  # (levels, entries) expected profit of the order
    scenarios: np.ndarray  # (levels, draws) total profit of the orders in joint scenarios

    def orders(self, caution: int = DEFAULT_CAUTION, *, all_items: bool = False) -> pa.Table:
        """The orders at one level of caution. ``all_items`` also lists the items that are not ordered, with quantity 0."""
        i = _level(caution)
        t = pa.table(
            {
                tables.ITEM: self.items,
                tables.DATE: self.dates,
                tables.QUANTITY: self.quantities[i],
                tables.UNIT_COST: pa.array(self.unit_costs[i], from_pandas=True),
                "expected_profit": self.profits[i],
            }
        )
        return t if all_items else t.filter(pa.array(self.quantities[i] > 0))

    def summary(self) -> pa.Table:
        """One row per level of caution: orders, money put down, expected profit, and how the scenarios spread."""
        ordered = self.quantities > 0
        low, high = np.quantile(self.scenarios, [0.05, 0.95], axis=1)
        return pa.table(
            {
                "caution": np.arange(1, LEVELS + 1),
                "orders": ordered.sum(1),
                "outlay": np.nansum(np.where(ordered, self.quantities * np.abs(self.unit_costs), 0.0), 1),
                "expected_profit": self.profits.sum(1),
                "chance_of_loss": (self.scenarios < 0).mean(1),
                "profit_p05": low,
                "profit_p95": high,
            }
        )


class Kintsugi(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="kintsugi",
    repo_url="https://github.com/hyperc-ai/kintsugi-7",
    paper_url="https://github.com/hyperc-ai/kintsugi-7-technical-report",
    tags=["tabular", "decision-making", "in-context-learning"],
):
    """A pretrained model that reads a business's past offers and decides what to order from today's menu.

    >>> model = Kintsugi.from_pretrained("hyperc/kintsugi-7")
    >>> decision = model.decide(history, menu)
    >>> decision.orders(caution=3).to_pandas()

    Nothing is trained or tuned on the business: the same weights read every request.
    """

    def __init__(
        self,
        *,
        networks: int = 2,
        d: int = 192,
        dc: int = 48,
        slots: int = 8,
        heads: int = 6,
        rounds: int = 3,
        latents: int = 24,
        basis: int = 40,
        common: int = 4,
        code: int = 8,
    ):
        super().__init__()
        c = Config(
            d=d, dc=dc, slots=slots, heads=heads, rounds=rounds, latents=latents, basis=basis, common=common, code=code
        )
        self.networks = nn.ModuleList(Network(c) for _ in range(networks))
        self.eval()

    @torch.no_grad()
    def decide(
        self,
        history: Any,
        menu: Any,
        *,
        as_of: float | None = None,
        draws: int = 400,
        seed: int = 0,
        rare: float = RARE,
    ) -> Decision:
        """Read a history and a menu, and return the orders at all nine levels of caution.

        history, menu: tables with one row per order size of an offer. Needed are ``item``, ``date``, ``quantity``, ``unit_cost`` and, in the
            history, ``profit`` (total for that quantity, blank where nobody knows it). Read where present: ``expected_price``, ``taken``,
            ``profit_source``. Every other column is a feature.
        as_of: the day of the decision, in days since 1970 or in the unit of a numeric ``date`` column, where it is later than the menu's date.
        draws: joint scenarios. seed: of all random draws. rare: sizes reported this much more rarely than usual are never ordered; 0 = allow all.

        Menus of several dates are decided one by one, each as if alone. Raises ``NotEnoughHistory`` below 12 known offers.
        """
        if draws < len(self.networks):
            raise ValueError(f"draws must be at least {len(self.networks)}")
        t = tables.Tables(history, menu)
        entries, quantities, costs, profits, totals = [], [], [], [], 0.0
        for day in t.days:
            r = t.rows(day, as_of, seed)
            if not bool(r.task.any()):
                continue  # no size with a valid quantity and cost on this date
            if (s := build(r, Effort(), seed=seed)) is None:
                raise NotEnoughHistory(
                    f"fewer than {MIN_KNOWN} past offers have a known outcome before the menu of {day:g}"
                )
            a = answer(s, list(self.networks), draws=draws, seed=seed, rare=rare)
            pick, mean, row = a.orders(), a.mean().double().cpu(), a.row.cpu()
            on = pick >= 0
            at = row.gather(1, pick.clamp(min=0).T).T
            entries.append(r.meta["order"][row[:, 0]].numpy())
            quantities.append(torch.where(on, r.qty[at.clamp(min=0)], 0.0).numpy())
            costs.append(torch.where(on, r.cost[at.clamp(min=0)], torch.nan).numpy())
            profits.append(torch.where(on, mean.gather(1, pick.clamp(min=0).T).T, 0.0).numpy())
            totals = totals + torch.stack([a.drawn(p).double().sum(1) for p in pick]).numpy()
        if not entries:
            raise ValueError("no row of the menu has a positive quantity and a known unit cost")
        line = pa.array(np.concatenate(entries) - len(t.history))
        return Decision(
            t.menu[tables.ITEM].take(line).combine_chunks(),
            t.menu[tables.DATE].take(line).combine_chunks(),
            np.concatenate(quantities, 1),
            np.concatenate(costs, 1),
            np.concatenate(profits, 1),
            totals,
        )

    def forward(self, history: Any, menu: Any, **options: Any) -> Decision:
        return self.decide(history, menu, **options)
