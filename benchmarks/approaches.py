"""The forecasters that Kintsugi 7 is compared with, and the rule that turns a forecast into orders."""

from __future__ import annotations

import numpy as np

from markets import SIZES, Market

FEATURES = ("quantity", "unit_cost", "expected_price", "demand_estimate", "rating", "rivals", "weight", "views")


def training_data(m: Market) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Columns and return (profit per money put down) of the known outcomes, and the columns of the menu."""
    read = lambda t: np.stack([t[c].to_numpy().astype(float) for c in FEATURES], 1)
    y = m.history["profit"].to_numpy().astype(float)
    known = np.isfinite(y)
    x = read(m.history)[known]
    return x, np.clip(y[known] / (x[:, 0] * x[:, 1]), -3, 3), read(m.menu)


def lightgbm(m: Market) -> np.ndarray:
    """Forecast return of every row of the menu. The settings are those of the reference in the technical report."""
    from lightgbm import LGBMRegressor

    x, y, menu = training_data(m)
    trees = LGBMRegressor(
        n_estimators=150,
        learning_rate=0.06,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_lambda=5.0,
        n_jobs=1,
        verbose=-1,
        random_state=0,
    )
    return trees.fit(x, y).booster_.predict(menu)


def tabicl_v2(m: Market) -> np.ndarray:
    """Forecast return of every row of the menu by TabICL v2 with its default settings."""
    from tabicl import TabICLRegressor

    x, y, menu = training_data(m)
    model = TabICLRegressor(checkpoint_version="tabicl-regressor-v2-20260212.ckpt", device="cpu", random_state=0)
    return np.asarray(model.fit(x, y).predict(menu), dtype=float)


def money(m: Market) -> np.ndarray:
    return m.menu["quantity"].to_numpy() * m.menu["unit_cost"].to_numpy()


def order(m: Market, forecast: np.ndarray, margin: float = 0.0, budget: float | None = None) -> np.ndarray:
    """Rows of the menu to order: of every offer the size with the highest expected profit among the forecasts above ``margin``. With a
    ``budget`` the offers are taken by forecast return until the money is spent; the last one is taken in part (see ``score``)."""
    gain = np.where(forecast > margin, forecast * money(m), -np.inf).reshape(-1, len(SIZES))
    size = gain.argmax(1)
    share = np.zeros(len(forecast))
    row = np.arange(len(size)) * len(SIZES) + size
    row = row[np.isfinite(gain.max(1))]
    if budget is None:
        share[row] = 1.0
        return share
    left = budget
    for i in row[np.argsort(-forecast[row], kind="stable")]:
        share[i] = min(1.0, left / money(m)[i])
        left -= share[i] * money(m)[i]
        if left <= 1e-9:
            break
    return share


def score(m: Market, share: np.ndarray) -> float:
    """True profit as a percentage of the best possible one, cut at -100. ``share`` is the part of every row that is ordered."""
    return max(100 * float((share * m.truth).sum()) / max(m.best(), 1e-9), -100.0)
