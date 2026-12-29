"""A short version of ``benchmarks/run.py``. It checks that the comparison runs and is scored alike for everybody, not who wins: four markets
cannot tell that. The full result is in the README."""

import numpy as np
import pytest

pytestmark = [pytest.mark.weights, pytest.mark.benchmark]


@pytest.fixture(scope="module")
def results(model):
    pytest.importorskip("lightgbm")
    pytest.importorskip("tabicl")
    from kintsugi.model import DEFAULT_CAUTION
    from markets import make
    from run import FORECASTERS

    out = []
    for kind in ("random", "winners"):
        m = make(kind, 6000)
        o = model.decide(m.history, m.menu).orders(DEFAULT_CAUTION)
        wanted = set(zip(o["item"].to_pylist(), o["quantity"].to_pylist(), strict=True))
        share = np.array(
            [float(r in wanted) for r in zip(m.menu["item"].to_pylist(), m.menu["quantity"].to_pylist(), strict=True)]
        )
        out.append((m, share, {n: f(m) for n, f in FORECASTERS.items()}))
    return out


@pytest.mark.parametrize("name", ["LightGBM", "TabICL v2"])
def test_against(results, name):
    from approaches import money, order, score

    for m, ours, forecasts in results:
        f = forecasts[name]
        assert f.shape == m.truth.shape and np.isfinite(f).all()
        budget = float((ours * money(m)).sum())
        equal = order(m, f, -np.inf, budget=budget)
        assert float((equal * money(m)).sum()) <= budget + 1e-6
        for share in (ours, equal, order(m, f), order(m, f, 0.2)):
            assert -100 <= score(m, share) <= 100
            assert (share.reshape(-1, 4) > 0).sum(1).max() <= 1  # one size per offer
