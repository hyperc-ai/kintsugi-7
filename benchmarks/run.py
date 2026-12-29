"""Kintsugi 7 against LightGBM and TabICL v2 on the markets of ``markets.py``. The rules are in PROTOCOL.md.

python benchmarks/run.py --model hyperc/kintsugi-7 --jobs 4 --out benchmarks/results.json
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from importlib.metadata import version
from pathlib import Path

import numpy as np

from approaches import lightgbm, money, order, score, tabicl_v2
from markets import KINDS, Market, make

FORECASTERS = {"LightGBM": lightgbm, "TabICL v2": tabicl_v2}
MARGIN = 0.2


@cache
def kintsugi(model: str):
    import torch

    from kintsugi import Kintsugi

    torch.set_num_threads(1)
    return Kintsugi.from_pretrained(model)


def kintsugi_orders(m: Market, model: str) -> np.ndarray:
    orders = kintsugi(model).decide(m.history, m.menu).orders()
    wanted = set(zip(orders["item"].to_pylist(), orders["quantity"].to_pylist(), strict=True))
    rows = zip(m.menu["item"].to_pylist(), m.menu["quantity"].to_pylist(), strict=True)
    return np.array([float(r in wanted) for r in rows])


def one(job: tuple[str, int], model: str) -> dict:
    m = make(*job)
    start = time.perf_counter()
    ours = kintsugi_orders(m, model)
    seconds = {"Kintsugi 7": time.perf_counter() - start}
    spent = float((ours * money(m)).sum())
    scores, outlay = {"Kintsugi 7": score(m, ours)}, {"Kintsugi 7": spent}
    for name, forecast in FORECASTERS.items():
        start = time.perf_counter()
        f = forecast(m)
        seconds[name] = time.perf_counter() - start
        rules = {
            "": order(m, f),
            ", 20% margin": order(m, f, MARGIN),
            ", money of Kintsugi 7": order(m, f, -np.inf, budget=spent),
        }
        for rule, share in rules.items():
            scores[name + rule], outlay[name + rule] = score(m, share), float((share * money(m)).sum())
    return dict(kind=m.kind, seed=m.seed, best=m.best(), scores=scores, outlay=outlay, seconds=seconds)


def summarize(rows: list[dict], draws: int = 10_000) -> dict:
    names = list(rows[0]["scores"])
    table = {
        k: np.array([[r["scores"][n] for n in names] for r in rows if r["kind"] == k])
        for k in dict.fromkeys(r["kind"] for r in rows)
    }
    g = np.random.default_rng(0)
    boot = np.mean(
        [t[g.integers(len(t), size=(draws, len(t)))].mean(1) for t in table.values()], axis=0
    )  # (draws, approaches)
    middle = np.mean([t.mean(0) for t in table.values()], axis=0)
    span = lambda v: [round(float(x), 1) for x in np.quantile(v, [0.025, 0.975])]
    out = {}
    for j, n in enumerate(names):
        out[n] = dict(
            score=round(float(middle[j]), 1),
            interval=span(boot[:, j]),
            markets_with_a_loss=round(100 * float(np.mean([(t[:, j] < 0).mean() for t in table.values()])), 1),
            by_kind={k: round(float(t[:, j].mean()), 1) for k, t in table.items()},
        )
        if j:
            out[n]["lead_of_kintsugi_7"] = dict(
                points=round(float(middle[0] - middle[j]), 1), interval=span(boot[:, 0] - boot[:, j])
            )
    return out


def markdown(summary: dict) -> str:
    kinds = list(next(iter(summary.values()))["by_kind"])
    lines = [
        "| Approach | Score | 95% interval | Markets with a loss | Lead of Kintsugi 7 | "
        + " | ".join(f"`{k}`" for k in kinds)
        + " |",
        "| --- |" + " ---: |" * (4 + len(kinds)),
    ]
    for n, s in summary.items():
        lead = (
            ""
            if "lead_of_kintsugi_7" not in s
            else "{points} [{interval[0]}, {interval[1]}]".format(**s["lead_of_kintsugi_7"])
        )
        lines.append(
            f"| {n} | {s['score']} | [{s['interval'][0]}, {s['interval'][1]}] | {s['markets_with_a_loss']}% | {lead} | "
            + " | ".join(str(s["by_kind"][k]) for k in kinds)
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="hyperc/kintsugi-7", help="Hugging Face repository or local folder")
    p.add_argument("--markets", type=int, default=40, help="markets of every kind; the published results use 40")
    p.add_argument("--first", type=int, default=0, help="first seed")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    jobs = [(k, s) for s in range(a.first, a.first + a.markets) for k in KINDS]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(partial(one, model=a.model), jobs))
    summary = summarize(rows)
    if a.out:
        versions = {n: version(n) for n in ("kintsugi-7", "lightgbm", "tabicl", "torch", "numpy")}
        a.out.write_text(json.dumps(dict(versions=versions, summary=summary, markets=rows), indent=1))
    print(markdown(summary))


if __name__ == "__main__":
    main()
