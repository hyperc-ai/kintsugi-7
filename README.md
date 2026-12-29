# Kintsugi 7

**A pretrained model that reads a business's incomplete, damaged record of past offers and decides what to order from today's menu.**

[Weights](https://huggingface.co/hyperc/kintsugi-7) · [Technical report](https://github.com/hyperc-ai/kintsugi-7-technical-report) · [Previous work](https://github.com/hyperc-ai/p34-technical-report)

A business that buys to sell again sees many offers and takes few. It learns the outcome of an offer only when it takes it, so its record holds results for deals that somebody liked, and gaps for all others. A forecast fitted to such a record believes that every offer is as good as the ones that were taken.

Kintsugi 7 was trained once, on simulated markets only, with records broken in many ways. No customer's records were training data. It reads the record of a new business as it is, and answers with an order for every item on the menu, or with no order. Nothing is trained or tuned on the business.

- **Input:** two tables, a history and a menu, with any further columns you have.
- **Output:** which size of which offer to order, the expected profit, and joint scenarios of the result, at nine levels of caution.
- **Size:** two networks of 4.9 million parameters each, 20 MB. It runs on an ordinary processor.

This work builds on our previous one, the *P34 Technical Report and Results Discussion* ([hyperc-ai/p34-technical-report](https://github.com/hyperc-ai/p34-technical-report)). The problem, the training setting, the tests and the limits of Kintsugi 7 are described in the new paper, the *Kintsugi 7 Technical Report* ([hyperc-ai/kintsugi-7-technical-report](https://github.com/hyperc-ai/kintsugi-7-technical-report)).

## Install

```bash
pip install "kintsugi-7[fast] @ git+https://github.com/hyperc-ai/kintsugi-7"
```

Python 3.11 or later and PyTorch 2.4 or later. The extra `fast` adds compiled loops (Numba) for a processor; the answers are the same without it.

## Use

```python
from kintsugi import Kintsugi

model = Kintsugi.from_pretrained("hyperc/kintsugi-7")  # .to("cuda") if you have one
decision = model.decide(history, menu)  # pandas, Polars, PyArrow, ...

decision.orders(caution=3).to_pandas()  # item, date, quantity, unit_cost, expected_profit
decision.summary().to_pandas()  # orders, outlay, expected profit and spread at all nine levels
```

From the command line, with Parquet or CSV files:

```bash
kintsugi history.parquet menu.parquet --out orders.csv
```

[`examples/quickstart.py`](examples/quickstart.py) runs on a made-up shop.

### The two tables

One row is one order size of one offer. An offer with three possible sizes has three rows.

| Column | History | Menu | Meaning |
| --- | --- | --- | --- |
| `item` | needed | needed | what is offered, as text or number |
| `date` | needed | needed | day of the offer: a date, a timestamp, ISO text, or a number |
| `quantity` | needed | needed | the order size |
| `unit_cost` | needed | needed | cost of one unit |
| `profit` | needed | ignored | total profit of that size, **blank wherever nobody knows it** |
| `expected_price` | optional | optional | price at which the business expects to sell |
| `taken` | optional | – | 1 where the business placed this order |
| `profit_source` | optional | – | where the outcome comes from: `own`, `market` (both observed), `rule` (worked out) or `estimate` |
| anything else | optional | optional | a feature: numbers, text, dates, with gaps |

Three things matter more than any setting:

1. **Keep the offers that were not taken.** They show what the known outcomes were chosen from.
2. **Leave unknown profits blank.** A zero says that the deal broke even.
3. **Only use columns that were known when the offer was made.** A column that gives the result away in the history will be believed on the menu.

The model needs at least 12 past offers with a known outcome and raises `NotEnoughHistory` below that. Sizes that the business hardly ever reports are never ordered (`rare=0` turns this off). Menus of several dates are decided one by one, each as if alone.

### Caution

`caution` goes from 1, the most daring, to 9, the most careful. A more careful level never orders more. Level 3 is the default, and all results below use it.

The same request, seed and machine give the same answer. A graphics card computes in half precision, so a few borderline orders can differ from those of a processor; all results below come from processors.

## Results

### From the technical report

1,980 new simulated markets, of kinds that were not in the training. The score is the true profit as a percentage of the best profit possible in hindsight.

| Approach | Score | Markets with a loss |
| --- | ---: | ---: |
| **Kintsugi 7** | **13.1** | **13.5%** |
| Pipeline A, an earlier HyperC system | 9.1 | 15.0% |
| Boosted trees with a 20% safety margin | 8.8 | 20.2% |
| Pipeline B, an earlier HyperC system | 8.1 | 15.9% |
| Boosted trees | 3.3 | 35.0% |

The report also gives the results by kind of damage and by number of known deals, and says where the model is weak.

### A comparison that you can run

`benchmarks/` holds 200 small markets that this repository generates itself, with two forecasters fitted to the known outcomes of each market: LightGBM and [TabICL v2](https://github.com/soda-inria/tabicl). The rules were written down in [`benchmarks/PROTOCOL.md`](benchmarks/PROTOCOL.md) before any model answered one of these markets.

| Approach | Score | Markets with a loss | `random` | `chosen` | `hidden` | `winners` | `few` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kintsugi 7** | **15.4** | **1.0%** | 20.8 | 14.6 | 20.6 | 14.2 | 6.7 |
| LightGBM | -40.9 | 64.5% | -0.1 | -6.7 | -11.3 | -86.9 | -99.6 |
| LightGBM, 20% margin | -1.9 | 30.5% | 5.1 | 10.4 | 11.0 | 3.6 | -39.9 |
| LightGBM, money of Kintsugi 7 | 5.0 | 27.0% | 8.3 | 6.2 | 9.2 | 7.3 | -5.9 |
| TabICL v2 | -10.2 | 43.5% | 16.1 | 22.8 | 22.7 | -42.9 | -69.6 |
| TabICL v2, 20% margin | 13.7 | 15.5% | 11.1 | 16.3 | 30.4 | 24.8 | -14.0 |
| TabICL v2, money of Kintsugi 7 | 11.5 | 10.0% | 15.2 | 11.3 | 19.6 | 11.1 | 0.5 |

The five columns on the right are kinds of record: outcomes known at `random`; for deals `chosen` because they looked good; for deals picked for a `hidden` quality; with most losses missing (`winners`); and with only 50 known deals (`few`).

- Kintsugi 7 has the highest average and lost money in 1% of the markets. **Its lead over TabICL v2 with a 20% margin is not statistically clear:** 1.7 points, 95% interval -1.5 to 5.1.
- TabICL v2 with the margin was better on `hidden` and `winners`, Kintsugi 7 on `random` and `few`. On `chosen` the two are level.
- With the same money to spend, Kintsugi 7 led TabICL v2 by 3.8 points (2.3 to 5.5) and LightGBM by 10.3 (8.2 to 12.7).
- Kintsugi 7 orders the least. It put down about half as much money as TabICL v2 with the margin, so part of its result is caution.

This is a small test on one market design that we invented. The 20% margin comes from the technical report and was not tuned for any approach.

All intervals, every single market and the package versions are in [`benchmarks/results.json`](benchmarks/results.json). To run it again:

```bash
pip install "kintsugi-7[fast,benchmark] @ git+https://github.com/hyperc-ai/kintsugi-7"
python benchmarks/run.py --jobs 4 --out results.json
```

## Limits

- **All results are on simulated markets.** We have not shown a profit advantage on real business records.
- Results on your own business can be losses, at every level of caution. The scenarios show what the model believes, not a guarantee. This is not financial advice.
- The model cannot see a reason for a choice that left no trace in the record. Where the known deals were picked for a quality that the data do not show, it only broke even in our tests (-0.2), and it lost money (-21.9) where the demand columns were missing too. Our two earlier systems earned money on both. This is its clearest weakness.
- On kinds of market that its training does not cover, a larger model and wider training have not helped so far.
- Decisions about people, such as credit, need a review by a person and the checks that the law asks for. The model was not tested for fairness.
- The training code and the training markets are not part of this release.

## Development

```bash
git clone https://github.com/hyperc-ai/kintsugi-7 && cd kintsugi-7
uv sync --extra fast --extra benchmark
uv run pytest                  # tests that need the weights are skipped if these cannot be reached
uv run ruff check . && uv run ruff format --check .
```

`KINTSUGI_MODEL=/path/to/folder` makes the tests use a local copy of the weights.

## License

Code and weights: [Apache 2.0](LICENSE).

## Citation

```bibtex
@techreport{hyperc2026kintsugi7,
  title       = {Kintsugi 7 Technical Report},
  author      = {{HyperC}},
  institution = {HyperC},
  year        = {2026},
  month       = dec,
  url         = {https://github.com/hyperc-ai/kintsugi-7-technical-report}
}
```
