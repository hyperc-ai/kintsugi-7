---
license: apache-2.0
library_name: kintsugi
pipeline_tag: tabular-regression
tags:
  - tabular
  - decision-making
  - in-context-learning
  - selection-bias
  - pytorch
---

# Kintsugi 7

Kintsugi 7 is a pretrained model for one business decision: which of today's offers to order, and how much of each, when the record of past deals is incomplete and partly wrong. It reads a business's history together with today's menu and returns orders, expected profits and joint scenarios at nine levels of caution. It is not trained or tuned on that business.

- **Code:** [github.com/hyperc-ai/kintsugi-7](https://github.com/hyperc-ai/kintsugi-7)
- **Technical report:** [github.com/hyperc-ai/kintsugi-7-technical-report](https://github.com/hyperc-ai/kintsugi-7-technical-report)
- **Previous work that this model builds on:** the P34 Technical Report and Results Discussion, [github.com/hyperc-ai/p34-technical-report](https://github.com/hyperc-ai/p34-technical-report)

## Use

```bash
pip install "kintsugi-7[fast] @ git+https://github.com/hyperc-ai/kintsugi-7"
```

```python
from kintsugi import Kintsugi

model = Kintsugi.from_pretrained("hyperc/kintsugi-7")
decision = model.decide(history, menu)  # pandas, Polars or PyArrow tables
decision.orders(caution=3).to_pandas()
```

Both tables have one row per order size of an offer, with `item`, `date`, `quantity` and `unit_cost`; the history also has `profit`, blank wherever nobody knows it. Every other column is a feature. The README of the code repository describes all columns.

## Files

`model.safetensors` holds two networks of 4,888,645 parameters each in half precision; the model averages over both. `config.json` holds their sizes.

## Training data

Simulated markets only. No customer's records were training data. The training code and the training markets are not part of this release.

## Results

True profit as a percentage of the best profit possible in hindsight, on 1,980 new simulated markets of kinds that were not in the training:

| Approach | Score | Markets with a loss |
| --- | ---: | ---: |
| **Kintsugi 7** | **13.1** | **13.5%** |
| Pipeline A, an earlier HyperC system | 9.1 | 15.0% |
| Boosted trees with a 20% safety margin | 8.8 | 20.2% |
| Pipeline B, an earlier HyperC system | 8.1 | 15.9% |
| Boosted trees | 3.3 | 35.0% |

On 200 small markets that anybody can generate with the [code repository](https://github.com/hyperc-ai/kintsugi-7/tree/main/benchmarks), against forecasters fitted to the known outcomes of each market:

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

## Limits

- All results are on simulated markets. A profit advantage on real business records has not been shown. This is not financial advice.
- The model cannot see a reason for a choice that left no trace in the record. Where the known deals were picked for a quality that the data do not show, it only broke even in our tests (-0.2), and it lost money (-21.9) where the demand columns were missing too. Our two earlier systems earned money on both. This is its clearest weakness.
- It needs at least 12 past offers with a known outcome.
- Decisions about people, such as credit, need a review by a person and the checks that the law asks for. The model was not tested for fairness.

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
