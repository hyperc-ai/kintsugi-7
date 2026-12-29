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

<!-- results -->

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
