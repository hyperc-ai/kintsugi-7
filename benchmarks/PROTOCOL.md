# Protocol of the public comparison

Written on 29 December 2026, before any model answered a market of this benchmark. The markets, the seeds, the score and the approaches below were not changed afterwards.

**Question.** On small simulated markets that anybody can generate, how does Kintsugi 7 compare with gradient boosting and with TabICL v2, each fitted to the known outcomes of the same market?

**Markets.** `markets.py`, five kinds of record, 40 markets each (seeds 0 to 39), 200 in all. The market itself is the same in every kind: 200 items, 60 past menus of 40 offers, one menu of 80 offers to decide, order sizes 1, 4, 16 and 64. Only the way in which outcomes became known differs:

| kind | which outcomes are known |
| --- | --- |
| `random` | those of offers taken at random |
| `chosen` | those of offers that looked good in the recorded columns |
| `hidden` | those of offers picked for a quality that no column shows |
| `winners` | as `chosen`, and most losses are missing from the record |
| `few` | as `chosen`, but only 50 of them |

**Approaches.** Nobody is tuned on these markets.

- Kintsugi 7 at its default caution, 3.
- LightGBM, fitted to profit divided by money put down, clipped to [-3, 3]: 150 trees, learning rate 0.06, 15 leaves. This is the reference of the technical report.
- TabICL v2 (`TabICLRegressor`, default settings), with the same target and the same columns.
- The two forecasters order the size with the highest expected profit, once for every forecast above 0 and once only for forecasts above 20%.
- In addition, both get exactly the money that Kintsugi 7 put down and spend it on their best forecasts. This separates choosing well from ordering the right amount.

**Score.** True profit as a percentage of the best profit possible in hindsight, per market, cut at -100, averaged over the markets of a kind and then over the five kinds. Ordering nothing scores 0. Intervals are 95% bootstrap intervals over markets, 10,000 draws; differences are paired by market.

**Reading.** All of it is reported, whoever wins. It is a small test on one invented market design; the technical report holds the larger tests.
