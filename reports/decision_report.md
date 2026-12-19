# Cost-sensitive decisions (Phase 4)

> Written before the test set was opened. Final results are in the [evaluation report](evaluation_report.md).

**All costs are simulated** under a hypothetical cost model. They are not PayPal's costs, real losses or real savings. Results are on the validation period (88,581 transactions, 3,042 fraud). No model has been scored on the test set.

## Outcome
- **Primary policy:** flag when the selected model's score is at least **0.00141**.
- At a false-alarm cost of 10, it cuts simulated cost by **67.5% compared with approving everything**, 81.1% compared with flagging everything, and 50.3% compared with the same model at a 0.5 threshold.
- **The trade-off:** it catches 81.9% of fraud, but flags 11.5% of all transactions, and only 24.4% of those flags are fraud. 7,710 legitimate transactions (9.0% of them) are flagged.

## Cost model
| Outcome | Simulated cost |
|---|---|
| Missed fraud (false negative) | The transaction amount |
| False alarm (false positive) | 10 units (5 and 25 in the sensitivity analysis) |
| Correctly passed or correctly caught | 0 |

**What this leaves out:** recovered money, chargeback fees, review costs, and customers lost after a wrong decline. A false alarm costs the same for every customer and amount. Amounts are documented as USD by the data provider.

## How thresholds are chosen
- **Every distinct score is tried,** plus "flag nothing". Transactions with tied scores are always decided together.
- The threshold with the lowest **observed validation cost** wins. If costs are equal, the highest threshold is used, which flags the fewest transactions. Costs are added up in exact thousandths, so rounding can't create or hide a tie.
- **No probability formula is used.** With calibrated probabilities, a threshold could be calculated from the costs directly. These scores are not calibrated, so it would be wrong here.

## Policy comparison (false alarm costs 10)
TP = fraud caught, FP = false alarms, FN = fraud missed, TN = correctly passed. The last three columns show the reduction in total cost against each named baseline; negative means more expensive.

**LightGBM (selected)**

| Policy | Threshold | TP | FP | FN | TN | Precision | Recall | Fraud amount missed | False-alarm cost | Total cost | vs approve all | vs flag all | vs 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Approve all | flags nothing | 0 | 0 | 3,042 | 85,539 | – | 0.0% | 496,908 | 0 | 496,908 | 0.0% | 41.9% | -52.8% |
| Flag all | flags everything | 3,042 | 85,539 | 0 | 0 | 3.4% | 100.0% | 0 | 855,390 | 855,390 | -72.1% | 0.0% | -163.1% |
| Threshold 0.5 | 0.50000 | 1,235 | 161 | 1,807 | 85,378 | 88.5% | 40.6% | 323,539 | 1,610 | 325,149 | 34.6% | 62.0% | 0.0% |
| 80% precision | 0.16345 | 1,538 | 381 | 1,504 | 85,158 | 80.1% | 50.6% | 270,668 | 3,810 | 274,478 | 44.8% | 67.9% | 15.6% |
| 50% precision | 0.01402 | 2,021 | 2,015 | 1,021 | 83,524 | 50.1% | 66.4% | 185,364 | 20,150 | 205,514 | 58.6% | 76.0% | 36.8% |
| **Cost-optimal** | **0.00141** | **2,492** | **7,710** | **550** | **77,829** | **24.4%** | **81.9%** | **84,403** | **77,100** | **161,503** | **67.5%** | **81.1%** | **50.3%** |

**LightGBM without `C`, `D`, `V`**

| Policy | Threshold | TP | FP | FN | TN | Precision | Recall | Fraud amount missed | False-alarm cost | Total cost | vs approve all | vs flag all | vs 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Approve all | flags nothing | 0 | 0 | 3,042 | 85,539 | – | 0.0% | 496,908 | 0 | 496,908 | 0.0% | 41.9% | -34.3% |
| Flag all | flags everything | 3,042 | 85,539 | 0 | 0 | 3.4% | 100.0% | 0 | 855,390 | 855,390 | -72.1% | 0.0% | -131.2% |
| Threshold 0.5 | 0.50000 | 734 | 140 | 2,308 | 85,399 | 84.0% | 24.1% | 368,542 | 1,400 | 369,942 | 25.6% | 56.8% | 0.0% |
| 80% precision | 0.42771 | 819 | 202 | 2,223 | 85,337 | 80.2% | 26.9% | 359,019 | 2,020 | 361,039 | 27.3% | 57.8% | 2.4% |
| 50% precision | 0.11318 | 1,438 | 1,435 | 1,604 | 84,104 | 50.1% | 47.3% | 267,008 | 14,350 | 281,358 | 43.4% | 67.1% | 23.9% |
| **Cost-optimal** | **0.01401** | **2,301** | **10,186** | **741** | **75,353** | **18.4%** | **75.6%** | **113,050** | **101,860** | **214,910** | **56.8%** | **74.9%** | **41.9%** |

**Logistic Regression**

| Policy | Threshold | TP | FP | FN | TN | Precision | Recall | Fraud amount missed | False-alarm cost | Total cost | vs approve all | vs flag all | vs 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Approve all | flags nothing | 0 | 0 | 3,042 | 85,539 | – | 0.0% | 496,908 | 0 | 496,908 | 0.0% | 41.9% | -35.7% |
| Flag all | flags everything | 3,042 | 85,539 | 0 | 0 | 3.4% | 100.0% | 0 | 855,390 | 855,390 | -72.1% | 0.0% | -133.5% |
| Threshold 0.5 | 0.50000 | 994 | 276 | 2,048 | 85,263 | 78.3% | 32.7% | 363,527 | 2,760 | 366,287 | 26.3% | 57.2% | 0.0% |
| 80% precision | 0.55294 | 940 | 235 | 2,102 | 85,304 | 80.0% | 30.9% | 373,971 | 2,350 | 376,321 | 24.3% | 56.0% | -2.7% |
| 50% precision | 0.21618 | 1,382 | 1,382 | 1,660 | 84,157 | 50.0% | 45.4% | 277,924 | 13,820 | 291,744 | 41.3% | 65.9% | 20.4% |
| **Cost-optimal** | **0.05004** | **2,101** | **7,949** | **941** | **77,590** | **20.9%** | **69.1%** | **141,827** | **79,490** | **221,317** | **55.5%** | **74.1%** | **39.6%** |

![Policy costs](figures/12_policy_costs.png)

- **High precision is expensive here.** The 80% precision policy raises only 381 false alarms but misses fraud worth 270,668, so it costs 1.7 times as much as the cost-optimal policy. A missed fraud averages 163 units against 10 for a false alarm.
- **A 0.5 threshold is a poor default.** It leaves 65.1% of the fraud amount undetected.
- **The better model matters, not just the threshold.** With each at its own best threshold, the selected model costs 161,503, against 214,910 for the restricted model and 221,317 for Logistic Regression.

![Cost against threshold](figures/11_cost_vs_threshold.png)

## Sensitivity to the false-alarm cost
| Model | False-alarm cost | Frozen threshold | Transactions flagged | Precision | Recall | Total cost | vs approve all | vs flag all | vs 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| LightGBM (selected) | 5 | 0.00067 | 16.1% | 18.4% | 86.3% | 111,899 | 77.5% | 73.8% | 65.5% |
| LightGBM (selected) | 10 | 0.00141 | 11.5% | 24.4% | 81.9% | 161,503 | 67.5% | 81.1% | 50.3% |
| LightGBM (selected) | 25 | 0.00934 | 5.3% | 44.7% | 69.4% | 228,399 | 54.0% | 89.3% | 30.3% |
| LightGBM without C, D, V | 5 | 0.01175 | 15.8% | 16.9% | 77.6% | 163,182 | 67.2% | 61.8% | 55.8% |
| LightGBM without C, D, V | 10 | 0.01401 | 14.1% | 18.4% | 75.6% | 214,910 | 56.8% | 74.9% | 41.9% |
| LightGBM without C, D, V | 25 | 0.08696 | 3.9% | 45.5% | 51.9% | 284,840 | 42.7% | 86.7% | 23.4% |
| Logistic Regression | 5 | 0.02855 | 18.3% | 14.4% | 76.7% | 164,355 | 66.9% | 61.6% | 55.0% |
| Logistic Regression | 10 | 0.05004 | 11.3% | 20.9% | 69.1% | 221,317 | 55.5% | 74.1% | 39.6% |
| Logistic Regression | 25 | 0.10257 | 6.0% | 33.2% | 58.4% | 290,993 | 41.4% | 86.4% | 21.4% |

As false alarms get more expensive, the best threshold rises and fewer transactions are flagged. The selected model is the cheapest at all three costs. The saving depends heavily on the assumed cost: 77.5% at 5, but 54.0% at 25.

| Policy (selected model) | Total cost at 5 | Total cost at 10 | Total cost at 25 |
|---|---|---|---|
| Approve all | 496,908 | 496,908 | 496,908 |
| Flag all | 427,695 | 855,390 | 2,138,475 |
| Threshold 0.5 | 324,344 | 325,149 | 327,564 |
| 80% precision | 272,573 | 274,478 | 280,193 |
| 50% precision | 195,439 | 205,514 | 235,739 |
| **Cost-optimal for that false-alarm cost** | 111,899 | 161,503 | 228,399 |

Full results for every policy and model at all three costs are in `reports/metrics.json`.

## How stable is the threshold?
**Week by week** (selected model, false alarm costs 10). This is a diagnostic only. It did not change any frozen threshold.

| Week | Cost if all approved | Cost at frozen threshold | Reduction | Precision | Recall | Flagged | That week's best threshold | Extra cost vs that week's best | Reduction using a threshold from the other weeks |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 146,166 | 37,487 | **74.4%** | 25.9% | 89.1% | 11.6% | 0.00141 | 0.0% | 72.7% |
| 2 | 112,582 | 29,797 | **73.5%** | 29.2% | 83.0% | 11.2% | 0.00127 | 0.4% | 72.8% |
| 3 | 108,436 | 41,724 | **61.5%** | 23.2% | 77.9% | 11.2% | 0.00073 | 12.5% | 61.5% |
| 4 | 92,459 | 38,474 | **58.4%** | 21.0% | 75.8% | 11.6% | 0.00181 | 2.4% | 58.4% |
| 5 (partial) | 37,266 | 14,020 | **62.4%** | 20.7% | 81.1% | 12.5% | 0.00453 | 14.6% | 62.4% |

- **The threshold holds up; the model's ranking weakens.** Savings fall from 74.4% in week 1 to 58.4% in week 4. The frozen threshold is within 3% of the best possible cost in weeks 1, 2 and 4, but 12.5% and 14.6% above it in weeks 3 and 5. Overall, a perfect threshold every week would lower cost by only 4.6%.
- **Looking forward in time:** a threshold chosen on weeks 1–2 alone is identical to the frozen one. On weeks 3–5 it costs 1.3% more than the best possible threshold for those weeks.
- **Little optimism from choosing the threshold on the same data:** scoring each week with a threshold from the other weeks gives a 66.8% reduction overall, against 67.5%.
- **The optimum is fairly flat.** Any threshold from 0.00056 to 0.00514 stays within 10% of the lowest cost, although the share of transactions flagged changes from 17.3% to 6.7%.

| Model | Frozen threshold | 95% range when re-chosen on resampled days | Cost reduction vs approve all | 95% interval |
|---|---|---|---|---|
| LightGBM (selected) | 0.00141 | 0.00067 – 0.00221 | 67.5% | 63.0% – 71.8% |
| LightGBM without C, D, V | 0.01401 | 0.01365 – 0.02738 | 56.8% | 50.5% – 62.6% |
| Logistic Regression | 0.05004 | 0.03367 – 0.07042 | 55.5% | 51.0% – 59.7% |

Cost reduction against approve-all by week, each model at its own frozen threshold:

| Week | LightGBM (selected) | LightGBM without C, D, V | Logistic Regression |
|---|---|---|---|
| 1 | 74.4% | 67.8% | 59.9% |
| 2 | 73.5% | 65.1% | 60.3% |
| 3 | 61.5% | 42.8% | 51.2% |
| 4 | 58.4% | 48.0% | 50.7% |
| 5 | 62.4% | 50.7% | 47.8% |

![Weekly thresholds](figures/13_weekly_thresholds.png)

## Training fit and generalization gap
| Model | Training AP | Validation AP | Gap |
|---|---|---|---|
| LightGBM (selected) | 1.000 | 0.656 | 0.344 |
| LightGBM without C, D, V | 0.993 | 0.497 | 0.496 |
| Logistic Regression | 0.607 | 0.492 | 0.115 |

The selected model ranks its training data perfectly (AP 1.000) but reaches 0.656 on validation. Two consequences:
- **Its training scores say nothing about real performance,** so no threshold was set on them.
- **Memorized patterns may fade faster with time,** and scores are squeezed toward 0, which is why the best threshold is so small.

A large gap alone doesn't make it the wrong choice: it still beat the default LightGBM settings and Logistic Regression in every validation week. Logistic Regression's gap is much smaller, but its validation AP is lower.

**The restricted model is kept as a leakage-sensitivity benchmark.** Its training gap is even larger, so overfitting is not specific to the `C`, `D` and `V` features. On the test set, the difference between the two models will show how much results depend on those features. It can't prove or rule out leakage, because leaked information would help on the test set too.

## Frozen for Phase 5
Saved in `reports/frozen_decision.json` with a checksum over the thresholds, cost settings, model file hashes and evaluation code. A test fails if any of them changes.

| Policy | LightGBM (selected) | LightGBM without C, D, V | Logistic Regression |
|---|---|---|---|
| Cost-optimal, false alarm 5 | `0.0006651642494754489` | `0.0117491042172158` | `0.02855289913713932` |
| **Cost-optimal, false alarm 10 (primary)** | `0.0014078632057423432` | `0.014008185679547917` | `0.05004004016518593` |
| Cost-optimal, false alarm 25 | `0.009341454912896906` | `0.08696230828894523` | `0.10257331281900406` |
| 50% precision | `0.014018300591346976` | `0.11317583699173828` | `0.2161773443222046` |
| 80% precision | `0.16345265036497764` | `0.4277101108622698` | `0.5529442429542542` |
| Default | `0.5` | `0.5` | `0.5` |

"Approve all" and "flag all" need no threshold. Content checksum: `89b681451b05246a0ec15ca676102ba4462d586860bc74f8f7c5bce5cc43d82c`.

## Limitations
- **Costs are assumptions.** A false-alarm cost of 10 leads to flagging about 1 in 9 transactions, which may be unacceptable in practice. Flagging for review rather than declining would change the costs.
- **A few large frauds dominate.** The largest 10% of frauds make up 48.3% of the fraud amount, so totals depend heavily on a small number of transactions.
- **The policy ignores the transaction amount.** One score threshold treats a 20-unit and a 2,000-unit transaction alike, although missing the second costs 100 times more. A rule combining score and amount could be cheaper; it was not tested.
- **Expect smaller savings on the test set.** It starts about 31 days after training ends, and savings were already falling by then.
- Validation also guided model choice, so these results are optimistic.
