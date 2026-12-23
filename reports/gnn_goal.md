# Goal for the graph neural network

Written before any GNN was trained. The numbers come from `reports/baselines_validation.json`, git tag `baselines-v1`.

## What it has to beat

LightGBM + graph, on validation days only (mean ± spread over 3 seeds):

| Fold | View | PR-AUC | Recall@500 | Recall@1000 | Precision@100 | PR-AUC without quirks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A: train 1-2, validate 3-4 Sep | all payments | 0.375 ± 0.002 | 0.401 ± 0.003 | 0.476 ± 0.006 | 0.892 ± 0.008 | 0.151 ± 0.002 |
| A: train 1-2, validate 3-4 Sep | ACH only | 0.412 ± 0.003 | 0.441 ± 0.004 | 0.524 ± 0.007 | 0.892 ± 0.008 | 0.172 ± 0.003 |
| B: train 1-6, validate 7-8 Sep | all payments | 0.551 ± 0.002 | 0.527 ± 0.006 | 0.602 ± 0.005 | 0.995 ± 0.000 | 0.310 ± 0.003 |
| B: train 1-6, validate 7-8 Sep | ACH only | 0.639 ± 0.002 | 0.613 ± 0.007 | 0.701 ± 0.006 | 0.995 ± 0.000 | 0.369 ± 0.004 |

**Goal 1.** Higher PR-AUC, recall@500 and recall@1000, on both folds and in both views, by more than the seed spread. That means the gap between the two means is larger than the two spreads added together. Precision@100 is already close to its limit on fold B, so there it only has to hold.

**Goal 2.** Higher recall at 500 alerts per day on each of the four patterns LightGBM + graph finds least often, on fold B:

| Pattern | Cases | LightGBM + graph |
| --- | ---: | ---: |
| stack | 150 | 68.2% |
| cycle | 66 | 73.2% |
| bipartite | 49 | 69.4% |
| random | 38 | 62.3% |
| All four together | 303 | 68.8% |

These groups are small. A gain on one pattern counts as clear only if it is larger than about two standard errors for its number of cases. The four together are the steadier check.

**Also reported, with no target:** PR-AUC without the quirk features (`payment_format`, both currencies, `is_conversion`, `is_self_transfer`, `is_same_bank`, `hour`), to see how much depends on the simulator.

## Rules

- Messages come only from payments in strictly earlier minutes than the payment being scored, and at most 48 hours earlier, the same limit as the baselines.
- Inputs are the raw payment facts and how long ago each earlier payment was. No hand-made window features, no account or bank IDs, no dates, no labels or pattern tags.
- At least 3 seeds. Training length is chosen as the baselines' tree count was: one value for both folds, by mean validation PR-AUC on all payments.
- 9-10 September is not scored until every model is final.

## What to expect from the first step

The first model is a plain GINE. Messages follow the money, from sender to receiver, so each account sees what it received but **not what it sent**. It cannot see that a sender is paying many accounts, or that it has paid this receiver before, and those were among the strongest baseline features. It is therefore expected to miss the goal. Its job is to show what each later step (reverse messages, port numbers, ego IDs) adds.
