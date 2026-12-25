# All results in detail

Moved here from the [README](../README.md), to keep that short. The numbers come from the reports linked below, which scripts in this repo generate.

## Every model, on validation and test days

| PR-AUC, all payments (3 seeds) | Validation, 3-4 September (fold A) | Validation, 7-8 September (fold B) | **Test, 9-10 September** |
|---|---:|---:|---:|
| LightGBM, no graph features | 0.222 ± 0.006 | 0.349 ± 0.002 | 0.257 ± 0.005 |
| LightGBM + graph features | **0.375 ± 0.002** | **0.551 ± 0.002** | **0.470 ± 0.001** |
| Plain graph network | 0.161 ± 0.012 | 0.414 ± 0.005 | not in the test |
| + reverse messages | 0.263 ± 0.006 | 0.470 ± 0.011 | not in the test |
| + reverse messages and ego marks | 0.255 ± 0.002 | 0.489 ± 0.010 | 0.447 ± 0.015 (a) |
| Blend of the last network and LightGBM + graph features | 0.388 ± 0.006 (b) | 0.568 ± 0.007 (a) | 0.505 ± 0.001 (a) |

Bold is the final model. All test scores come from the models trained on 1-6 September. (a) One of the three network runs is a retrained copy, because the published run kept no weights. (b) The blend's weight was chosen on this fold.

## The test on 9-10 September

The test followed a [plan](test_plan.md) written before any model scored these days, and was run once. The final model could not change, whatever it showed.

| LightGBM + graph features | Validation, 7-8 September | Test, both days | Friday 9 September | Saturday 10 September |
|---|---:|---:|---:|---:|
| PR-AUC, all payments | 0.551 | 0.470 | 0.388 | 0.578 |
| PR-AUC, ACH payments only | 0.639 | 0.537 | 0.475 | 0.614 |
| Precision at 100 alerts per day | 99.5% | 98.2% | 96.3% | 100.0% |
| Precision at 500 alerts per day | 54.6% | 45.3% | 40.5% | 50.1% |
| Recall at 500 alerts per day | 52.7% | 47.4% | 39.4% | 56.7% |

| Gap in PR-AUC, all payments | Validation, 7-8 September | Test, both days (95% interval) |
|---|---:|---:|
| LightGBM + graph over the network | +0.056 | +0.023 (-0.003 to +0.048) |
| LightGBM + graph over LightGBM without graph features | +0.202 | +0.213 (+0.172 to +0.253) |
| Blend over LightGBM + graph | +0.018 | +0.034 (+0.026 to +0.044) |

The network's validation gap includes the retrained run (0.494 on 7-8 September), so it is smaller than the first table suggests, which shows the published runs (0.489).

What the test showed is in the [README](../README.md#what-the-test-showed), the full tables are in [test_results.md](test_results.md), and every expectation in the plan is compared with the results in [test_vs_plan.md](test_vs_plan.md).

Two days are little evidence, and the intervals do not cover other days. Every expectation in the plan, including the wrong ones, is [compared with the results](test_vs_plan.md).

## What the validation days showed

Reverse messages let an account see the payments it sent, not only those it received. They are a clear gain on both folds. Ego marks, which show the network the scored payment's own two accounts, make no clear difference. By PR-AUC, the plain network beats the tabular LightGBM, which has no graph features, on fold B but not on fold A. With reverse messages it does so on both. An [earlier version](gnn_plain.md) of the plain network trained for 15 epochs instead of 30.

**The ± values for the networks are too small.** They cover different seeds, but the same seed does not repeat on a GPU either. Three runs of the last network were [trained twice](gnn_repeat_runs.md) with identical settings, and PR-AUC moved by +0.028, -0.012 and +0.015: a repeat-run spread of about ±0.014, from only three pairs. The gain from reverse messages is several times larger than that, and so is the lead of LightGBM with graph features on 7-8 September. LightGBM itself repeats exactly.

LightGBM and that earlier plain network lean on payment facts that look like simulator settings, such as the payment format. Without those facts, and with no payment-format information left, PR-AUC on 7-8 September falls to 0.062 for the network and to 0.276 for LightGBM with graph features. That last number is an [extra check](baselines_extra_check.md), not a baseline. The frozen baseline report also has a version "without quirks" (0.310), but it still counts payments in the same format, so it is not free of format information.

**Blending does not change the choice.** The last network and LightGBM with graph features were also [blended](blend.md), by a [plan](blend_plan.md) written beforehand. With the weight chosen on fold A, PR-AUC on fold B rises from 0.551 to 0.568, more than averaging two LightGBM models gives (0.553). But the blend fails 4 of 8 checks against LightGBM with graph features: recall at 1,000 alerts per day is not clearly better, and precision at 100 drops from 99.5% to 98.0%. So the final model stays LightGBM with graph features.

What each step should improve was [written down](gnn_reverse_expectations.md) before training, and the report tests it.
