# The test against the plan

Written after the test, by hand. The numbers come from [test_results.md](test_results.md), [test_rehearsal.md](test_rehearsal.md) (7-8 September) and, where marked, [test_extra.md](test_extra.md). The expectations are quoted from the [plan](test_plan.md), which was written before any model scored 9-10 September.

**The run.** The test ran once, from the tagged code and without an override. It was paused at 11:33 on 25 December, when 15 of the 17 score files were saved, because the laptop had to be shut down. It went on at 15:15 as the same run. No result was worked out before all 17 files were saved. The final model stays LightGBM + graph, as fixed beforehand.

## Expectations, one by one

"Range" and "gap" mean PR-AUC on all payments.

| The plan expected | What happened | |
| --- | --- | --- |
| LightGBM + graph a little below 0.551, between 0.48 and 0.58 | 0.470 ± 0.001, below the range | **wrong** |
| Friday is harder: lower PR-AUC and precision than on 7-8 September | PR-AUC 0.388 against 0.551; precision at 500 40.5% against 54.6%; precision at 100 96.3% against 99.5% | right |
| Saturday is easier: higher PR-AUC and recall than on Friday | PR-AUC 0.578 against 0.388; recall at 500 56.7% against 39.4% | right |
| Saturday is easier because there are fewer normal payments, not because the model is better | *Extra analysis:* with the same share of laundering, Saturday falls to 0.526 and Friday rises to 0.413. That removes 0.077 of the 0.190 between them, not all of it | **partly wrong** |
| The F1 thresholds may fit Saturday badly | *Extra analysis:* they fit Friday worse. LightGBM + graph loses 0.062 of F1 to the best threshold on Friday and 0.028 on Saturday | **wrong day** |
| Saturday's history windows reach into a busy Friday, which may hurt | No sign of a large effect, but nothing here measures it separately | open |
| Question 1: LightGBM + graph beats every single model | Clearly ahead of six of the seven. Against the GINE: +0.023 (-0.003 to +0.048), so not shown | **wrong** |
| The closest single model is the GINE | It is. The gap shrank from 0.056 to 0.023 | right |
| Question 2: the blend gains between 0.005 and 0.02, perhaps not clearly | +0.034 (+0.026 to +0.044): the gain holds, and is larger than expected | right direction, **wrong size** |
| The blend is slightly worse in precision at 100 | 99.5% against 98.2%: +0.013 (-0.002 to +0.043). Better on Friday, no clear difference on Saturday | **wrong** |

The plan made no guesses for ACH payments only, recall by pattern, or recall at 500 for both days. Those results are compared with 7-8 September below.

## Test next to validation

All payments, mean ± standard deviation over the seeds. The GINE and the blend include the retrained seed 0 in both columns.

| PR-AUC | 7-8 Sep | 9-10 Sep | Change | Fri 9 Sep | Sat 10 Sep |
| --- | ---: | ---: | ---: | ---: | ---: |
| LightGBM + graph (final) | 0.551 ± 0.002 | 0.470 ± 0.001 | -0.081 | 0.388 ± 0.002 | 0.578 ± 0.002 |
| Blend | 0.568 ± 0.007 | 0.505 ± 0.001 | -0.064 | 0.427 ± 0.001 | 0.601 ± 0.002 |
| GINE (reverse + ego) | 0.494 ± 0.013 | 0.447 ± 0.015 | -0.048 | 0.377 ± 0.009 | 0.535 ± 0.021 |
| LightGBM, tabular | 0.349 ± 0.002 | 0.257 ± 0.005 | -0.092 | 0.178 ± 0.006 | 0.411 ± 0.003 |

ACH payments only: LightGBM + graph fell from 0.639 to 0.537, the blend from 0.660 to 0.577 and the GINE from 0.575 to 0.511.

| Recall at 500 per day, LightGBM + graph | 7-8 Sep | 9-10 Sep | Cases in the test |
| --- | ---: | ---: | ---: |
| scatter-gather | 93.3% | 90.3% | 110 |
| fan-out | 88.5% | 88.2% | 65 |
| fan-in | 91.7% | 87.7% | 57 |
| gather-scatter | 93.8% | 86.4% | 127 |
| cycle | 73.2% | 64.2% | 55 |
| random | 62.3% | 61.2% | 43 |
| stack | 68.2% | 56.3% | 84 |
| bipartite | 69.4% | 51.5% | 44 |
| no listed pattern, ACH | 4.7% | 2.1% | 250 |
| no listed pattern, other formats | 0.0% | 0.0% | 121 |

## What this means

- **The final model lost about 15% of its PR-AUC.** Friday is the main reason. Its larger number of normal payments explains only a small part (*extra analysis:* 0.388 becomes 0.413 with the same share of laundering), so the model also separated Friday's payments less well. The test cannot say whether that is Friday itself or the age of the model.
- **LightGBM + graph is ahead of the GINE, but that lead is not shown beyond doubt.** On Friday the two are level (+0.011, -0.022 to +0.045). On Saturday LightGBM + graph is clearly ahead (+0.043, +0.013 to +0.073). The retrained GINE seed 0 is the best of its three seeds, as it was on 7-8 September.
- **The blend was the best model on these two days.** It was not chosen, because it failed the rule set on the validation days, and the plan does not let the test change that. It is the first thing to try on new data.
- **Laundering outside the listed patterns is still missed:** 371 of the 956 cases, of which the final model finds almost none at 500 alerts per day. Without them, no model can find more than 61% of the laundering.
- **Two days are little evidence.** The intervals cover which accounts and schemes were in these days, not other days.
