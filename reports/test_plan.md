# Plan for the test on 9-10 September

Written before any model scored a payment from 9 or 10 September. The test is run once.

## The final model

**LightGBM + graph**, as frozen in `configs/baselines_frozen.yaml`. It was chosen on the validation days. Nothing seen on the test days can change that, whatever the results are.

## What is scored

| Model | Role | Runs |
| --- | --- | --- |
| LightGBM + graph | **final** | seeds 0, 1, 2 |
| LightGBM, tabular | secondary | seeds 0, 1, 2 |
| Logistic regression | secondary | 1 |
| ACH rule; ACH rule, no conversion; account activity (24h); ACH, then activity | secondary | 1 each |
| GINE with reverse messages and ego marks (`reverse_ego`), epoch 15 | secondary | seeds 0, 1, 2 |
| Blend: 0.8 × LightGBM + graph and 0.2 × GINE, in log-odds | secondary | seeds 0, 1, 2 |

- These are the fold B models, trained on 1-6 September. **Nothing is trained on 7-8 September.**
- GINE seed 0 is the **retrained** run, because the published run kept no weights. The blend with seed 0 uses it too. Both are marked in the results.
- The LightGBM and logistic models were never stored. They are trained again on 1-6 September with the frozen settings, must give the published validation numbers, and are then saved. Their fingerprints (SHA-256) and those of the GINE weights are committed, and the test refuses any other file.

## What the models may see

- History features and messages may use any payment in a strictly earlier minute, at most 48 hours back. For the test days that includes 7-8 September and earlier test payments, as it would in real use.
- **Labels are used only for scoring.** They are set aside as soon as the file is read, and features and scores are made without them.
- Exchange rates still come from 1-2 September.

## Metrics

The same as before: PR-AUC, precision and recall at 100, 500 and 1,000 alerts per day, F1, and recall by laundering pattern at 500 alerts per day. All of them on all payments and on ACH payments only, for both days together and for each day alone. Mean ± standard deviation over the seeds.

**F1 thresholds come from 7-8 September**, one for each model, seed and view. They are written down in the rehearsal, before the test.

## Main questions

Both are answered with PR-AUC on all payments, both days together.

**1. Does LightGBM + graph still beat every single model?** Yes, if the 95% interval of the gap lies above zero for each of the seven other single models. The blend is not a single model.

**2. Does the blend's PR-AUC gain hold?** On 7-8 September it was +0.018 over LightGBM + graph.

| 95% interval of blend minus LightGBM + graph | Answer |
| --- | --- |
| Above zero | the gain holds |
| Contains zero, gap above zero | same direction, but not shown |
| Gap zero or below | the gain does not hold |

Even a clear yes does not change the final model.

## 95% intervals

For the gap between LightGBM + graph and every other model: PR-AUC, recall at 500 per day and precision at 100 per day, on all payments, for both days together and for each day.

**How the payments are resampled.** Payments are not independent: one laundering scheme or one busy account produces many. So whole groups are drawn, not single payments:

- Laundering payments that belong to the same listed scheme form one group.
- Every other payment is grouped with the other such payments of its sender.

Each of 1,000 resamples draws as many groups as there are, with replacement. A group drawn twice counts twice. Both models are measured on the same resample, separately for each seed, and the seeds are averaged. The interval runs from the 2.5th to the 97.5th percentile of the 1,000 gaps. The random seed is fixed.

**What the intervals leave out.** They show how much depends on which accounts and schemes happened to be in these two days. They do not cover other days, training again with other seeds, or links between accounts through their receivers. With two test days, that is a real limit.

## Expected

The data audit already published the number of payments and laundering payments on each day, so these are known. Everything else here is a guess.

| Day | Payments | Laundering | Rate |
| --- | ---: | ---: | ---: |
| Wed 7 and Thu 8 Sep, together | 965,524 | 1,036 | 0.107% |
| Fri 9 Sep | 654,467 | 514 | 0.079% |
| Sat 10 Sep | 208,325 | 442 | 0.212% |

- **Both days, LightGBM + graph:** PR-AUC a little below the 0.551 of 7-8 September, somewhere between 0.48 and 0.58. The validation days helped to choose the model, and by the test days it is three to four days old instead of one to two.
- **Friday 9 September: the harder day.** It has 36% more payments than an average validation day, with about the same amount of laundering. PR-AUC and precision should be lower than on 7-8 September.
- **Saturday 10 September: the easier day.** It has less than half the payments, but 85% of a validation day's laundering. PR-AUC and recall at a fixed number of alerts should be higher than on Friday. This is because there are fewer normal payments to hide in, not because the model is better.
- **Saturday's risk:** its history windows reach back into a busy Friday, so accounts look more active than the day itself suggests. The training days contain just one such step, from Friday 2 to Saturday 3 September. The F1 thresholds come from a Wednesday and a Thursday, so they may fit Saturday badly.
- **Question 1:** yes. The closest single model should be the GINE, 0.056 behind on 7-8 September.
- **Question 2:** a gain in the same direction, between 0.005 and 0.02. Whether the interval stays above zero is uncertain. The blend should again be slightly worse in precision at 100.

## Rehearsal

The same script is first run with 7-8 September as the "test" days, with 9-10 September removed as soon as the file is read. It has to reproduce the published validation numbers:

- LightGBM, logistic regression and the rules: every metric to within 0.000001.
- GINE and blend: every metric to within 0.0005. The published scores came from a GPU and these come from a laptop processor, which rounds differently.

A second check adds 9-10 September to the data and compares every feature value and every GINE input of 1-8 September with the stored ones. It prints only pass or fail.

## Running it once

- The script writes to `reports/test_runs.json` before it scores anything, and refuses to run again after that. Only an explicit `--override "reason"` gets past this, and the reason is logged.
- If it is interrupted, for example by a shutdown, it may go on where it stopped, with the same code. No result is shown before every score is saved, so nothing can have been learned from the unfinished run.
- It refuses to run if the code, settings, plan, models or thresholds differ from the tag `test-plan-v1`.
- The score of every payment by every model and seed is saved, together with the facts needed for scoring. Any later analysis reads those files.

Anything looked at after the test that is not in this plan will be labelled as extra analysis.
