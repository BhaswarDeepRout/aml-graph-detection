# How the demo's cases are chosen

Written before any alert or payment of 9-10 September was looked at as a case. What was known by then: the [test results](test_results.md), which hold totals, recall by pattern and gaps between models, but no single payment. The rule and the code were tried out on 7-8 September only. There, 1,000 alerts formed 599 cases, 391 of them without any labelled laundering, and the largest had 27 alerts.

Settings are in `configs/cases.yaml`, the code in `src/cases`. Once the cases are built, **none is swapped, dropped or added because of how it looks.** If the rule turns out to be unhelpful, the page says so.

## Alerts

- The final model, LightGBM + graph, with the scores saved by the one test. Nothing is trained, tuned or scored again. The features are rebuilt only to explain the scores, and the explanation must add up to the saved score of every payment used.
- Seed 0, the first of the three frozen runs. Averaging the three would be a new model that was never tested.
- The 500 highest scores of each day, 1,000 alerts in total: the same budget as recall by pattern in the test.

## Cases

Two alerts belong to the same case if they share an account, directly or through other alerts, over both days. A case is ranked by its highest alert score.

## The 20 cases shown

| Group | Cases | How | Uses labels? |
| --- | ---: | --- | --- |
| Top | 8 | the 8 highest-ranked cases | no |
| Random | 6 | drawn from all other cases, random seed 0 | no |
| False alarms | 6 | the highest-ranked cases left without any labelled laundering | **yes** |

- The third group makes sure that false alarms are shown, and shows the ones the model was most sure of. Because of it, **the share of false alarms among the 20 is not the model's error rate.** The demo states the true counts over all cases next to it.
- Every case page says which group it comes from.

## The page of missed laundering

Laundering that is not among the 1,000 alerts. The page gives the number missed for each pattern, and 8 examples, drawn at random with seed 0:

- 4 laundering schemes with a listed pattern. Payments are drawn, so a scheme with more missed payments is more likely to be picked.
- 2 ACH payments without a listed pattern.
- 2 payments in other formats without a listed pattern. The model finds almost none of these.

## What a case shows

- The flagged payments, and up to 40 other payments of the same accounts, from 48 hours before the first flagged payment to the last one. Payments between the case's own accounts come first, then the most recent. The number left out is stated.
- A money-flow graph of these payments.
- The 5 facts that raised the score most and the 2 that lowered it most, from SHAP values averaged over the case's flagged payments. For missed payments: the 5 facts that cost the most compared with the average alert. Facts that look like simulator settings, such as the payment format, are marked.
- The label from the simulator, kept apart from everything above.

## Summaries

- A language model writes one short summary per case, once. It gets the flagged payments and the reasons, in random order of cases, and neither the label nor the group.
- `src/cases/check.py` rejects a summary if any account, bank, amount, date, time or count in it is not in the case, if a "from A to B" is not a payment in the case, if it uses an accusing word, or if it does not say "flagged for review".
- A rejected draft is written again, at most 3 times in all. If all fail, the case has no summary and the page says so. Rejected drafts are kept on record. Nobody edits a summary by hand.
- The check cannot tell whether a true number stands in a wrong sentence.

## Wording and licence

- Cases are "flagged for review". The demo never calls a person or an account guilty, and every page says that the data is synthetic.
- The dataset is under the Community Data License Agreement - Sharing - Version 1.0. The sample in `demo/data` is published under the same agreement, with its full text, credit to the source, and a notice of what was changed.
