# Plan for blending LightGBM + graph with the GINE

Written before any blended score was computed. The [goal](gnn_goal.md), the frozen baselines and the published table of 18 runs stay as they are. 9-10 September stays closed.

## The question

LightGBM + graph is clearly better than every network so far. Does the network still know something that LightGBM + graph misses, so that the two together are better than either?

## The blend

- **Models:** the frozen LightGBM + graph, and `reverse_ego` after epoch 15, the epoch already chosen for it.
- **Formula:** `(1 - w) × LightGBM log-odds + w × GINE log-odds`. Both models give log-odds directly, so nothing is rescaled.
- **Seeds:** seed 0 with seed 0, 1 with 1, 2 with 2. That gives three blends per fold.
- **LightGBM scores** come from training the frozen settings again. Their PR-AUC has to match the frozen report, or the work stops.

## Choosing the weight, on fold A only

The GINE weight `w` is 0, 0.1, 0.2, 0.3, 0.4 or 0.5. The one with the best mean PR-AUC on all payments over the three seeds is used, the measure the goal uses for choosing. If two are equal, the smaller one wins. The choice is written to `reports/blend_choice.json` and committed before fold B is opened.

If the choice is 0, the blend is just LightGBM + graph. Then that is the final model, and there is nothing to check on fold B.

## The control

Averaging two models often helps, even if the second one knows nothing new. So LightGBM + graph is also blended with itself: seeds 0 and 1, 1 and 2, and 2 and 0, in equal parts. Equal parts give the most averaging, so this is the harder control to beat.

## The decision, on fold B, once

The blend is used only if it passes all 16 checks. These are the goal's own eight checks for fold B, once against LightGBM + graph and once against the control:

| Metric | Views | Needed |
| --- | --- | --- |
| PR-AUC, recall@500, recall@1000 | all payments, ACH only | clearly better |
| Precision@100 | all payments, ACH only | not clearly worse |

Clearly means what it means in the goal: the gap between the two means is larger than the two seed spreads added together.

**If any check fails, the final model is LightGBM + graph.** No other weight, epoch, network or formula is tried on fold B afterwards.

## Also reported, without deciding anything

- How many laundering cases are caught at 500 alerts per day by LightGBM + graph only, by the GINE only, by both and by neither, on both folds. Also how many of each group the blend catches.
- Recall by pattern at 500 alerts per day.
- Fold A at every weight, and the control on fold A.

## The retrained runs

`reverse_ego` fold A seeds 0 and 1 and fold B seed 0 finished before weights and scores were kept. They are trained again with the same code and settings. A GPU does not repeat a run exactly, so their scores will differ a little from the published ones. They are stored in a separate folder and labelled as retrained, and both PR-AUC values will be shown. They are used whatever they score. The published table does not change.

## Limits known in advance

- **Fold B is not completely fresh.** Both folds were already used to choose the settings and tree count of LightGBM, epoch 15, and `reverse_ego` as the network to blend. Only the weight has not seen fold B. So a pass is encouraging, and the test days are the real proof.
- Three seeds give a rough idea of the spread. The three control blends share models, so their spread is probably too small.
- Both models use the facts that look like simulator settings, so a gain could still come from the simulator.

## Expected

A small gain in PR-AUC. The network finds much less laundering than LightGBM + graph, but it learned from the raw payments instead of hand-made features, so some of its finds should be new. Passing all 16 checks looks unlikely.
