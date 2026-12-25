<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-dark.svg">
  <img src="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-light.svg" width="100%" alt="AML Graph Detection: Finds money laundering by the shape of the money flow, testing graph neural networks against strong gradient-boosted baselines.">
</picture>

Detecting money-laundering patterns in bank transaction networks with graph machine learning.

Laundering rarely looks suspicious one transaction at a time. It shows up in the *shape* of the money flow: fan-outs, fan-ins, cycles and layered chains across accounts. This project tests how much a graph model adds over strong tabular baselines, and turns the scores into alerts a human investigator can review.

**Status:** the data audit ([report](reports/data_audit.md)), the baselines ([report](reports/baselines_validation.md)), the graph neural networks ([report](reports/gnn_reverse.md)) and the one-time test ([report](reports/test_results.md)) are done. The final model is LightGBM with graph features, chosen on the validation days. No network met the [goal](reports/gnn_goal.md) set before training. The [investigator demo](#investigator-demo) is built, but not online yet.

| PR-AUC, all payments (3 seeds) | Validation, 3-4 September (fold A) | Validation, 7-8 September (fold B) | **Test, 9-10 September** |
|---|---:|---:|---:|
| LightGBM, no graph features | 0.222 ± 0.006 | 0.349 ± 0.002 | 0.257 ± 0.005 |
| LightGBM + graph features | **0.375 ± 0.002** | **0.551 ± 0.002** | **0.470 ± 0.001** |
| Plain graph network | 0.161 ± 0.012 | 0.414 ± 0.005 | not in the test |
| + reverse messages | 0.263 ± 0.006 | 0.470 ± 0.011 | not in the test |
| + reverse messages and ego marks | 0.255 ± 0.002 | 0.489 ± 0.010 | 0.447 ± 0.015 (a) |
| Blend of the last network and LightGBM + graph features | 0.388 ± 0.006 (b) | 0.568 ± 0.007 (a) | 0.505 ± 0.001 (a) |

Bold is the final model. All test scores come from the models trained on 1-6 September. (a) One of the three network runs is a retrained copy, because the published run kept no weights. (b) The blend's weight was chosen on this fold.

### The test on 9-10 September

The test followed a [plan](reports/test_plan.md) written before any model scored these days, and was run once. The final model could not change, whatever it showed.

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

- **The final model did worse than expected.** The plan guessed 0.48 to 0.58. Most of the drop comes from Friday.
- **Graph features still help a lot,** but the lead over the network is no longer clear: the interval includes zero.
- **The blend was the best model in the test.** It had failed the rule on the validation days, so it is not the final model.
- **What is found depends on the pattern.** At 500 alerts per day the final model finds 90% of scatter-gather payments but 52% of bipartite ones. Of the laundering outside any listed pattern, which is 39% of the total, it finds almost nothing.
- *Extra analysis, not in the plan:* Friday's larger number of normal payments explains only a [small part](reports/test_extra.md) of its drop, and the F1 thresholds from 7-8 September fit Friday worse than Saturday.

Two days are little evidence, and the intervals do not cover other days. Every expectation in the plan, including the wrong ones, is [compared with the results](reports/test_vs_plan.md).

### What the validation days showed

Reverse messages let an account see the payments it sent, not only those it received. They are a clear gain on both folds. Ego marks, which show the network the scored payment's own two accounts, make no clear difference. By PR-AUC, the plain network beats the tabular LightGBM, which has no graph features, on fold B but not on fold A. With reverse messages it does so on both. An [earlier version](reports/gnn_plain.md) of the plain network trained for 15 epochs instead of 30.

**The ± values for the networks are too small.** They cover different seeds, but the same seed does not repeat on a GPU either. Three runs of the last network were [trained twice](reports/gnn_repeat_runs.md) with identical settings, and PR-AUC moved by +0.028, -0.012 and +0.015: a repeat-run spread of about ±0.014, from only three pairs. The gain from reverse messages is several times larger than that, and so is the lead of LightGBM with graph features on 7-8 September. LightGBM itself repeats exactly.

LightGBM and that earlier plain network lean on payment facts that look like simulator settings, such as the payment format. Without those facts, and with no payment-format information left, PR-AUC on 7-8 September falls to 0.062 for the network and to 0.276 for LightGBM with graph features. That last number is an [extra check](reports/baselines_extra_check.md), not a baseline. The frozen baseline report also has a version "without quirks" (0.310), but it still counts payments in the same format, so it is not free of format information.

**Blending does not change the choice.** The last network and LightGBM with graph features were also [blended](reports/blend.md), by a [plan](reports/blend_plan.md) written beforehand. With the weight chosen on fold A, PR-AUC on fold B rises from 0.551 to 0.568, more than averaging two LightGBM models gives (0.553). But the blend fails 4 of 8 checks against LightGBM with graph features: recall at 1,000 alerts per day is not clearly better, and precision at 100 drops from 99.5% to 98.0%. So the final model stays LightGBM with graph features.

What each step should improve was [written down](reports/gnn_reverse_expectations.md) before training, and the report tests it.

## Investigator demo

A static site in [`docs`](docs) shows 20 cases flagged for review and 8 examples of laundering the model missed. A [rule](reports/case_rule.md) written beforehand picked them. Each case has a money-flow graph, the reasons for its score from SHAP values, its payments, and a summary by a language model that a program checked against the case. Visitors choose to escalate or dismiss a case before they see the simulator's labels.

Of the model's 668 cases on the test days, the top 46 all contain labelled laundering, and 511 contain none. All of the data is synthetic.

```bash
python -m src.cases.site                    # rebuilds docs/ from demo/data
python -m src.cases.preview --browser PATH  # remakes the preview image, with Chrome or Edge
python -m http.server 8765 --directory docs # then open http://localhost:8765
```

The sample data in [`demo/data`](demo/data) has its own licence and a list of what was changed.

## Plan

1. Data audit and leakage checks
2. Baselines: flag every ACH payment, activity-ranking heuristic, then gradient-boosted trees
3. Edge-classification graph neural network on the directed transaction multigraph
4. Evaluation by precision-recall and alert budget, not accuracy
5. Investigator view: flagged subgraph, explanation and case summary

## Data

IBM *Transactions for Anti Money Laundering* (AMLworld), `HI-Small` split, from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml).

The data is **synthetic**: it was produced by a simulator, and no real people or accounts are involved. It is not stored in this repo. To fetch it:

```bash
pip install -r requirements.txt
python scripts/download_data.py
python -m src.data.audit           # rebuilds reports/data_audit.md
python -m src.features.make        # builds features for the training and validation days
python -m src.baselines.tune       # slow: tries every setting on both time folds
python -m src.baselines.validate   # rebuilds reports/baselines_validation.md
```

The graph neural network needs `requirements-gnn.txt` and an NVIDIA GPU for full training. Two notebooks run it on a free Kaggle GPU: [the plain model](notebooks/kaggle_plain_gine.ipynb), and [the one with reverse messages and ego IDs](notebooks/kaggle_reverse_gine.ipynb). After `kaggle auth login`, `python scripts/kaggle_run.py reverse timing` starts a private one-epoch run that estimates the total time, and `python scripts/kaggle_run.py reverse 1` starts the full job. If one session is not enough, `2` continues it. Use `plain` instead of `reverse` for the plain model. On a laptop, this checks that the code works, on a small sample:

```bash
pip install -r requirements-gnn.txt
python -m src.gnn.make
python -m src.gnn.train --smoke                       # the plain model
python -m src.gnn.train --smoke --config gnn_reverse  # with reverse messages and ego IDs
```

The test was run with `python -m src.final.score --test`, which refuses to run a second time. It saved every score, so `python -m src.final.results --test` rebuilds the results without scoring again. The scores themselves are not stored in this repo.

| File | Contents |
|---|---|
| `data/raw/HI-Small_Trans.csv` | About 5 million transactions with a laundering label |
| `data/raw/HI-Small_Patterns.txt` | Laundering transactions grouped by pattern type |

**Known artefact:** the dataset's primary period is 1-10 September 2022. The file also holds 1,108 later transactions, dated 11-18 September, and 655 of them (59.1%) are laundering, against 0.09% in the main period. Keeping them would let a model score well just by reading the date, so they are excluded from training and evaluation. See the [data audit](reports/data_audit.md).

## Reference

Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023 Datasets and Benchmarks. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)

The dataset is released under the Community Data License Agreement - Sharing - Version 1.0.
