<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-dark.svg">
  <img src="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-light.svg" width="100%" alt="AML Graph Detection: Finds money laundering by the shape of the money flow, testing graph neural networks against strong gradient-boosted baselines.">
</picture>

Detecting money-laundering patterns in bank transaction networks with graph machine learning.

Laundering rarely looks suspicious one transaction at a time. It shows up in the *shape* of the money flow: fan-outs, fan-ins, cycles and layered chains across accounts. This project tests how much a graph model adds over strong tabular baselines, and turns the scores into alerts a human investigator can review.

**Status:** data audit ([report](reports/data_audit.md)) and baselines on validation days ([report](reports/baselines_validation.md)) done and frozen (tag `baselines-v1`). Three graph neural networks are trained and compared on the validation days ([report](reports/gnn_reverse.md)). None of them meets the [goal](reports/gnn_goal.md) set before training: LightGBM with graph features is still the best model.

| Validation PR-AUC, all payments (3 seeds) | 3-4 September (fold A) | 7-8 September (fold B) |
|---|---:|---:|
| LightGBM, no graph features | 0.222 ± 0.006 | 0.349 ± 0.002 |
| LightGBM + graph features | **0.375 ± 0.002** | **0.551 ± 0.002** |
| Plain graph network | 0.161 ± 0.012 | 0.414 ± 0.005 |
| + reverse messages | 0.263 ± 0.006 | 0.470 ± 0.011 |
| + reverse messages and ego marks | 0.255 ± 0.002 | 0.489 ± 0.010 |

Reverse messages let an account see the payments it sent, not only those it received. They are a clear gain on both folds. Ego marks, which show the network the scored payment's own two accounts, make no clear difference. By PR-AUC, the plain network beats the tabular LightGBM, which has no graph features, on fold B but not on fold A. With reverse messages it does so on both. An [earlier version](reports/gnn_plain.md) of the plain network trained for 15 epochs instead of 30.

**The ± values for the networks are too small.** They cover different seeds, but the same seed does not repeat on a GPU either. Three runs of the last network were [trained twice](reports/gnn_repeat_runs.md) with identical settings, and PR-AUC moved by +0.028, -0.012 and +0.015: a repeat-run spread of about ±0.014, from only three pairs. The gain from reverse messages is several times larger than that, and so is the lead of LightGBM with graph features. LightGBM itself repeats exactly.

LightGBM and that earlier plain network lean on payment facts that look like simulator settings, such as the payment format. Without those facts, and with no payment-format information left, PR-AUC on 7-8 September falls to 0.062 for the network and to 0.276 for LightGBM with graph features. That last number is an [extra check](reports/baselines_extra_check.md), not a baseline. The frozen baseline report also has a version "without quirks" (0.310), but it still counts payments in the same format, so it is not free of format information.

**Blending does not change the choice.** The last network and LightGBM with graph features were also [blended](reports/blend.md), by a [plan](reports/blend_plan.md) written beforehand. With the weight chosen on fold A, PR-AUC on fold B rises from 0.551 to 0.568, more than averaging two LightGBM models gives (0.553). But the blend fails 4 of 8 checks against LightGBM with graph features: recall at 1,000 alerts per day is not clearly better, and precision at 100 drops from 99.5% to 98.0%. So the final model stays LightGBM with graph features.

What each step should improve was [written down](reports/gnn_reverse_expectations.md) before training, and the report tests it.

The test days, 9-10 September, have not been scored yet. They will be scored once, by a [plan](reports/test_plan.md) written beforehand. Nothing seen there can change the final model.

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

| File | Contents |
|---|---|
| `data/raw/HI-Small_Trans.csv` | About 5 million transactions with a laundering label |
| `data/raw/HI-Small_Patterns.txt` | Laundering transactions grouped by pattern type |

**Known artefact:** the dataset's primary period is 1-10 September 2022. The file also holds 1,108 later transactions, dated 11-18 September, and 655 of them (59.1%) are laundering, against 0.09% in the main period. Keeping them would let a model score well just by reading the date, so they are excluded from training and evaluation. See the [data audit](reports/data_audit.md).

## Reference

Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023 Datasets and Benchmarks. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)

The dataset is released under the Community Data License Agreement - Sharing - Version 1.0.
