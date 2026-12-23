# AML Graph Detection

Detecting money-laundering patterns in bank transaction networks with graph machine learning.

Laundering rarely looks suspicious one transaction at a time. It shows up in the *shape* of the money flow: fan-outs, fan-ins, cycles and layered chains across accounts. This project tests how much a graph model adds over strong tabular baselines, and turns the scores into alerts a human investigator can review.

**Status:** data audit ([report](reports/data_audit.md)) and baselines on validation days ([report](reports/baselines_validation.md)) done and frozen (tag `baselines-v1`). A first, plain graph neural network is trained ([report](reports/gnn_plain.md)). It misses the [goal](reports/gnn_goal.md) set before training: on 7-8 September its PR-AUC is 0.386, against 0.551 for LightGBM with graph features. By PR-AUC it beats the tabular LightGBM, which has no graph features, on 7-8 September (fold B: 0.386 against 0.349) but not on 3-4 September (fold A: 0.156 against 0.222). At 500 alerts per day it finds less laundering than the tabular model on both (38.7% against 40.4%, and 22.3% against 31.5%). It was still improving when training stopped, so this is not its final result.

Both models lean on payment facts that look like simulator settings, such as the payment format. Without those facts, and with no payment-format information left, PR-AUC on 7-8 September falls to 0.062 for the plain graph network and to 0.276 for LightGBM with graph features. That last number is an [extra check](reports/baselines_extra_check.md), not a baseline. The frozen baseline report also has a version "without quirks" (0.310), but it still counts payments in the same format, so it is not free of format information.

**Next:** the same network with reverse messages and ego IDs. What each should improve is [written down](reports/gnn_reverse_expectations.md) before training.

The test days have not been scored yet.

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
