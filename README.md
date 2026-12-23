# AML Graph Detection

Detecting money-laundering patterns in bank transaction networks with graph machine learning.

Laundering rarely looks suspicious one transaction at a time. It shows up in the *shape* of the money flow: fan-outs, fan-ins, cycles and layered chains across accounts. This project tests how much a graph model adds over strong tabular baselines, and turns the scores into alerts a human investigator can review.

**Status:** early setup. No results yet.

## Plan

1. Data audit and leakage checks
2. Baselines: activity-ranking heuristic, then gradient-boosted trees
3. Edge-classification graph neural network on the directed transaction multigraph
4. Evaluation by precision-recall and alert budget, not accuracy
5. Investigator view: flagged subgraph, explanation and case summary

## Data

IBM *Transactions for Anti Money Laundering* (AMLworld), `HI-Small` split, from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml).

The data is **synthetic**: it was produced by a simulator, and no real people or accounts are involved. It is not stored in this repo. To fetch it:

```bash
pip install -r requirements.txt
python scripts/download_data.py
```

| File | Contents |
|---|---|
| `data/raw/HI-Small_Trans.csv` | About 5 million transactions with a laundering label |
| `data/raw/HI-Small_Patterns.txt` | Laundering transactions grouped by pattern type |

**Known artefact:** the dataset's primary period is 1-10 September 2022. The dataset page notes that later transactions are laundering only, so keeping them makes the task artificially easy. They must be excluded from training and evaluation.

## Reference

Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023 Datasets and Benchmarks. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)

The dataset is released under the Community Data License Agreement - Sharing - Version 1.0.
