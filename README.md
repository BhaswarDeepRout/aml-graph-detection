<picture>
  <source media="(max-width: 600px) and (prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-narrow-dark.svg">
  <source media="(max-width: 600px)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-narrow-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-dark.svg">
  <img src="https://raw.githubusercontent.com/BhaswarDeepRout/BhaswarDeepRout/main/assets/readme-aml-graph-detection-light.svg" width="100%" alt="AML Graph Detection: Finds money laundering by the shape of the money flow, testing graph neural networks against strong gradient-boosted baselines.">
</picture>

[![Tests](https://github.com/BhaswarDeepRout/aml-graph-detection/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/BhaswarDeepRout/aml-graph-detection/actions/workflows/tests.yml)

**[Try the live demo](https://bhaswardeeprout.github.io/aml-graph-detection/)**: look at payments a model flagged, decide, and see whether you were right.

[![A case in the demo: three accounts, five numbered payments in amber on blue, and the buttons Escalate and Dismiss](reports/figures/demo.png)](https://bhaswardeeprout.github.io/aml-graph-detection/)

- **0.257 to 0.470 PR-AUC** by adding graph features, meaning who paid whom, to gradient-boosted trees.
- **98.2% precision at 100 alerts a day:** almost all of its top alerts are labelled laundering.
- **Tested once,** on two days no model had scored before, by a [plan written beforehand](reports/test_plan.md).

**Limits:** the data is synthetic and the test covers two days; the lead over a graph neural network (0.447) is not clear, a blend of both scored higher (0.505), and at 500 alerts a day the model still misses more than half of the laundering.

## What this is

Detecting money-laundering patterns in bank transaction networks with graph machine learning.

Laundering rarely looks suspicious one transaction at a time. It shows up in the *shape* of the money flow: fan-outs, fan-ins, cycles and layered chains across accounts. This project tests how much a graph model adds over strong tabular baselines, and turns the scores into alerts a human investigator can review.

PR-AUC says how well a model puts laundering ahead of normal payments: 1 is perfect, and a random order would score about 0.001 here.

**Status:** the data audit ([report](reports/data_audit.md)), the baselines ([report](reports/baselines_validation.md)), the graph neural networks ([report](reports/gnn_reverse.md)), the one-time test ([report](reports/test_results.md)) and the [investigator demo](https://bhaswardeeprout.github.io/aml-graph-detection/) are done. The final model is LightGBM with graph features, chosen on the validation days. No network met the [goal](reports/gnn_goal.md) set before training.

## What the test showed

The test followed a [plan](reports/test_plan.md) written before any model scored these days, and was run once. The final model could not change, whatever it showed.

- **The final model did worse than expected.** The plan guessed 0.48 to 0.58. Most of the drop comes from Friday.
- **Graph features still help a lot,** but the lead over the network is no longer clear: the interval includes zero.
- **The blend was the best model in the test.** It had failed the rule on the validation days, so it is not the final model.
- **What is found depends on the pattern.** At 500 alerts per day the final model finds 90% of scatter-gather payments but 52% of bipartite ones. Of the laundering outside any listed pattern, which is 39% of the total, it finds almost nothing.
- *Extra analysis, not in the plan:* Friday's larger number of normal payments explains only a [small part](reports/test_extra.md) of its drop, and the F1 thresholds from 7-8 September fit Friday worse than Saturday.

Two days are little evidence, and the intervals do not cover other days. Every expectation in the plan, including the wrong ones, is [compared with the results](reports/test_vs_plan.md).

**[All results in detail](reports/results_in_detail.md):** every table, the 95% intervals, and what the validation days showed about the networks, the blend and the simulator settings.

## Investigator demo

The [demo](https://bhaswardeeprout.github.io/aml-graph-detection/) is a static site, stored in [`docs`](docs). It shows 20 cases flagged for review and 8 examples of laundering the model missed. A [rule](reports/case_rule.md) written beforehand picked them. Each case has a money-flow graph, the reasons for its score from SHAP values, its payments, and a summary by a language model that a program checked against the case. Visitors choose to escalate or dismiss a case before they see the simulator's labels.

Of the model's 668 cases on the test days, the top 46 all contain labelled laundering, and 511 contain none. All of the data is synthetic.

```bash
python -m src.cases.site                    # rebuilds docs/ from demo/data
python -m src.cases.preview --browser PATH  # remakes the preview image, with Chrome or Edge
python -m http.server 8765 --directory docs # then open http://localhost:8765
```

The sample data in [`demo/data`](demo/data) has its own licence and a list of what was changed.

## Tests

`pip install -r requirements-gnn.txt`, then `pytest` and `ruff check .`. They need no dataset: the tests make up their own small payments, and those of the demo site also read the sample in `demo/data`. GitHub runs both on every push.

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

## Licences

The code is under the [MIT licence](LICENSE). **Two parts are not:**

- The sample data in [`demo/data`](demo/data), and the same data in the pages and pictures in [`docs`](docs), stay under [CDLA-Sharing-1.0](demo/data/LICENSE-CDLA-Sharing-1.0.txt), like the dataset they come from.
- The Archivo font in [`docs/fonts`](docs/fonts) is under the [SIL Open Font License](docs/fonts/OFL.txt).

[LICENSES.md](LICENSES.md) lists every part.
