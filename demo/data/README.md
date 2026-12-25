# Sample data for the investigator demo

**All of it is synthetic.** A simulator made the accounts, banks and payments. No real people or money are involved.

**Source:** IBM *Transactions for Anti Money Laundering* (AMLworld), `HI-Small` files, by Erik Altman and others, from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml). Paper: Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023, [arXiv:2306.16424](https://arxiv.org/abs/2306.16424).

**Licence:** the files in this folder are published under the Community Data License Agreement - Sharing - Version 1.0, the same licence as the source. The full text is in [LICENSE-CDLA-Sharing-1.0.txt](LICENSE-CDLA-Sharing-1.0.txt), and also at [cdla.dev/sharing-1-0](https://cdla.dev/sharing-1-0/).

**These files were changed. They are not the original data:**

- Only a small selection of payments is included, chosen by [this rule](../../reports/case_rule.md).
- Payments are grouped into cases and numbered. Columns are renamed, and bank and account are joined into one name.
- Added: amounts in US dollars at the exchange rates of 1-2 September 2022, the model's daily rank, the reasons for its score, graphs, and summaries written by a language model.

| File | Contents |
| --- | --- |
| `cases.json` | 20 cases flagged for review, 8 examples of missed laundering, and the true totals |
| `summaries.json` | One checked summary per case, with any rejected drafts |
| `labels.json` | Which of the payments shown are labelled laundering in the simulated data |
| `ranking.json` | Whether each of the 668 cases, in rank order, holds labelled laundering |
| `graphs/` | One money-flow graph per case |

`python -m src.cases.build` makes the cases and graphs again. It needs the full dataset and the saved test scores, which are not in this repo. `python -m src.cases.labels` does the same for the labels.

The [demo site](../../docs) is built from these files with `python -m src.cases.site`, which needs nothing else.
