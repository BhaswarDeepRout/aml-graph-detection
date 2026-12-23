# What reverse messages and ego IDs should improve

Written before any of these models was trained. The goal in [gnn_goal.md](gnn_goal.md), its metrics, the folds and the 48-hour limit stay the same. 9-10 September stays closed.

## The three models

All three train for 30 epochs with the same learning-rate decay (cosine, from 0.001 down to almost 0), on 2 folds with 3 seeds. Each one adds a single thing to the one before.

| Model | What an account can see |
| --- | --- |
| `raw` | Payments it received. The plain GINE again, trained for longer. |
| `reverse` | Also payments it sent, with separate weights for money received and money sent. |
| `reverse_ego` | Also a yes/no mark on any neighbour that is the scored payment's own sender or receiver. |

`raw` is the control. Without it, a gain from longer training could be mistaken for a gain from reverse messages.

## Expectations

**1. `raw`, longer training: a small gain, mostly on fold A.** In the 15-epoch runs, fold A was still creeping up and fold B was nearly flat from about epoch 9. The decay should also make the last epochs less noisy. Longer training cannot show the model what an account sent, so it should stay well below LightGBM + graph on both folds.

**2. `reverse`: higher recall on fan-out, then scatter-gather, gather-scatter, stack and bipartite.** All of them involve accounts that pay several others. `raw` cannot see that a sender is paying many accounts, and fan-out is where it is furthest behind LightGBM + graph (55.2% against 88.5%). Fan-in should change least, because received payments were already visible. In the paper, reverse messages took GIN from 35.9 to 95.3 F1 on synthetic fan-outs and changed fan-in very little.

**3. `reverse_ego`: the largest gain in overall PR-AUC.** With the mark, the model can see whether this sender has already paid this receiver. That is `pair_count`, the most important feature of LightGBM + graph. The mark also shows money coming back to where it started, so short cycles could improve. But there are only 66 cycle cases, and recall there is already 71.2%, so a real gain may be too small to prove.

**Against the goal: closer, but probably still a miss.** No model here can count *different* accounts, only payments. Ten payments to one account and one payment each to ten accounts look alike, apart from marked neighbours. That needs port numbers, which are not part of this step.

## What would prove these wrong

- `raw` gains as much as `reverse` does over the 15-epoch runs: then the gain is training length, not reverse messages.
- `reverse` improves fan-in as much as fan-out: then it is not working for the reason given here.
- `reverse_ego` does not beat `reverse`: then the mark is not being used to recognise repeat payments.

## How the steps are compared

- `reverse` against `raw`, and `reverse_ego` against `reverse`. A difference counts as clear by the rules already in the goal: larger than the two seed spreads added together, and for a single pattern larger than about two standard errors for its number of cases.
- Each model is also checked against the goal exactly as written.
- One training length per model for both folds, by mean validation PR-AUC on all payments, as before.
- The best epoch of every run is reported again. With this decay the model hardly changes in the last epochs, so a best epoch of 29 or 30 is weaker evidence of "still improving" than it was at a constant rate. The gain from epoch 25 to 30 is therefore reported next to it.

## Limits known in advance

- **A gain from ego marks may partly be a simulator quirk.** In the training days, 1.50% of first ACH payments to a receiver are laundering, against 0.06% of repeats. Real repeat payments may not be that safe.
- These models all use the quirk features. How much they depend on them is not measured in this job.
- The same validation days are used for every choice, so validation scores are slightly optimistic. The test days settle it once, at the end.

## Sources

Reverse messages and ego IDs follow Egressy et al., *Provably Powerful Graph Neural Networks for Directed Multigraphs* ([arXiv:2306.11586](https://arxiv.org/abs/2306.11586)), and IBM's [Multi-GNN](https://github.com/IBM/Multi-GNN) code. The implementation here is new, with two differences. Only payments from strictly earlier minutes can be seen. And only the scored payment's own two accounts are marked, while Multi-GNN marks the accounts of every payment in the batch, so payments scored together could affect each other.
