# Whether to spend more GPU time after session 1

Written while session 1 was still waiting to start, so before any of its scores existed. This rule only decides whether to spend more GPU time. **It is not a result.**

- **Continue** with sessions 2 and 3 if, on fold B, `reverse` beats `raw` and `reverse_ego` is at least as good as `reverse`, both by PR-AUC.
- **Otherwise stop** and investigate first.
- **Either way**, the final report uses all the seeds that were run, not just the good ones.

Details the rule leaves open, fixed here so they cannot be chosen after seeing the scores:

- Seed 0 decides, because it is the only seed session 1 is planned to finish for every model on both folds.
- PR-AUC is on all payments, as in [the goal](gnn_goal.md) for choosing the training length.
- Each model is read at one epoch for both folds, the one with the best mean PR-AUC on all payments over the folds.
- The comparison is on the plain numbers, with no margin. One seed cannot show whether a small gap is real.

Session 2 does not start on this rule alone. It also waits for the project owner's go-ahead.
