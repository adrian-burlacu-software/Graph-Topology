# Can three learned questions beat nine random ones?

Resume on experiment/conditional-transitions with `python -u online.py --train`. This skips completed checkpoints and scores. An interrupted training job restarts only the unfinished arm and seed. The next step is to run `python online.py`, check all 15 result rows, and commit and push compact JSON results and the final report. Keep model.pt and curve.csv local.

## Paired design

Primary outcome is mean exact recall at 128 random directed updates. Also report the minimum across seeds, 64 updates, and strict five-path success (all 15 answers correct). Reuse the five fixed-nine runs from STABILITY.md, including the same test draws and training seeds 601–605. This is a paired follow-up on known baseline seeds. The script recreates missing nine-question checkpoints. No tuning on new model scores.

All arms share the 9,832-parameter model, the same one-answer stream, 4,000 batches of 256, learning rate 0.006 and 1,000 ordinary warm-up steps. From then on, group hidden memories by matching their detached predicted answers and penalize within-group variance. No simulator state labels or additional answer targets enter training.

* Learned three periodically evaluates 12 possible questions on 512 current memory vectors. Every 100 updates, choose the triple with fewest collisions among the 64 choices with one question per destination. Hold it fixed until the next refresh.
* Random three pays the same calibration cost but uses a random triple at each refresh, drawn from the same pool. Both call the same fitting routine. Only its static choice is used by learned three.
* Nine draws three random triples each step, with possible repeats. It uses no calibration. The schedule and number of questions differ from the three-question arms.

Including the 30 calibration passes, each three-question arm uses 9,360 hypothetical continuations per memory position across training versus 27,000 for nine. That is 65.33% fewer branch evaluations. This does not imply the same reduction in training time. Inference is unchanged.

