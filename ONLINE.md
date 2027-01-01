# Can three learned questions beat nine random ones?

Resume on experiment/conditional-transitions with `python -u online.py --train`. This skips completed checkpoints and scores. An interrupted training job restarts only the unfinished arm and seed. Keep model.pt and curve.csv local.

## Paired design

Primary outcome is mean exact recall at 128 random directed updates. Also report the minimum across seeds, 64 updates, and strict five-path success (all 15 answers correct). Reuse the five fixed-nine runs from STABILITY.md, including the same test draws and training seeds 601–605. This is a paired follow-up on known baseline seeds. The script recreates missing nine-question checkpoints. No tuning on new model scores.

All arms share the 9,832-parameter model, the same one-answer stream, 4,000 batches of 256, learning rate 0.006 and 1,000 ordinary warm-up steps. From then on, group hidden memories by matching their detached predicted answers and penalize within-group variance. No simulator state labels or additional answer targets enter training.

* Learned three periodically evaluates 12 possible questions on 512 current memory vectors. Every 100 updates, choose the triple with fewest collisions among the 64 choices with one question per destination. Hold it fixed until the next refresh.
* Random three pays the same calibration cost but uses a random triple at each refresh, drawn from the same pool. Both call the same fitting routine. Only its static choice is used by learned three.
* Nine draws three random triples each step, with possible repeats. It uses no calibration. The schedule and number of questions differ from the three-question arms.

Including the 30 calibration passes, each three-question arm uses 9,360 hypothetical continuations per memory position across training versus 27,000 for nine. That is 65.33% fewer branch evaluations. This does not imply the same reduction in training time. Inference is unchanged.


## Results

**Yes on average.** Three learned questions doubled mean exact recall at 128 links, but left the weakest seed near random guessing. Accuracy requires all three registers correct. Each length has 2,048 shared random directed histories. Five-path accuracy requires all 15 answers correct across five histories ending in the same state and a shared withheld continuation.

| Training | Five paths | 64 links | 128 links | Worst 128 | Mean seconds |
|---|---:|---:|---:|---:|---:|
| Learned three | 95.86 ± 9.25 | 71.84 ± 39.20 | 63.02 ± 36.03 | 1.71 | 21.17 |
| Random three | 77.42 ± 9.59 | 1.81 ± 0.40 | 1.62 ± 0.33 | 1.07 | 25.56 |
| Random nine | 93.43 ± 9.83 | 45.30 ± 33.93 | 31.37 ± 29.55 | 1.71 | 32.96 |

Accuracies are percentages ± sample SD across training seeds. Timings are descriptive because the nine-question controls ran in a different session and laptop load varied.

| Seed | Learned three at 128 | Random three at 128 | Random nine at 128 |
|---|---:|---:|---:|
| 601 | 61.57 | 1.76 | 68.60 |
| 602 | 91.65 | 1.71 | 56.69 |
| 603 | 1.71 | 1.61 | 1.71 |
| 604 | 76.17 | 1.95 | 10.16 |
| 605 | 83.98 | 1.07 | 19.68 |

The selector won three paired comparisons, tied one on accuracy and lost one. Against random three it won all five. Both three-question arms use the same calibration and refresh schedule. The random triple sequence is shared across seeds, so this measures variation over training seeds conditional on that schedule.

## Did it learn useful questions?

Only 18 of 64 triples distinguish every possible joint state under perfect answers. The learner picked such triples on 140 of 150 refreshes (93.33%). The common random schedule did so on 7 of 30 (23.33%). This audit uses the simulator only after training. On 120 fresh batches of short histories, the final learned triples achieved 95.95% grouping precision and 96.71% recall, versus 42.95% and 79.44% for random three. The earlier nine-question audit used new random triples per batch and reached 92.38% and 89.32%.

Seed 603 chose theoretically sufficient triples 28 of 30 times, yet its final prediction-based grouping reached only 79.73% precision and 83.54% recall. This suggests that informative questions alone cannot fix inaccurate predictions. It does not identify a causal failure mechanism. Chance at 128 links is 1.56%.

## Reproduction and decision

```powershell
python -m unittest -q
python -u online.py --train
python online_audit.py --score
python online.py
python online_audit.py
```

The last two commands read saved results without weights. Use a fresh checkout for retraining. Raw outputs live in future_results/{learn3,rand3,nine}-60*.json. Configs, question logs for the three-question arms and audit counts are under futures/{learn3,rand3,nine}/two-60*/. Keep learned three as the lead candidate. Next replicate on fresh training seeds with independent question schedules, keeping the worst-seed result visible.


