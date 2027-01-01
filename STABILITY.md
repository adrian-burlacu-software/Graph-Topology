# Delayed grouping on long chains

Starting point: 03ca16d on experiment/conditional-transitions. Continue or resume with `python -u stability.py --train`. This skips existing checkpoints and completed evaluations. If interrupted inside training a run, the current seed and arm restart. Run `python stability.py` for compact saved results and `python -m unittest -q` for tests.

Five fresh seeds (601–605), same two-stage model, same one-answer labels, paired histories, AdamW at 0.006, 4,000 batches of 256. No access to true state groupings in training. Ordinary training has no grouping loss. Fixed nine starts at step 1,001. Delayed nine starts at step 2,001 at 0.002 weight and reaches 1 at step 2,500. Both use the same question bank on shared steps. Delaying reduces branch evaluations by one third. This compares schedules under a fixed optimizer and example budget, with different compute.

Primary test: mean and minimum exact recall over 2,048 new random directed histories of 128 links, requiring all three answers. Also check 64 links and strict five-path accuracy. Use the same frozen-model nine-question audit for every arm on 120 new batches. Precision is the fraction of grouped pairs actually equivalent. Recall is the fraction of truly equivalent pairs grouped. Only this offline audit sees equality labels. All seeds share test samples. Report sample SD across training seeds. An improvement in mean alone with a worse minimum does not establish reliability.


## Follow-up question selection

Earlier three-prediction grouping reached only 45.62% precision, while nine predictions reached 96.94%. The fresh fixed-nine models also reached over 93% grouping precision in the first two seeds. Test whether a learned three-question policy can reduce ambiguity. This is a separate offline grouping test on the five fixed-nine checkpoints, without updating their weights. It cannot change their long-chain scores.

All policies use the same 12 candidates (two address orders and two allowed continuations per destination) and must ask exactly one question per destination. They receive the same 4,096 calibration histories and shared cache of 12 model predictions per history. No state labels or rewards from the simulator enter fitting.

* Random draws one triple per batch, in the same way as the original three-question method.
* Static learns the triple with fewest predicted collisions over all 64 possible triples.
* Adaptive learns a decision tree. At each node it picks the remaining question that most evenly partitions the model's predicted answers. Later choices can depend on previous predictions.

All use the same execution code, with three branch evaluations and three table lookups per new history. Offline fitting costs differ. Random ignores the cache, static searches triples and adaptive fits 21 decisions. Score grouping precision, recall and F1 on 120 new batches with 256 histories each. Only the evaluator sees state labels. Restrict conclusions to grouping performance. Run `python choose.py --score` after training, or `python choose.py` for saved results.


## Decision

Delaying grouping did not resolve long-chain failures. Keep fixed nine as the comparison baseline. The delayed schedule improved mean five-path accuracy from 93.43% to 95.37% and improved its minimum from 76.59% to 86.69%. But 128-link mean recall fell by 3.08 points and its sample SD increased. Both grouping schedules had a near-chance run (chance is 1.56%). Five paired seeds are too few to establish a reliable small advantage.

| Training | 64 links mean ± SD | Worst | 128 links mean ± SD | Worst | Group precision | Group recall |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 17.25 ± 8.00 | 5.76 | 6.04 ± 2.16 | 2.69 | 91.95 | 83.67 |
| Fixed nine | 45.30 ± 33.93 | 2.34 | 31.37 ± 29.55 | 1.71 | 92.38 | 89.32 |
| Delayed nine | 43.52 ± 31.73 | 7.23 | 28.29 ± 34.52 | 2.00 | 92.65 | 91.33 |

All values are percentages. Worst was seed 603 throughout these recall columns. The grouping audit uses short 1–4 link histories and therefore does not measure error accumulation over 128 links.

| Seed | Ordinary 128 | Fixed 128 | Delayed 128 |
|---|---:|---:|---:|
| 601 | 5.57 | 68.60 | 14.06 |
| 602 | 8.40 | 56.69 | 88.82 |
| 603 | 2.69 | 1.71 | 2.00 |
| 604 | 6.25 | 10.16 | 20.46 |
| 605 | 7.28 | 19.68 | 16.11 |

### Offline grouping results

| Policy | Mean precision | Mean recall | Mean F1 | Worst F1 |
|---|---:|---:|---:|---:|
| Random triple | 52.84 | 93.81 | 67.59 | 59.75 |
| Learned fixed triple | 94.58 | 95.01 | 94.80 | 83.54 |
| Adaptive tree | 94.20 | 94.55 | 94.38 | 83.73 |

The fixed triple gained 27.21 F1 points over random selection. The tree did not show a clear advantage. These averages compare three questions per history. The nine-question audit above uses different samples and is not a matched three-question baseline.

### Reproduction and next milestone

Run the following from the repository. The training command skips completed runs. For a full rerun use a fresh checkout. To inspect tracked results alone use the last two commands.

```powershell
python -m unittest -q
python -u stability.py --train
python choose.py --score
python stability.py
python choose.py
```

Per-seed exact scores are in future_results/{plain,nine,ramp}-60*.json. Configs and pair counts are under futures/{plain,nine,ramp}/two-60*/. Policies and raw test counts are in future_results/selection.json. Checkpoints and curves remain local.

Next test the learned fixed triple inside training. Refit periodically using only predictions from the current training stream. Give a random-triple control the same calibration and three-question budget. Keep fixed nine as a higher-compute reference. Evaluate on new paired seeds with 128-link minimum and mean as primary outcomes. No end-to-end benefit from selection has yet been established.

