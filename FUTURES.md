# Can predicted consequences replace state labels?

## Primary test

Use the two-stage model with 9,832 parameters, the linked task, and the same three seeds 401–403 as the previous replication. Keep the 4,000 batches of 256 programs, one ordinary queried answer per program, optimizer and learning rate fixed. The previous answer-only and simulator-aligned checkpoints are paired references. The principal comparison is self versus answer-only on five paths to a common memory, followed by a withheld continuation. No checkpoint selection.

After 1,000 answer-only steps, compare two hidden vectors per program: one after its SETs and one after its last operation. Sample three shared hypothetical continuations per batch. For each register, choose a random order of the two remaining addresses, apply action 4 along the first edge, then action 4 or 5 along the second, and query the destination. The initial action 4 ensures that neither held-out pair (4,6) or (6,5) appears, including across the history boundary. Training histories still have at most four operations. The hypothetical branches can reach six.

* **Self** uses the model's own three predicted answers, detached from gradient computation. It groups vectors with identical predictions and adds their within-group variance to the original answer loss. It never requests an extra answer from the environment. The training task still supplies a single ordinary answer. This is self-generated grouping, not unsupervised task learning.
* **Observed** substitutes three actual answers from the environment for each hidden vector. The trainer only sees the grouping. This costs six additional observations per program after warm-up. It checks the effect of replacing guesses with actual outcomes. It is not a matched-label comparison.
* **Earlier references** use either only the ordinary answer or the simulator's full state equality directly. The latter used the penalty from the beginning. All models use identical inference code.

A random sample of three questions can merge different states. A model can also predict the same wrong answer across histories. Report exact correctness separately from agreement. Use fresh test draws shared across every method. Freeze weights before diagnostic access to true state labels.

```powershell
python -m unittest -q
python futures.py
```


## Why three questions failed

Check the questions against all 64 possible values of the registers after training. Of 3,000 question sets, 396 could distinguish only 16 states, 1,757 could distinguish 32, and just 847 distinguished all 64. Even perfect predictions often merge genuinely different memories.

Two exploratory alternatives use the same nine hypothetical branches, split into three triples. The first triple is unchanged. **Nine** groups only if every prediction matches. **Select** chooses the triple with the fewest colliding pairs of histories in the current batch, breaking ties in draw order. Neither requests additional external labels. These add computation during training. Group means for nine answers use pairwise equality instead of allocating bins for every possible response. The updated inference procedure remains the original two-stage model.

```powershell
python futures.py --modes nine select
python future_eval.py --score --modes plain self observed aligned nine select
python future_audit.py
```

All scores use matched fresh samples from the same generator. The principal test uses 4,096 cases, each with a common state reached after zero to four operations. Every one of the three queries must be correct after every path and identical withheld suffix. The arbitrary test randomizes only the prefix edges. The longer random graph tests use 2,048 new cases per length and randomize all edges and actions. They measure complete recall of all three answers. The earlier linked test remains exhaustive.

The audit checks actual groupings after training on 120 new batches of 256 histories and fresh questions. Precision is the fraction of grouped pairs with identical register values. Recall is the fraction of equal-value pairs grouped together. Only this diagnostic and the privileged reference use true state equality. Observed outcomes are simulated separately from the learner. The audit on all 64 states uses perfect answers for the selection rule, so it is an idealized diagnostic.


## Follow-up replication

After inspecting the first nine-question scores, fix the all-nine method and compare it to ordinary answer training on paired seeds 501, 502 and 503, with new path draws and random graph programs. Both arms use only the ordinary query target on the same histories. No full register labels, additional observed futures, or state equality pass to either learner. The nine-question group membership is computed entirely from the learner's predictions. The single-answer labels still come from the task simulator. This is a test of removing privileged grouping supervision.

```powershell
python future_repeat.py --train
python future_audit.py --score
```

Omit --train to read saved summaries. For the reference checkpoints in the earlier experiment, `python reuse_repeat.py --train` recreates seeds 401–403 before scoring. The random graph tests use new samples. The original exhaustive linked test is shared across experiments.


## Results on development seeds 401–403

All scores are percentages. The five-path column includes the sample standard deviation over three training seeds. The same 4,096 sampled cases were used for each model, including the paired reference checkpoints. Every five-path success requires all 15 answers correct. Arbitrary means the same five-path test with unconstrained prefix edges. The longer tests require three correct answers on a single random graph history.

| Training method | Five paths | Arbitrary | 16 links | 64 links | 128 links |
|---|---:|---:|---:|---:|---:|
| Ordinary answer only | 84.26 ± 4.98 | 67.35 | 44.21 | 5.92 | 2.57 |
| Three predicted answers | 79.41 ± 2.94 | 61.08 | 18.99 | 1.61 | 1.42 |
| Three observed answers | 76.91 ± 11.06 | 57.50 | 18.20 | 1.51 | 1.37 |
| Select three of nine predictions | 85.02 ± 3.99 | 71.56 | 33.46 | 2.56 | 1.69 |
| Match all nine predictions | 94.96 ± 5.24 | 89.14 | 77.16 | 38.41 | 20.05 |
| Simulator state alignment | 100.00 ± 0.00 | 99.37 | 97.66 | 89.53 | 79.54 |

The share of hidden-state variance associated with history at the meeting point fell from 8.58% under ordinary training to 2.40% with nine predictions. The privileged reference reached 0.42%. The models used the same number of optimizer steps and parameters. The nine-question method evaluates nine branches for each of two memory snapshots on 3,000 updates. These additional operations run during training only. Neither more predictions nor more data are needed at inference.

### Group quality after training

| Grouping method | Precision | Recall |
|---|---:|---:|
| Three predicted | 45.62% | 82.50% |
| Three observed | 50.58% | 100.00% |
| Selected triple | 65.10% | 87.67% |
| All nine predicted | 96.94% | 92.70% |

The three observed answers never split two truly equal states, but about half of the pairs grouped together differed in their register values. With perfect answers, nine questions distinguished all 64 states on 2,873 of 3,000 draw sets. The selected triple did so on 1,921. The nine questions are sampled with replacement across triples, so some may repeat. These are diagnostics of the observation scheme, not proof that the model discovered a particular internal representation.

The final audit is descriptive. It cannot show that high grouping precision was the sole cause of the improvement. Accurate predictors can themselves make better groups. In particular, even a model assigning identical answers to every history could get perfect agreement, which is why the endpoint demands correct answers.


## Fresh replication results

| Seed | Five paths, ordinary | Five paths, nine | 128 links, ordinary | 128 links, nine |
|---|---:|---:|---:|---:|
| 501 | 80.66% | 81.18% | 1.42% | 1.76% |
| 502 | 89.50% | 99.95% | 6.93% | 79.88% |
| 503 | 92.77% | 94.43% | 6.98% | 8.30% |
| Mean | 87.65% | 91.85% | 5.11% | 29.98% |

The average five-path gain was 4.21 percentage points using unrounded scores. Gains were positive in all three pairs, with most of the average improvement coming from seed 502. The agreement score was 91.99% versus 87.85% under ordinary training. On arbitrary prefixes, strict accuracy rose from 74.46% to 82.59%. The fraction of internal variance associated with history fell from 6.23% to 2.37%. On a new audit sample, nine-prediction grouping reached 92.76% precision and 89.48% recall.

| Complete recall, fresh random graphs | Ordinary | Nine predictions |
|---|---:|---:|
| 4 updates | 92.76 ± 3.46 | 95.69 ± 4.97 |
| 16 updates | 54.64 ± 22.60 | 67.55 ± 32.85 |
| 64 updates | 14.49 ± 10.58 | 37.78 ± 45.95 |
| 128 updates | 5.11 ± 3.20 | 29.98 ± 43.34 |

All entries here are percentages with sample SD over seeds. The high variance at depth 128 makes a general long-chain claim premature. A uniform guess across the 64 possible triples would give 1.56% complete recall. Training averaged 21.90 seconds with nine predictions versus 17.52 seconds without them. No extra inference steps are required.

### Conclusion

The learner can derive useful approximate equivalence classes from its own predictions with one ordinary task answer per program. It still relies on an externally specified family of hypothetical branches, a grouping rule, and a synthetic world with only 64 possible joint values. It has not learned to invent its questions or rules. The experiment removes privileged state-equivalence labels from the self-trained arms. It does not remove all supervision.

The nine-question result merits a larger paired replication. Next test whether waiting for predictions to stabilize before grouping reduces false matches and the frequency of long-chain failures. Keep a fixed training budget and report the worst seed as well as mean performance.

### Reading saved results

No training is required to read the JSON reports. Run the following in the repository.

```powershell
python future_eval.py --modes plain self observed aligned nine select
python future_repeat.py
python future_audit.py
```

For a full rerun, recreate the reference checkpoints first, then run the training and scoring commands above. Run the audit with --score last because it includes the fresh replication checkpoints.


