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

