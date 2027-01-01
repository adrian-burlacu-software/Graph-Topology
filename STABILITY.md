# Delayed grouping on long chains

Starting point: 03ca16d on experiment/conditional-transitions. Continue or resume with `python -u stability.py --train`. This skips existing checkpoints and completed evaluations. If interrupted inside training a run, the current seed and arm restart. Run `python stability.py` for compact saved results and `python -m unittest -q` for tests.

Five fresh seeds (601–605), same two-stage model, same one-answer labels, paired histories, AdamW at 0.006, 4,000 batches of 256. No access to true state groupings in training. Ordinary training has no grouping loss. Fixed nine starts at step 1,001. Delayed nine starts at step 2,001 at 0.002 weight and reaches 1 at step 2,500. Both use the same question bank on shared steps. Delaying reduces branch evaluations by one third. This compares schedules under a fixed optimizer and example budget, with different compute.

Primary test: mean and minimum exact recall over 2,048 new random directed histories of 128 links, requiring all three answers. Also check 64 links and strict five-path accuracy. Use the same frozen-model nine-question audit for every arm on 120 new batches. Precision is the fraction of grouped pairs actually equivalent. Recall is the fraction of truly equivalent pairs grouped. Only this offline audit sees equality labels. All seeds share test samples. Report sample SD across training seeds. An improvement in mean alone with a worse minimum does not establish reliability.

