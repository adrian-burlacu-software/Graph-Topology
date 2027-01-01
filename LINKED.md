# Can an updated register control the next operation?

Example: B starts at 1, A at 2 and C at 1. If B is odd, toggle the low bit of A. Then, if A is odd, toggle the high bit of C. The correct result is B=1, A=3, C=3. With B initially 0, the result becomes B=0, A=2, C=1. The second test must use the updated A.

## Protocol

Reuse the three models and one-hot input width from delayed recall. The fields now mean source address, destination address and action. Codes 0–3 set the destination to that value. Code 4 toggles the destination low bit if the source low bit is set. Code 5 does the same for high bits. Code 6 toggles the destination high bit if the source low bit is set. Code 7 queries the destination. Source is a constant zero for SET and query. The models see categorical inputs, never the bit tests or intermediate states.

Independently randomize three initial values, assignment of B/A/C roles to physical addresses, order of SETs, and final query. Edges cycle B→A→C→B. At training time choose a first operation uniformly and later operations uniformly among successors other than (4,6) and (6,5). Those two ordered pairs transmit the effect of B through A to C. Both constituent actions occur in training. Each query follows the entire program. Recurrent models have no access to the future query. The transformer can read all positions simultaneously.

Train fresh weights with single-query cross-entropy, AdamW, clipping at 1, batch size 256, 4,000 updates and seeds 301–303. Use 0.006 for all three models, inherited from the preceding delayed-recall selection. Cycle uniformly from zero to the current maximum link count, raising that maximum every 500 steps from zero to four. Same streams for all architectures. No new hyperparameter search.

Primary metric is exact recall of all three answers on the two withheld pairs. Enumerate 64 starting states × 6 write orders × 6 assignments × 2 pairs = 4,608 histories. Ask all three questions for each. Compare the seven allowed pairs separately. The held-out space is exhaustive for this two-link grammar. Varying seeds changes training, not the test population.

```powershell
python -m unittest -q
python linked_run.py
```


## Paired diagnostic

Run `python linked_eval.py --score` to score checkpoints or `python linked_eval.py` to read the saved summaries. For every held-out history locate its exact sibling with B's initial low bit toggled. Exactly 2,304 unordered pairs exist. Both answers for C must be right (paired_C), or both complete sets of three answers must be right (paired_all). Each pair appears twice in the average, with equal weight. On these pairs A and C must both change, along with B itself. Flipping only the high bit of B instead should preserve both A and C. control_C measures prediction agreement, independent of correctness.

When B is odd the first operation changes the bit tested by the second. Using stale A will always give the wrong C on this active half. An otherwise perfect stale-A solver gets 50% complete, 83.33% per query and 0% paired_C. This is a more useful reference than random guessing. Correct outputs alone cannot prove a particular internal algorithm.

The flow subset of familiar pairs contains (4,4) and (5,5), which also propagate one bit through both links. For longer tests sample 4,096 independent programs per depth with all three actions equally likely. The graph still follows the same three-address cycle.

