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

