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


## Results

Percent correct, mean ± sample standard deviation over three training seeds. Complete means every register answer is correct on the same history.

| Test | Signed tanh | GRU | Transformer |
|---|---:|---:|---:|
| Single operation, complete | 98.46 ± 1.72 | 99.69 ± 0.09 | 99.78 ± 0.38 |
| Familiar pairs, complete | 93.93 ± 3.95 | 99.40 ± 0.43 | 92.65 ± 0.18 |
| Familiar pairs that propagate a bit, complete | 87.89 ± 6.40 | 99.21 ± 0.54 | 74.54 ± 0.25 |
| **Withheld pairs, complete** | **79.86 ± 2.88** | **71.25 ± 2.83** | **50.12 ± 0.59** |
| Withheld pairs, per query | 92.65 ± 1.13 | 90.08 ± 1.12 | 83.36 ± 0.20 |
| Updated A | 96.98 ± 0.87 | 98.17 ± 1.06 | 99.98 ± 0.04 |
| Final C | 81.24 ± 2.43 | 72.09 ± 2.37 | 50.12 ± 0.59 |
| C when A must change | 77.73 ± 5.79 | 59.20 ± 2.57 | 26.72 ± 8.82 |
| C correct before and after flipping B | 63.63 ± 3.53 | 45.93 ± 4.55 | 3.24 ± 2.68 |
| All six answers before and after | 61.59 ± 3.87 | 45.05 ± 5.00 | 3.24 ± 2.68 |
| Four uniform links, complete | 65.18 ± 7.36 | 73.89 ± 2.41 | 53.96 ± 1.08 |
| Eight uniform links, complete | 28.11 ± 3.96 | 31.89 ± 5.26 | 12.18 ± 2.27 |
| Sixteen uniform links, complete | 8.31 ± 1.07 | 7.82 ± 2.13 | 3.96 ± 0.42 |

Signed tanh won the primary test in each paired seed (76.74%, 82.42%, 80.43%). The GRU fit familiar pairs better. The transformer was close to the stale-A reference on average, although its errors do not establish that it literally read the old value. Independent random guesses give 1.56% complete accuracy. At sixteen links no model was reliable.

### Isolating the failure

Run `python linked_probe.py --score` to recreate these post hoc checks, or omit the flag for saved results. Ask A immediately after the first operation. Separately, initialize A with its correct intermediate value and test the second operation alone. These diagnostic inputs never enter training or the primary test.

| Diagnostic (%) | Signed tanh | GRU | Transformer |
|---|---:|---:|---:|
| Both isolated checks pass | 97.48 | 99.28 | 99.79 |
| Both pass but full C fails, share of all cases | 17.22 | 27.47 | 49.76 |
| Full C correct given both pass | 82.31 | 72.33 | 50.13 |
| C prediction unchanged after compensating edit | 70.04 | 62.72 | 42.56 |

For the compensating edit, change B's low bit and change A's initial value so that A immediately after the first operation is identical. The correct C never changes. Prediction agreement counts unchanged mistakes too. The failures suggest sensitivity to how an intermediate value was produced. They cannot establish how that value is represented internally.

### Costs and limits

Training averaged 21.98 s for signed tanh (9,796 parameters), 16.95 s for GRU (9,412), and 31.49 s for transformer (10,204). Peak allocated CUDA memory was 24.49, 38.50 and 25.32 MiB respectively. Wall times reflect laptop load. At two links the recurrent models execute six serial steps including writes and query. The two-layer transformer calculates 288 head-specific position scores. These counts measure different kinds of work.

Three seeds, one learning rate, two held-out pairs, a fixed cycle and a small state space limit the conclusion. The split tests recombination within one grammar. It does not show general reasoning or learned rule creation. The next controlled comparison should randomize edge order and compare ordinary final-answer training with a curriculum that includes equivalent prefixes leading to the same intermediate state. Keep the two pairs excluded and test whether compensating edits become more reliable without sacrificing familiar accuracy.

