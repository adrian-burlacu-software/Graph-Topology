# Delayed recall of three registers

The query comes last. Each input event has three categorical fields: event type (data or query), address, and opcode. Only the final query token names the requested address as such. Its opcode is always zero. The sequence generator samples the query independently after constructing the history. No intermediate values or relevance labels enter training.

Each register receives one final SET and the same number of operations, interleaved in random order across addresses. Zero to four additional SETs are assigned to random addresses before each address's own final SET. All SET values are independent. Operations are the original four two-bit permutations. A write can be repeated. The number of post-write operations per address is fixed within a stream, so counting is a possible shortcut. The recurrent models process every data token before seeing the query. The original bidirectional transformer can reread the entire history with the query in view.

## Stage 1. Direct transfer

Use unchanged signed tanh, GRU and transformer models with fresh weights. No routing hints or slots. Train with AdamW, learning rate 0.003, norm clipping at 1, 3,000 batches of 256 streams, seeds 201–203. For the first 1,000 updates cycle depths zero through floor(step/250) and stale counts step modulo five. Then cross all depths zero through four and stale counts zero through four every 25 batches. Use one random query and a single final cross-entropy loss. Same hyperparameters for every model, with no search.

Primary outcome is exact recall of all three answers on the same history at depth four with one withheld adjacent pair per register. Also report per-query accuracy, complete recall on familiar pairs, zero-operation recall, extra writes and longer uniform sequences. Random guesses give 25% per query and 1.56% complete. A perfect two-register memory guessing the third independently would score 75% and 25% respectively.

```powershell
python -m unittest -v
python memory_run.py
```


## Stage 2. Query every address

Run `python memory_eval.py --score` after training, or `python memory_eval.py` for saved results. Each condition uses 4,096 independent histories shared across models and seeds. Each history is replayed with every possible final query. Only the query address changes.

* recall uses writes only. familiar and novel each use four operations per address, with zero and one withheld adjacent pair respectively in each register. Ordered pairs a,b are withheld if (b−a) modulo 4 equals 1.
* extra increases stale writes from two to twelve. uniform and long use independently drawn operations at depths four and sixteen per address.
* paired requires all six answers correct across a history and its edited copy. The edit toggles the low bit of the final SET in one register. select checks that exactly its prediction changes. last and earlier split query accuracy by whether the queried register appeared most recently.

The first run gave very different training accuracy across models. To check sensitivity, give each model the same three learning rates (0.001, 0.003, 0.006) on seed 201. Select using only average complete recall on independent familiar validation histories with one to four operations per address. Retrain on fresh seeds 211–213 and use new test cases. The original seed 201 was inspected during development. Treat this as a follow-up, and preserve the original fixed-rate results.


## Initial measurements

Means ± sample SD across three seeds. Values are percentages of histories with every answer correct unless marked otherwise.

| Measure | Signed tanh | GRU | Transformer |
|---|---:|---:|---:|
| Writes only | 100.00 ± 0.00 | 15.31 ± 10.16 | 100.00 ± 0.00 |
| Familiar pairs | 98.93 ± 0.79 | 3.75 ± 2.59 | 26.04 ± 5.23 |
| Withheld pairs, per query | 98.71 ± 0.72 | 31.09 ± 8.47 | 44.85 ± 4.55 |
| Withheld pairs, all three | 96.12 ± 2.16 | 2.76 ± 1.63 | 9.10 ± 2.79 |
| Both versions, all six | 94.06 ± 2.88 | 0.20 ± 0.28 | 4.82 ± 2.04 |
| Sixteen operations per register | 85.79 ± 7.12 | 1.69 ± 0.34 | 1.51 ± 0.26 |

## Replication commands

Use the original memory directory from stage 1. Each rate gets exactly one development seed. Selection uses 2,048 validation histories for each depth with two extra SET events. Highest mean complete recall wins, ties favor the first rate in ascending order.

```powershell
python memory_run.py --seeds 201 --root tune_low --lr 0.001
python memory_run.py --seeds 201 --root tune_high --lr 0.006
python memory_select.py --train
python memory_eval.py --root delayed_confirm --score --offset 100000
```


## Validation and irregular histories

All three models selected 0.006. On the four-operation familiar validation split, the GRU rose from 2.98% to 99.46% complete recall on seed 201. This makes the initial comparison especially sensitive to the optimization schedule. The full depth-by-rate table is in selection.json. The best setting was the top of the tested range, so no optimum is established.

As an additional stress test, initialize all three addresses in a shuffled order and append 12 or 48 events with independent uniform addresses. Each event is a random operation, with either zero or 20% probability of replacing it by a random SET. SETs can now interrupt operations. Some registers may see no further updates. Each condition uses 4,096 fresh histories. The same models are evaluated without retraining. Run `python irregular.py --score` after the replication. Omit the flag for saved results.

