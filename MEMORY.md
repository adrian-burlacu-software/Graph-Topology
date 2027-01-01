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


## Fresh-seed results

The GRU won on complete recall at the trained depth. Signed tanh led on longer chains without intervening writes. The latter advantage was much less reliable across seeds. Neither pattern supports an unconditional ranking.

| Measure (%) | Signed tanh | GRU | Transformer |
|---|---:|---:|---:|
| Familiar, all three | 93.07 ± 6.29 | 99.79 ± 0.32 | 30.46 ± 10.79 |
| Withheld pairs, per query | 96.85 ± 2.14 | 99.20 ± 0.54 | 50.59 ± 4.67 |
| **Withheld pairs, all three** | **90.89 ± 6.06** | **97.61 ± 1.64** | **12.95 ± 3.57** |
| Correct before and after edit, all six | 85.50 ± 10.31 | 96.37 ± 2.50 | 8.18 ± 2.89 |
| Extra writes, all three | 89.31 ± 7.32 | 97.07 ± 2.34 | 2.71 ± 0.59 |
| Independent operations, four per address | 90.72 ± 7.40 | 97.65 ± 1.14 | 15.89 ± 3.99 |
| Independent operations, sixteen per address | 71.91 ± 18.37 | 55.61 ± 8.14 | 1.44 ± 0.08 |
| Uneven 12 events, no overwrites | 92.50 ± 6.33 | 96.88 ± 0.92 | 8.76 ± 1.49 |
| Uneven 12 events, 20% overwrites | 94.43 ± 3.91 | 98.40 ± 0.50 | 8.67 ± 0.88 |
| Uneven 48 events, no overwrites | 73.07 ± 18.01 | 56.98 ± 7.57 | 1.52 ± 0.20 |
| Uneven 48 events, 20% overwrites | 90.14 ± 6.72 | 91.11 ± 1.85 | 1.63 ± 0.15 |

The values are means ± sample SD across seeds 211–213. Each model saw 768,000 training histories per seed. The three seeds used identical evaluation histories. At sixteen operations, signed complete recall ranged from 51.27% to 86.47%. Extra writes shorten the interval since the last reset and replace some operations. This is consistent with sensitivity to chain length, but does not isolate a cause.

On withheld pairs, signed accuracy was 97.11% for the most recent address and 96.72% for the other two. Thus it retained several values despite knowing the query only at the end. Grouping data events by register while preserving each local history yielded 88.39% complete accuracy for signed, 96.75% for GRU and 8.51% for transformer. Cyclically renaming registers yielded 91.04%, 97.88% and 12.80%. Run `python reorder.py --score` to recreate these probes or omit the flag to read saved scores.

| Training cost | Signed tanh | GRU | Transformer |
|---|---:|---:|---:|
| Parameters | 9,796 | 9,412 | 10,204 |
| Mean seconds per run | 15.10 | 7.04 | 21.05 |
| Peak allocated CUDA MiB | 32.16 | 54.35 | 36.73 |

At four operations with two stale writes the recurrent models execute 18 serial updates including the query. The two-layer transformer uses 2 × 4 × 18² = 2,592 attention scores. Counts measure different operations. Timings depend on laptop load and kernel implementations.

### Interpretation and next test

A single development seed was enough to expose the GRU's sensitivity but a weak basis for selecting stable learning rates. The higher rate did not reproduce the original signed accuracy on the new seeds. Seeds and test samples changed too. This experiment cannot attribute the difference solely to the rate. The models have similar trainable parameter counts but different state sizes and access to history. The tests cover three addresses, four values and no interactions across registers. They do not demonstrate general-purpose memory.

Next, vary only the number of updates since each register's last write while holding total stream length fixed. Use several validation seeds to compare fixed and decaying learning rates, and score all three answers at each delay. This would test whether the signed model's long-chain result survives better optimization of both recurrent models.

