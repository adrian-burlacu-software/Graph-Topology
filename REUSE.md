# Reusing a computed state

## Intervention

Does a register state support the same future computation when reached by several different paths? Use the linked benchmark, unchanged signed tanh and GRU architectures, and exactly the previous training batches, initial seeds 301–303, learning rate 0.006 and 4,000 updates. The original models under links are the paired controls. We exclude the bidirectional transformer from this intervention since its intermediate representations can already see future tokens.

For each stream take two hidden vectors: after the three SETs and immediately before the final query. Group these 512 vectors within a batch by the complete triple of register values at the corresponding instant. Add the mean squared deviation from each group's mean, averaged over vectors and hidden coordinates, to the ordinary single-query cross-entropy with coefficient 1. The group mean is differentiable. At depth zero the same vector appears twice. The signed model uses 12 coordinates, the GRU 48.

Grouping by the final state supplies extra supervision from the synthetic interpreter. No group labels or intermediate answers are model inputs. There is no change to inference or parameter count. Cross-entropy still has to distinguish different states. A penalty can also shrink representations, so evaluate actual answers and cross-path agreement separately. Comparing signed and GRU tests whether any improvement is specific to one architecture.

## Reproduce

Use the environment in README.md. For a fresh checkout first train the original checkpoints with `python linked_run.py --models signed gru`. Training curves and weights stay local.

```powershell
python -m unittest -q
python reuse.py
python linked_eval.py --root aligned --score
```

The two held-out adjacent operation pairs (4,6) and (6,5) remain absent from training. The primary new endpoint is getting all three answers correct after the same held-out continuation on all five paths to a common state. The original withheld-pair, familiar and longer-chain scores check for tradeoffs.


## Five-path test and control

Sample 4,096 cases per condition. For each, construct a direct initialization and four alternative histories of one to four links. Work backwards from a shared three-register state using the fact that each conditional bit flip is its own inverse. Draw the write order independently on each path. The continuation and physical addresses are identical across the five paths. Each path is queried for all three addresses. The strict score requires all 15 answers correct. Agreement requires five identical predicted triples, including shared mistakes. Repeated samples are possible in this finite space.

* Heldout uses the original cyclic graph and a suffix (4,6) or (6,5). No prefix or prefix-to-suffix boundary contains a withheld pair.
* Familiar uses a suffix (4,4) or (5,5) carrying a bit through both links.
* Arbitrary uses independently drawn directed edges between distinct registers during the prefix. This breaks the training cycle. The suffix is a withheld pair as before.

The last two paths are longer than the training limit once the continuation is included. This means the strict score tests both history dependence and extrapolation. The by_depth vector in each JSON separates the five path lengths. The internal path fraction is mean squared hidden-state variation across paths within each case divided by total variation at the meeting point. Smaller means less path sensitivity in these coordinates. It does not imply correctness.

The writes control uses only the initial three SETs to group vectors in the penalty. This information is already observable in the input. It never uses the final triple for grouping. Its effective penalty magnitude may differ. All runs keep the same answer loss and update count.

```powershell
python reuse_eval.py --score
python reuse.py --mode writes
python linked_eval.py --root writes --score
python reuse_eval.py --roots writes --score
python reuse_eval.py --roots links writes aligned
```


## First result and exploratory architecture change

The original signed model's strict five-path score fell from 24.89% to 13.87% under the new loss. GRU improved from 26.42% to 35.56%. The change is not a general improvement. For signed tanh, less variation was the objective during training but the fraction of variation attributable to path on held-out examples actually rose from 24.84% to 28.14%.

A linear transformation followed by a single tanh may have trouble representing conditional flips consistently across many inputs. Test a second transformation within each update. This is a follow-up motivated by the first result. Keep the 12-coordinate recurrent state, generate a 12×24 matrix and a 24-vector from each event, then apply

    u = tanh(h A(event) + b(event))
    next = tanh(h + u W + c)

The projection W and bias c are shared across events. Reduce the event-network width from 56 to 28 to keep the total at 9,832 trainable parameters versus 9,796 originally. There are several simultaneous changes, so a performance difference cannot be attributed solely to the extra nonlinearity. Compare plain answer training and alignment, using the same seeds and optimizer.

```powershell
python reuse.py --mode plain --models two
python reuse.py --mode aligned --models two
python linked_eval.py --root plain --score
python linked_eval.py --root aligned --score
python reuse_eval.py --roots plain aligned --score
```


## Development results

Means across the matched training seeds 301–303. The five-path column includes the sample standard deviation in percentage points. Other columns show percent correct. The linked and sixteen-link tests use the earlier linked benchmark. Arbitrary requires all five paths correct after the graph constraint on the prefixes is removed.

| Model | Training | Five paths | Arbitrary | Fixed length | Linked | 16 links |
|---|---|---:|---:|---:|---:|---:|
| Signed | Original | 24.89 ± 8.51 | 7.58 | 37.63 | 79.86 | 8.31 |
| Signed | Writes | 19.04 ± 16.10 | 4.92 | 34.19 | 81.17 | 6.48 |
| Signed | Aligned | 13.87 ± 8.59 | 8.28 | 27.82 | 75.38 | 4.56 |
| GRU | Original | 26.42 ± 7.27 | 6.97 | 40.19 | 71.25 | 7.82 |
| GRU | Writes | 27.46 ± 3.16 | 7.54 | 41.20 | 69.51 | 8.17 |
| GRU | Aligned | 35.56 ± 0.81 | 13.11 | 46.61 | 75.04 | 9.26 |
| Two-stage | Original loss | 55.16 ± 43.67 | 42.59 | 60.35 | 70.88 | 39.71 |
| Two-stage | Aligned | 97.06 ± 5.09 | 92.55 | 97.88 | 99.80 | 94.07 |

The two-stage model's five-path scores without alignment were 4.74%, 79.86% and 80.88%. With alignment they were 100%, 91.19% and 100%. The mean path fraction dropped from 18.14% to 1.03%. A large part of the mean accuracy gain came from the first seed. This motivated replication.

The fixed-length check enumerates all 4,608 combinations of common state, role assignment, SET order and withheld suffix. Each case must be solved after all four distinct legal two-operation prefixes that can precede either suffix. Each sequence has four operations and SET order is held fixed across paths. This isolates effects of different histories within trained lengths.

```powershell
python equal_paths.py --score
python reuse_report.py
python reuse_repeat.py --train
```

Replication keeps the paired training seeds 401–403 separate from development. It uses new five-path samples, with the same exhaustive fixed-length and linked checks. Run `python reuse_repeat.py` without the training flag to view stored metrics.


## Fresh paired replication

Across seeds 401–403, the two-stage update with alignment got every one of the 15 answers correct on every tested five-path case. Without alignment the same architecture averaged 84.20%. The paired gains were 14.84, 21.19 and 11.35 percentage points. All three seeds shared the same 4,096 sampled cases. These are new draws from a finite program space and may overlap earlier examples. The exhaustive tests necessarily reuse the same test population.

| Outcome (%) | Answer loss alone | With state alignment |
|---|---:|---:|
| Five paths, withheld continuation | 84.20 ± 4.99 | 100.00 ± 0.00 |
| Five paths, arbitrary prefix edges | 67.84 ± 8.43 | 99.26 ± 0.72 |
| Four paths, fixed length | 90.68 ± 3.34 | 100.00 ± 0.00 |
| Original exhaustive linked test | 98.56 ± 0.54 | 100.00 ± 0.00 |
| Sixteen links, cyclic graph | 59.97 ± 10.89 | 99.81 ± 0.21 |

All ± values denote sample SD across training seeds. At the point where paths meet, the fraction of internal variance associated with history fell from 8.55% to 0.42%. The models therefore both behaved more consistently and had more similar hidden states. This does not establish a unique representation of each state. Training on the laptop averaged 22.87 s with answer loss alone and 31.87 s with alignment, at 27.60 and 27.64 MiB peak allocated CUDA memory. The two versions use identical inference code.

### Stress test beyond the training graph

In a separate exploratory evaluation each edge independently selects one of six distinct directed source–destination combinations. Operations are uniform, and withheld pairs may recur. The graph is randomized throughout, including the final links. There are 2,048 new histories per length. Each requires all three answers correct. Training had at most four links and always followed a cycle.

| Links | Answer loss alone | With state alignment |
|---:|---:|---:|
| 4 | 91.39 ± 3.52 | 99.97 ± 0.06 |
| 16 | 44.84 ± 10.57 | 97.87 ± 1.98 |
| 64 | 5.18 ± 3.76 | 89.23 ± 8.86 |
| 128 | 2.52 ± 1.34 | 79.17 ± 16.59 |

At 128 links the aligned runs scored 97.66%, 74.27% and 65.58%. Long chains amplify seed sensitivity. Run `python reuse_stress.py --score` to recreate these results with the replication weights, or omit the flag to summarize saved scores.

### Decision

Retain the two-stage update with state alignment for the next benchmark. The result depends on the combination: the original signed architecture was hurt by the same loss. Only the two-stage variants were repeated on the fresh seeds. The earlier GRU results are development comparisons, not a fresh-seed head-to-head. All tests use three registers and only 64 possible joint values. The training algorithm can identify equivalent states using privileged simulator information.

The next test should remove the simulator's equality signal. Group histories by their answers to a small set of independently sampled future queries, then test on different continuations. Compare against both ordinary answer training and the simulator-assisted version at matched supervision budgets. This would test whether the model can discover which histories are interchangeable from observable outcomes.

