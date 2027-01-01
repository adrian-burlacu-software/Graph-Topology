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

