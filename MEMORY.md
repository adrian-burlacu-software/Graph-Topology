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

