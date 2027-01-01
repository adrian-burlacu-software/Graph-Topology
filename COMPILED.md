# Compiling the learned transition

Run `python compile_refresh.py --score` with the original eight learn3 checkpoints and saved gates. Results live in skip_runs per seed. Remove --score to inspect. Each run uses the first three actual writes and first operation through the unmodified model. Thereafter a refresh leaves one of only 64 possible predicted triples, each with 18 possible next operations. Compile these 1,152 model outputs offline without task labels.

| Execution | Median ms per 2,048 histories |
|---|---:|
| Cached always refresh |60.83|
| Cached adaptive with live row selection |53.73|
| Precompute refreshed vectors on even links |32.43|
| Precompute checked hybrid vectors on even links |32.31|
| Precompute unrefreshed vectors on even links |32.34|
| Iterate predicted triple IDs |5.75|

Seven interleaved synchronized passes after warmup, RTX 4060 Laptop GPU, 128 operations, stream 994001. All arms matched all 16,384 always-refresh outputs except blind unrefreshed vectors (1,992 changes). Always got 15,593 correct, including 1,396/2,048 for 603 and 1,909 for 703. All 20,736 possible pairs per model passed the hybrid equivalence check. The three previously slower seeds 602/603/703 took 5.63/5.83/5.76 ms with discrete iteration.

The vector arms each use a 54 KiB FP32 table, run a neural update and read on the next link and use the discrete table for the final unpaired link. The discrete arm uses only a 9 KiB int64 transition table after the first prediction. Timings include event indexing and output decoding, exclude compilation and data transfer. The nearly identical matched vector timings attribute speed to precomputation. A learned skip decision adds no measurable advantage here. Storage grows exponentially with the number of registers. This is a finite-task optimization, preserving even the original mistakes.
