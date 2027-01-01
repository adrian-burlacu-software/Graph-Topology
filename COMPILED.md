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

## Correcting the decoder using symmetry

Run `python vote_refresh.py --score`. Canonical reads the three explicit SET tokens into slots and applies the compiled model from link one. Original uses the actual initial order neurally as before. Each table entry can also be decided by plurality over six reorderings of independent writes, six consistent renamings of register identities (including inverse mapping on outputs), or their 36 combinations. Ties use the first joint prediction among tied modes. The two six-vote arms have identical offline inference counts. Task labels are confined to the audit. This uses known task symmetries.

| Model | Canonical errors / 1,152 | Order errors | Renaming errors | Original correct / 2,048 at 128 and 1,024 | Renaming correct |
|---|---:|---:|---:|---:|---:|
|603|4|2|0|1420, 513|2048, 2048|
|703|1|1|0|1885, 1826|2048, 2048|
|Other six, each|0|0|0|2048, 2048|2048, 2048|

All 36-vote tables were exact too. All renaming tables matched the independent interpreter on every state and operation. Inductively this suffices for arbitrary lengths with valid explicit initial writes and this alphabet. Sampled checks used 2,048 fresh shared streams at each of 64, 128 and 1,024 links. This changes incorrect predictions by design and depends on a structured external decoder.

## Matched training controls and width transfer

Run `python local_rule.py --score`. Reuse seeds 601–605 in all five training conditions. Canonical transition error counts summed across five checkpoints were 8 plain, 1 random three, 3 nine, 2 ramp and 4 learned three. Register renaming removed every error for all five training conditions. This decoder cannot distinguish which training strategy was best.

For a separate width test, group canonical predictions by the ordered input values of the two referenced slots and opcode. Vote on the joint output pair over all six directed placements and four remaining register values. This uses the same 1,152 canonical calls as one table. A single-context control uses the first of these 24 outputs in enumeration order. The executor supplies explicit initialization, routing and persistence of untouched slots. It does not impose that the source stays unchanged. All 25 pooled rules recovered all 48 ordered updates, including source values, and scored 512/512 at 1,024 operations on both 3 and 32 slots. Single context failed on nine-603 with one wrong entry and 0/512 at width 32. The frozen networks never processed a 32-register input directly. This tests algorithm extraction with a known local interface.
