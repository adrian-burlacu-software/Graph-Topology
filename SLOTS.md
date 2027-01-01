# Learning local transitions directly

Run `python slot_train.py` then `python slot_eval.py --score`. Files under slot_runs include config and evaluation JSON. Weights and curves remain local. Fresh paired seeds 801–805 use the first 2,500 batches of the linked curriculum with 256 histories each. Skip the zero-operation batches with no trainable path, leaving 1,359 updates at AdamW 0.006 with norm clipping at one. Train with one final queried answer per history, no intermediate supervision. Maximum depth is four, training width three.

The interface supplies explicit writes, addressing, persistence outside the addressed pair and four probability channels per slot. Each model predicts both new slots, including the source. Experts use three opcode-specific 8→6→8 tanh networks. Shared uses an 11→15→8 tanh network including the opcode. GRU uses an eight-dimensional hidden pair and a three-dimensional opcode, with the same sixfold logit scaling and per-slot softmax as the other arms. This is a routed GRU cell, distinct from a conventional full-history GRU. No lookup tables during rollout.

| Continuous model | Parameters | 3 slots, 128 | 3 slots, 1,024 | 32 slots, 128 | 32 slots, 1,024 |
|---|---:|---:|---:|---:|---:|
| Experts |330|100%|100%|100%|100%|
| Shared |308|100%|100%|100%|100%|
| GRU |312|39.38%|22.81%|39.77%|19.14%|

Each width uses 512 fresh paths common to all models, scored on every register simultaneously. Worst continuous GRU at 1,024 was 3.125% on three slots and 0% on 32. All 15 checkpoints passed all 48 exact discrete input tests. Rounding each predicted pair to one-hot after every update restored 100% in every arm. The expert split has no demonstrated advantage over the shared feed-forward control. This task already supplies the memory interface, so these results isolate local dynamics.

## Weight-derived rounding decisions

Run `python slot_bound.py --score`. Around each of 48 one-hot pair inputs put a coordinate box of radius ε clipped to [0,1]. Propagate lower and upper bounds through the frozen layers, including the GRU's reset and update products. With 24 bisection steps find a common radius below 0.49 where every winning logit at the center remains above every competing logit by 0.0001 throughout its box. This uses model predictions only. Round the output pair if either maximum probability is below 1−ε. Otherwise both slots already satisfy the next input condition. By induction the rule preserves the discrete decoder in exact arithmetic. Numerical bounds use float64 without directed rounding, so this is not a machine-checked proof.

New 32-slot trials used 256 shared histories of 1,024 operations. Every model preserved all always-rounded predictions. Both feed-forward arms needed zero rounds. The GRU rounded 55.68% of pairs on average (16.69–79.40% across seeds). Exact recall was 100% in every seed, against 27.81% periodic at the same per-history count and 28.59% with the schedules shifted between histories. Continuous scored 19.77% and fourfold sharpening 69.45%. The matched controls are offline. Skipped projections do not measure speed because the gate still checks both outputs.

## Eliminate the online decision

Run `python slot_scale.py --score`. This also trains missing checkpoints for 801–810. The second five paired seeds are fresh. For each of 80 candidate radii from 0.00001 to about 0.398 compute the minimum bounded logit gap m over both outputs and all 48 one-hot pairs, using the frozen model's own discrete predictions. For positive m choose a multiplier α ≥ 1 with a 1% margin on log(3(1−ε)/ε)/m. Pick the smallest qualifying multiplier on this grid. Since each of the three competing softmax terms is at most exp(−αm) relative to the winner, its probability is at least 1/(1+3 exp(−αm)). Thus the next output lies in the same radius around the discrete answer. The calculation uses the original scale of six. Only the final scalar changes at inference.

On 128 fresh 32-register histories per model, all 30 models were correct on all 48 discrete updates and all calibrated predictions matched the rounded trajectory through 1,024 steps. Maximum coordinate deviations stayed within the selected radius for every checkpoint. The 20 feed-forward models passed even without sharpening. On GRU seeds 801–805, at 1,024 steps the continuous baseline scored 122/640, fixed 4× scored 451/640, fixed 16× scored 633/640 and calibrated and rounded both scored 640/640. On 806–810 continuous scored 13/640 and every sharpened or rounded method scored 640/640. Calibration factors for the GRU ranged from 3.03 to 31.73. No fresh-seed advantage over fixed sharpening was observed. This is inference-time stabilization, often near-discrete in finite precision, with no explicit projection or threshold branch. It cannot repair an incorrect discrete rule.
