# Can a model learn when it is safe to skip a refresh?

Primary criterion: the complete predictions after 128 links should be identical to always refreshing, while requiring fewer refreshes. Compare on fresh paired histories for the same eight frozen learned-three checkpoints, with 64 links as a secondary check. Equal accuracy alone can hide gains and losses.

## Training and scope

The initial writes can arrive in any order. Always refresh after link one. Immediately thereafter the learner knows the three predictions it just wrote in canonical order. Given those predictions and the next operation, it decides whether to omit the next refresh. Never skip twice in a row. At the final link simply read the answers.

For each frozen model enumerate the 64 possible predicted triples and 18 directed operations. For each of these 1,152 inputs, simulate every possible following operation with and without the candidate refresh. A skip is safe only when all 18 continuations produce identical predicted triples. This costs 20,736 paired comparisons per checkpoint, offline. The learner sees no ground truth. If both triples agree, writing them again produces identical canonical memory before any further operation. This explains the one-skip guarantee in exact arithmetic for this finite alphabet.

Fit a small neural classifier to these binary decisions and cache its predictions in a lookup table. Reject any false-safe decisions during compilation. At deployment the table needs the last prediction and the current operation only. No actual future inputs enter scoring. The training domain is exhaustive, so this is distillation on a finite domain. A directly tabulated simulation suffices too. The new histories test whether the policy preserves behavior, not generalization to unknown operations or a larger state space.

## Resume

Run `python skip.py` to fit pending gates. Existing base weights under futures/learn3 are required. The next step is matched evaluation against always, periodic and shuffled refresh, measuring exact disagreements and runtime. Keep weights local and commit compact results on experiment/conditional-transitions.

