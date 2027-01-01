# Can a model learn when it is safe to skip a refresh?

Primary criterion: the complete predictions after 128 links should be identical to always refreshing, while requiring fewer refreshes. Compare on fresh paired histories for the same eight frozen learned-three checkpoints, with 64 links as a secondary check. Equal accuracy alone can hide gains and losses.

## Training and scope

The initial writes can arrive in any order. Always refresh after link one. Immediately thereafter the learner knows the three predictions it just wrote in canonical order. Given those predictions and the next operation, it decides whether to omit the next refresh. Never skip twice in a row. At the final link simply read the answers.

For each frozen model enumerate the 64 possible predicted triples and 18 directed operations. For each of these 1,152 inputs, simulate every possible following operation with and without the candidate refresh. A skip is safe only when all 18 continuations produce identical predicted triples. This costs 20,736 paired comparisons per checkpoint, offline. The learner sees no ground truth. If both triples agree, writing them again produces identical canonical memory before any further operation. This explains the one-skip guarantee in exact arithmetic for this finite alphabet.

Fit a small neural classifier to these binary decisions and cache its predictions in a lookup table. Reject any false-safe decisions during compilation. At deployment the table needs the last prediction and the current operation only. No actual future inputs enter scoring. The training domain is exhaustive, so this is distillation on a finite domain. A directly tabulated simulation suffices too. The new histories test whether the policy preserves behavior, not generalization to unknown operations or a larger state space.


## Paired results

Eight frozen checkpoints (601–605 and 701–703) each saw the same 2,048 new histories per length. Exact recall requires all three values. Changed counts compare complete predictions with always refreshing. All eight classifiers fit every decision, so the guard made zero corrections.

| Links | Policy | Mean exact % | Worst % | Changed | Refreshes/history | Dense MACs/history | Median batch ms |
|---|---|---:|---:|---:|---:|---:|---:|
|128|Always|95.264|69.434|0|127|534528|113.55|
|128|Checked gate|95.264|69.434|0|65.09|311638|124.68|
|128|Matched periodic|88.269|48.926|1876|65.09|311638|88.98|
|128|Matched shuffled|88.129|47.021|1871|65.09|311638|89.03|
|128|Alternate|87.903|48.340|1961|64|307728|68.76|
|64|Always|97.028|80.273|0|63|267264|56.50|
|64|Checked gate|97.028|80.273|0|32.51|157500|62.16|
|64|Matched periodic|92.950|68.555|1088|32.51|157500|44.58|
|64|Matched shuffled|92.902|68.164|1109|32.51|157500|44.32|
|64|Alternate|92.731|68.066|1164|32|155664|35.00|

Periodic spreads each history's skip count evenly. Shuffled transplants schedules between histories, preserving total compute. Both are offline controls with planning excluded from latency. At 128 links periodic lost 1,335 correct predictions and gained 189. On seeds 701–703 alone, checked and always scored 97.559% versus periodic 85.856%. The gate preserves baseline mistakes too, including seed 603's 626 failed histories at 128 links.

## Can the classifier extrapolate?

Four-fold cross-fitting withheld 16 predicted triples per fold with all their operations. Combining only out-of-fold decisions without the guard missed 209 of 286 unsafe cases (602 missed 2/2, 603 missed 109/146, 703 missed 98/138). That changed 1,693 predictions at 128 links and reduced exact recall to 89.014%. Individual histories can visit several folds. This tests unseen decisions, with no evidence of reliable generalization. Keep exhaustive verification for this task.

## Runtime follow-up

The dynamic gate saves 48.75% of refreshes and 41.7% of dense multiply-accumulates at 128 links. Counts exclude precomputed rules, indexing and elementwise work. Latency includes live decisions. The first benchmark used three shuffled synchronized passes per seed after warmup on an RTX 4060 Laptop GPU.

A second benchmark used five interleaved passes at 128 links. Specialization forces every odd refresh and uses the table on even links only. Five checkpoints have zero unsafe cases, allowing unconditional alternation there. Predictions still matched exactly across all eight. Specialized execution averaged 65.92 refreshes and 314,637 dense MACs. Pooled median batch times were 69.26 ms specialized, 124.56 ms dynamic and 112.73 ms always. The pooled result hides two groups. Per-seed specialized medians were 68–70 ms for the five unconditional models and 130–136 ms for the three requiring decisions, versus 112–115 ms always. Sparse row selection still costs time. For latency on this hardware, alternate on verified universal checkpoints and always refresh on the other three.

## Reproduction

Use the original frozen weights under futures/learn3. Commands reuse existing JSON. For fresh measurements use a clean copy without skip_runs and retain the original evidence. Gate weights stay local. Raw per-seed decisions, counts and timings are in skip_runs.

```powershell
python skip.py
python skip_eval.py --score
python skip_holdout.py --score
python skip_fast.py --score
python -m unittest -q
```

Next test a cached rebuild for all arms using the 64 possible predicted triples, measuring parity and synchronized latency separately for seeds 602, 603 and 703.

## Cached rebuilds

Run `python skip_cache.py --score` after the above. All arms can index the same 64 canonical vectors (3 KiB FP32, 192 offline SET steps). This preserves the original 128-link predictions for both always and specialized adaptive. Median batch time fell to 60.54 ms for always and 42.02 ms for adaptive, averaging 315,072 and 200,729 online dense MACs respectively. On 602/603/703 adaptive took 73.00/74.20/73.84 ms against 61.41/60.34/60.94 ms for cached always. Alternating blindly took 41.76 ms pooled but changed 1,961 answers. The earlier recommendation still holds with caching.

## Transfer to an unseen checkpoint

Run `python skip_transfer.py --score`. For each target train on the other seven checkpoints. The target supplies only current predicted memory, its canonical rebuild and their readouts for feature extraction. No target continuation labels set thresholds. Each rule rejects all unsafe training cases. The neural score uses two memory distances, six sorted top-two margins and one readout distance. These lookup tables require offline feature computation. The same 128-link tapes are reused for exploratory comparisons.

| Rule | Skipped % | Unsafe accepted | Changed | Exact % |
|---|---:|---:|---:|---:|
| Small Euclidean memory change |12.46|2|24|95.337|
| High minimum read margin |0.75|8|61|95.239|
| Learned risk |35.84|65|447|94.659|

Distance improved the mean while violating prediction parity on 603. Learned risk changed 3/334/110 histories for 602/603/703. None met the safety criterion. Next compare ranking verification candidates under a fixed offline budget, defaulting to refresh for untested inputs.

## Quarter-budget candidate selection

Run `python skip_budget.py --score`. Replay the saved safety oracle, charging each method 288 target decisions × 18 continuations per checkpoint. Only chosen labels are consulted, with all other decisions defaulting to refresh. This is a simulated verification budget, excluding offline scoring and training on other models. The same 2,048 new histories (seed 992751) per checkpoint gave 15,636/16,384 exact matches to task labels, worst 1,422/2,048. Every method exactly reproduced always-refresh predictions.

| Selection | Safe out of 2,304 | Refreshes skipped % |
|---|---:|---:|
| Random |2237|19.166|
| Small memory change |2281|19.234|
| Low learned risk |2280|17.751|
| Even to odd, random tie break |2229|24.198|
| Even to odd, learned tie break |2229|24.190|

Parity counts the set bits across the three predicted values. Prefer operations going from even to odd predicted parity, using one offline model update to predict the endpoint. These transitions cannot occur consecutively along the always-refreshed trajectory. This avoids spending the budget on adjacent opportunities where the mandatory refresh would block a skip. The ranking needs no correct states. At runtime the gate is still a lookup. High classifier acceptance alone did poorly at predicting how often a skip can actually be used.

## Replication and conclusion

Run `python skip_repeat.py --score`. At the same quarter budget, repeat with 32 paired random rankings (5500–5531) and three fresh 1,024-history batches (992752–992754). The parity rule skipped 23.944% versus random 19.109% and the fixed learned ranking 17.795%. Parity won all 768 paired seed/batch/ranking comparisons by 3.47–5.48 percentage points. Comparisons share models and tapes and are dependent.

For efficiency the replication replayed schedules against always-refresh decision keys, ignoring keys immediately after skips. A direct forward pass checked one different pair per batch and the learned selection on every batch for every checkpoint. All 72 direct runs matched both the baseline predictions and replay counts. Other rankings were simulated only.

**Decision.** For this finite task, use the exhaustive checked gate to reduce refresh operations, or the parity-first verified subset if target verification is limited. For speed on the measured GPU use cached alternating refresh only where verified universally safe, with cached always elsewhere. No tested learned predictor alone reliably preserved predictions on unseen cases. Recheck after changing weights, numerical precision or operation alphabet. The result establishes preservation of this model's behavior, including errors.
