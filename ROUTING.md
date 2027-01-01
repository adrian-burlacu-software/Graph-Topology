# Learning control from opaque commands

Protocol fixed before fitting. Three binary registers are initialized explicitly. A history is a three-token sequence of 12-dimensional vectors. Token zero carries three raw bits. Each subsequent token carries a bag of three opaque symbols among nine, with a fixed hidden vocabulary mapping to source, destination and operation. The three roles have disjoint vocabularies, but the learned models get neither symbol meanings nor route labels. Operations are copy source, XOR and XNOR. Each changes the destination only. Use two commands and supervise the three final bits only.

Withhold all commands satisfying operation = (source + destination) mod 3. Exclude self edges. All directed edges and all individual symbols occur in training. Each withheld command has a familiar edge and operation in an unseen combination. Test exhaustively on both commands withheld (primary), either one withheld, and both familiar. Shared seeds 901–905, 1,200 batches of 128 sampled with replacement from the 1,152 familiar histories. Matched AdamW schedule and checkpoint at the final step. No validation selection.

Compare a standard Transformer encoder, a GRU, a structured shared update and a structured soft mixture of three experts. Both structured models learn three categorical distributions from the entire command, read two slots and mix one predicted bit into memory using destination weights. A supplied-routing control uses the true distributions but learns the update. Compare a nonlinear command encoder against additive cue scores to separate factorization from expert selection. Measure whole-state accuracy, worst seed, parameter count, training and inference time, learned route agreement, expert assignment up to permutation, and causal changes under gate interventions. Structured slot initialization, routing interface and persistence are architectural priors. A supplied route is a reference, not a guaranteed optimization ceiling.

## First results

Run `python routing.py --train` and `python routing_eval.py --score`. Read cached JSON with `python routing_eval.py`. CPU single thread, AdamW 0.006 for 1,000 updates then 0.001 for 200. Train on binary cross entropy. F means familiar and H withheld. Exact scores require all three bits. Each seed has 1,152 FF, 576 FH, 576 HF and 288 HH histories. Median inference ms is for the full HH batch over 21 repeats per model, excluding data generation. Training seconds are means. Experts evaluate all three branches.

| Arm | Params | FF | FH | HF | HH | Worst HH | Train s | Batch ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer |2799|98.49|49.27|51.63|33.89|30.56|5.64|1.670|
| GRU |2811|100|43.99|45.69|33.54|29.86|1.91|0.309|
| Shared routed |2779|72.38|63.65|59.10|52.29|51.04|2.17|0.678|
| Routed experts |2685|68.70|65.38|60.69|58.47|39.93|3.29|0.947|
| Nonlinear router experts |2700|70.31|54.86|57.53|45.42|36.11|2.89|0.907|
| Supplied routes |2595|100|100|100|100|100|2.26|0.785|

Copying the initial bits scores 38.89% HH. The additive expert mixture won four of five paired comparisons against structured shared, but the worst run barely beat copying. Across 30 held commands the learned experts recovered 28 sources, 30 destinations and 21 operator codes after fitting a permutation on familiar commands only. Joint agreement was 21/30, versus 16/30 shared and 18/30 nonlinear. Uniform operator weights reduced expert HH to 45.07%, swapping read/write to 24.44%, and hardening all gates gave 62.22%. Operator codes in shared are latent features and need not be discrete. Ordinary models fit familiar histories better. None of these learned routers reliably solves the task.

Next test whether aggregating the same familiar final answers by observed prefix can recover control. The assumption is that most continuations preserve any given bit. No extra labels or held commands enter this procedure.

## Identifying control from final answers

Run `python routing_prefix.py --train` and `python routing_induce.py --train`. Both procedures group training histories by the observed initial bits and first command, then take bitwise majority of final answers. This uses all 1,152 distinct FF rows once before fitting. Only four of twelve second commands can write each register, so the majority must reproduce the intermediate bits. This is a task-specific persistence prior. The learner receives no intermediate or routing labels.

First replace the first 400 updates with prefix prediction using these targets, keeping 800 original updates. HH means were 60.56% experts, 51.74% shared, 35.35% GRU and 31.60% Transformer. Worst scores were 44.79%, 50.69%, 30.21% and 28.12%. The Transformer uses the first two positions during warmup.

In the second procedure infer the unique output coordinate changed by each familiar command. Find the other input coordinate which together with that destination determines its new bit. Group commands by the resulting four-entry Boolean functions. For each symbol, identify the role and value constant across all commands containing it. Freeze the resulting permutation, discard the functions and train both neural cells from scratch on the original final labels with the same 1,200 batches. No held inputs are needed. This is a discrete estimator with strong assumptions about locality, deterministic dependencies and a one-to-one codebook.

Both induced arms recovered all six held routes and 100% FF, FH, HF and HH in all five seeds. Swapping source and destination gave 29.17% HH. Uniform operation weights gave 51.39%. Induced shared took 0.515 ms per HH batch and experts 0.769 ms. Training averaged 1.37 and 2.17 seconds respectively excluding induction. Both parameter totals include 90 frozen controller parameters. The 100% oracle result is attainable without supplied routing on this complete dataset, with no demonstrated advantage from separate experts once control is correct.

## Sparse evidence and scrambled vocabularies

Run `python routing_stress.py --score`. Use all six permutations of the operation withheld per edge, each with ten new random symbol permutations, and nested random FF subsets without replacement. Count successful fits out of 60. A success must return a codebook and get all 288 HH histories right. The controls abstain on ambiguous dependencies or codes. This audit directly executes the inferred Boolean functions, with no neural retraining.

| Distinct FF histories | Strict consensus | Minimum disagreement |
|---|---:|---:|
|192|0|0|
|384|0|33|
|576|0|59|
|768|24|60|
|960|58|60|
|1152|60|60|

Minimum disagreement fits each first command by enumerating the six ordered pairs and all 16 binary functions and minimizing bit errors against final answers. It then uses the same symbol-role identification step. No returned model was wrong on this sweep, but abstentions are failures. Mean complete-data fitting times were 8.27 and 4.99 ms. Each trial changes alphabet and sampling, with only six distinct semantic splits. These are deterministic, noiseless observations.

## Does marginalizing possible inputs help?

Run `python routing_marginal.py --train`. Fresh seeds 911–915. Use the same learned linear cue gates. Evaluate each neural operation on all four binary input pairs, then combine outputs using independent Bernoulli probabilities for the read value and each possible destination bit. This retains destination alternatives through the nonlinear update and averages over possible source values via multilinear interpolation. The shared arm also mixes over operator outputs rather than input codes. This approximates the distribution because it drops correlations. All weights, observations and optimizer budgets are paired.

| Variant | FF | HH | Worst HH | Hard HH | Batch ms |
|---|---:|---:|---:|---:|---:|
| Original expert |72.97|59.72|39.58|63.54|0.900|
| Original shared |72.55|54.24|51.39|52.08|0.634|
| Marginal expert |67.83|52.08|45.49|65.21|0.471|
| Marginal shared |69.79|51.74|43.75|64.03|0.478|

Retaining alternatives decreased average soft accuracy despite cheaper cached local evaluation. Hardening is an exploratory evaluation ablation. The original additive expert advantage over shared repeated in four of five pairs but with worse minima.

## Same cells with an attention controller

Run `python routing_attention.py --train` then `python routing_swap.py --score` after the marginal study. Replace only the additive controller with a two-head Transformer layer over the three active symbols, mean pooling and a linear readout. Seeds 911–915 retain paired cell initialization and training draws. Attention adds 663 parameters. The attention expert achieved 72.67% FF and 53.89% HH (worst 35.07%), training 5.26 s and batch 1.795 ms. Attention shared achieved 77.31% FF and 39.51% HH (worst 27.08%), training 4.50 s and batch 1.531 ms.

Diagnostic only, after training, use simulator addresses, operator or both. Align latent operator indices on familiar commands by maximizing hard agreement with ties broken by soft agreement. Alternatively replace the cell by the true Boolean operations extended to independent bit probabilities. These swaps can create inputs outside the learned distribution. A hidden operator code need not correspond to a discrete instruction. Replacing both controller and cell passed all tests.

| HH exact % | Raw | True addresses | True operator | Both controls | True cell | Raw four withheld |
|---|---:|---:|---:|---:|---:|---:|
| Additive expert |59.72|68.54|62.92|72.85|70.14|43.99|
| Additive shared |54.24|72.36|52.64|65.49|60.42|39.11|
| Attention expert |53.89|66.88|58.26|75.35|60.49|39.01|
| Attention shared |39.51|54.44|54.93|82.64|40.83|27.51|

Four withheld uses all 10,368 possible sequences. Fixing controls after joint training falls short of supplying controls throughout training. This suggests co-adaptation of the learned cell and controller. Replacing the whole control channel improves the attention shared arm the most.

## Sparse paired replication and conclusion

Run `python routing_confirm.py --train` and `python -m unittest -q`. Seeds 921–925 each have a new scrambled vocabulary and a different nonidentity permutation of the excluded operator for each edge. Train on 768 distinct familiar rows sampled without replacement, drawing identical minibatches with replacement for all six arms. Evaluate the 384 unused familiar rows separately from all 288 held compositions. Inferred arms use minimum disagreement only on those 768 rows and discard its Boolean rules. The two neural cells then train normally with the learned symbol permutation frozen. Role fitting averaged 3.98 ms in addition to the training times shown.

| Arm | Fit % | Unused familiar % | Held % | Worst held % | Mean train s |
|---|---:|---:|---:|---:|---:|
| Transformer |99.56|67.92|29.86|25.69|5.23|
| GRU |100|88.59|35.56|32.99|1.56|
| Routed shared |72.63|71.88|53.26|50.35|1.78|
| Routed experts |72.63|71.67|60.56|51.04|2.68|
| Inferred shared |100|100|100|100|1.43|
| Inferred experts |100|100|100|100|2.26|

All 30 saved checkpoints were independently reloaded to verify held scores. The raw experts gained 7.30 points on average over the shared routed model and won all five pairs. The smallest win was only two histories. Combining the two original split cohorts and this changed-split cohort, the end-to-end experts won 13 of 15 pairs. These comparisons share a task family and are descriptive. No advantage remained with reliable inferred control.

**Answer for this benchmark.** The same observable training pairs suffice to identify the controller and select a learned operation. The strongest result depends on a discrete estimator that assumes a single written bit, one other dependency, three binary functions and fixed cue roles. End-to-end learning alone did not reliably discover this structure. The neural expert mixture helps on average under imperfect control but is slower than shared. A claim of general superiority over attention or of unrestricted route discovery would exceed the evidence.

### Reproduce all stages

Use the repository Python environment with PyTorch and NumPy. Each training command resumes completed models. To regenerate from scratch keep the original evidence and use a separate clean copy without the six run directories or routing_stress. Per-run JSON is committed. Weights and training curves stay local.

```powershell
python routing.py --train
python routing_eval.py --score
python routing_prefix.py --train
python routing_induce.py --train
python routing_stress.py --score
python routing_marginal.py --train
python routing_attention.py --train
python routing_swap.py --score
python routing_confirm.py --train
python -m unittest -q
```
