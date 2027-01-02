# Learning comparisons when a rule depends on context

Resume with `python -u context_train.py` from the repository root. Finished models are skipped. A partial seed restarts from its deterministic initialization. Checkpoints and curves stay local.

Freeze three paired seeds after 2,400 updates of 64 episodes. Each sees the same mixed bank of 32,768 worlds, half ordinary one-to-three bit changes and half single-bit changes selected by another hidden bit. Only the answer loss is supervised. Support is uniformly sampled without replacement, including trials where the relevant evidence is missing.

Compare the prior product encoder, Transformer and an exchangeable learned distance between unordered scalar pairs. Each of three distances starts equal. The network gets pair structure, coordinate alignment and additive distance across coordinates. It must learn which pairs to treat as alike. No solver or hidden masks enter inference.

Test fresh local, larger constant changes, disjoint two-bit split, swap, parity-controlled, four-way and random matchings. Report partner present and absent separately, pooled accuracy, worst seed and label interventions. Inspect the three distances. The primary comparison is learned versus product on held context families. Random matching is a negative control.

## Frozen evaluation

Run `python context_eval.py`, then `python context_probe.py` and `python -m unittest -q`. Evaluation asserts no duplicate or complemented table within the complete bank plus 7 × 4,096 evaluation worlds. Percentages average three seeds on the same worlds. Worst is minimum learned seed with partner. Product and Transformer columns also require partner. All includes missing partners.

| Family | Learned | Worst | Product | Transformer | Learned all | Learned absent | Reset | Permuted | Merge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Local |71.61|70.80|62.79|49.03|60.88|49.63|66.67|51.49|61.07|
| Large |69.37|68.54|84.79|49.67|59.51|49.45|56.44|51.55|77.03|
| Split |67.32|65.82|64.18|49.82|58.96|50.26|59.23|52.51|61.53|
| Swap |64.36|64.12|65.05|50.26|57.53|50.75|57.03|51.09|62.43|
| Parity |65.82|63.97|62.24|49.59|58.06|50.37|63.30|51.90|59.56|
| Four |63.12|62.40|57.18|50.01|56.91|50.52|58.88|51.05|56.40|
| Random |50.85|50.45|50.48|49.82|50.06|49.22|50.90|50.18|50.44|

Starting from 4.48, the distance between two unchanged values (-- versus ++) reached 0.93–0.98. Distances to mixed pairs ended at 3.94–4.52. Reset restores initialization. Permuted rotates the learned distances. Merge makes unchanged values effectively identical. The last three columns use frozen readouts with partner present. Merge improves large transformations while hurting local rules. Permutation nearly removes transfer. Shuffling support answers gives 49.46–50.62% across learned tests with partner.

On split, changing the partner answer flips 36.97% of predictions versus 16.99% for an unrelated answer. This is partial use of context. No evidence yet that the network can isolate the selector itself. The product encoder learns its projection. The Transformer here receives the same episodes and updates but has no pair scaffold and takes longer. Its chance result is specific to this training setup.


## Two comparisons

Resume with `python -u context_heads.py`. Fresh paired seeds 2701–2703, fresh suite 90000. Both arms compute two summaries with identical initial distances, readout initialization and episode streams. Tied averages the parameters before use. Independent heads can diverge through distinct readout gradients. Check whether independent heads improve both large changes and contextual families over tied, and whether their learned distances separate.

Independent heads separated the unchanged-pair penalty (0.77–0.87 versus 1.73–1.80), yet the gains were small. Partner-present dual/tied scores were 73.02/72.72 local, 69.54/67.82 large, 67.32/67.29 split, 64.48/64.00 swap, 66.49/66.38 parity, 64.27/64.03 four-way and 50.72/51.19 random. Large remains well below the previous product result on a different suite.

## Does changing the hidden selector change the answer?

Run `python context_selector.py`. Each of 4,096 new worlds per condition has four held queries crossing a selector and a distractor. All eight competing example locations are included, with one constant label on one side and its opposite on the other. The same 32 observations serve all four queries. This deliberately changes the data distribution. The distractor is irrelevant to the answer for this quartet only. Entries show local / unseen two-bit split percentages.

| Model | Accuracy | All four right | Flip on selector | Flip on distractor |
|---|---:|---:|---:|---:|
| Product |51.72 / 53.18|7.55 / 8.46|36.79 / 36.02|30.16 / 29.23|
| Learned |62.79 / 60.66|15.93 / 12.43|37.35 / 37.72|24.87 / 30.77|
| Dual |63.13 / 60.36|16.09 / 12.78|37.09 / 38.46|24.72 / 31.38|
| Tied |63.75 / 61.52|17.01 / 13.59|38.51 / 39.23|25.57 / 31.16|
| Transformer |50 / 50|0 / 0|0 / 0|0 / 0|

Independent heads fail to improve exact quartet accuracy. They can separate similarity scales but pool all coordinate information before the nonlinear readout. Test whether retaining per-coordinate evidence improves sensitivity to the right intervention.

## Coordinate evidence

Run `python -u context_axis.py` to train and score seeds 2801–2803. Both arms multiply learned answer features by each support pair midpoint and align the result to the query sign. This introduces a coordinate comparison bias. Axis applies a shared nonlinear map before averaging coordinates. Pooled averages first then broadcasts for the same layer and tensor shapes. Primary endpoint is exact split quartet accuracy (93001), with standard suite 94000 to check regressions.

Axis versus pooled got 12.35 versus 12.14% exact on split and 18.98 versus 18.64% local. Split single-query accuracy on quartets was 60.55 versus 60.81%, with selector flips 38.61 versus 38.55% and distractor flips 31.77 versus 31.91%. Standard partner-present accuracy was 69.56 versus 69.51% split, 72.26 versus 71.32% large, 49.78 versus 49.65% random. Evidence for an advantage from preserving individual coordinates is weak.

Run `python context_invariance.py` on new split quartets (96001). Axis / pooled disagreement with the original after compensating for label reversal was 8.54 / 8.97%, support reversal 2.52 / 2.42%, bit inversion 0.20 / 0.14%, coordinate reversal 0 / 0%. Averaging logits across these and identity moved exact accuracy from 13.62 / 13.79% to 13.58 / 13.96%. This five-pass diagnostic offers little benefit.

## Competing examples

Resume with `python -u context_compete.py`. Same learned distance model, seeds 2901–2903 and 32,768 single-selector worlds across arms. Identical world and query stream. Rival forces the true partner and the example that would have been relevant in the other context. Neighbor forces the partner and a uniformly chosen different one-bit neighbor. Uniform draws ordinary support. Labels are unrestricted. Only the simulator uses privileged identities to sample training examples. No special positions or metadata reach the model. Compare split quartet exact (98001) and ordinary transfer (99000). This is a within-study contrast because the bank differs from mixed training.

Rival / neighbor / uniform scored 32.28 / 29.61 / 31.28% exact local, 15.31 / 15.07 / 14.57% exact split, 65.59 / 66.01 / 65.58% ordinary split with partner and 58.71 / 58.78 / 58.32% overall split. Rival did not consistently beat the distance control.

## Nested evidence

Run `python context_scale.py`. This also checks the competition bank against all seven ordinary evaluation sets including complements. Frozen models resize only the list of pair indices. Each row gives exact split quartet accuracy for the same 2,048 worlds with nested sets in independently shuffled order. At 60 examples only the four queries are hidden.

| Training |16|32|48|60|
|---|---:|---:|---:|---:|
| Rival |5.08|14.91|12.91|11.80|
| Neighbor |3.24|14.50|13.26|13.48|
| Uniform local |5.65|13.64|15.85|19.06|
| Mixed learned |3.34|11.74|18.78|30.08|
| Mixed product |1.29|8.35|9.26|8.46|

The forced curriculum can hurt with extra observations. Mixed training looks promising but uses different seeds. This motivates a matched test of exposure to variable support counts.

## Variable observation counts

Resume with `python -u context_counts.py`. Seeds 3001–3003, same mixed bank, same episodes. Both arms compute 48 positions and 1,128 pairs per episode. Constant masks down to 32. Vary uses 16, 24, 40, 48 equally within each batch. Masked examples cannot contribute to pair summaries or candidate selection. Both average 32 observed examples, with more valid pairs on average for variable counts. Test split quartets at 60 (primary), 32 (regression), plus local and standard transfer. Training never reaches 60.

Exact quartet accuracy on 2,048 paired worlds. Worst is minimum over three seeds.

| Observations | Split vary | Worst | Split constant | Worst | Local vary | Local constant |
|---|---:|---:|---:|---:|---:|---:|
|16|2.95|2.29|3.34|2.88|2.03|2.62|
|32|14.70|14.06|12.94|11.28|17.35|16.02|
|48|23.03|21.88|20.17|18.16|42.46|38.20|
|60|34.20|32.62|28.76|27.49|57.11|52.28|

At 60, split selector/distractor flip rates were 60.21/29.69% variable versus 53.53/28.08% constant. Single-query accuracy was 73.39 versus 70.56%. At ordinary 32-example split the variable arm slipped from 59.45 to 58.87% overall. The effect depends on evidence and test distribution. Tests verify masked predictions match individually truncated forward passes.

## Changing the answer convention

Run `python context_sign.py`. Each of 2,048 matched worlds has one two-bit change, a random anchor per pair, random anchor labels and paired conventions. Flip the convention everywhere in the twin while keeping anchors and observations' locations fixed. The query always has an observed partner with the same label across twins. Its correct answer always flips. The model never sees anchor identities. New families let one untouched bit, parity of two, or majority of three modulate the convention. Independent random signs are the negative control. No duplicate or complemented table across these tests and the mixed bank.

| Condition | Vary 32 | Vary 60 | Both twins correct 60 | Constant 60 | Product 60 |
|---|---:|---:|---:|---:|---:|
| Global |80.60|83.31|66.62|81.39|87.66|
| Single |57.30|66.18|44.16|61.85|56.35|
| Parity |51.77|61.87|37.58|60.08|56.84|
| Majority |54.04|61.30|37.66|58.53|51.40|
| Random |50.04|50.21|26.24|50.28|50.55|

Only global sign was used in training. Above-chance marginal transfer does not establish recovery of a conditional sign rule.

## Stress test

Run `python context_stress.py`. In 2,048 new paired worlds a two-bit change leaves four coordinates intact, defining 16 contexts with two pairs each. In parity-4, changing any single context bit reverses the convention. In the exception test one context reverses the convention. Query either the exception or a typical point opposite it. These are deliberately conditional scores. All models see the query partner. At 63 observations they also see the other complete pair in the query context.

| Model at 63 | Global | Parity 1 | Parity 2 | Parity 3 | Parity 4 | Exception | Typical |
|---|---:|---:|---:|---:|---:|---:|---:|
| Variable |83.56|66.18|61.94|59.56|57.77|24.00|83.44|
| Constant |81.29|61.90|60.22|58.35|57.51|35.32|81.03|
| Product |87.44|57.11|57.57|56.76|57.09|12.76|87.30|

The variable arm got 25.72% on exceptions at 32 and 24.35% at 60. Giving more observations does not repair this failure. At 63 the complete local pair contains relevant evidence if the model can infer which coordinates define context. A finite partial truth table alone does not uniquely specify the intended rule.

## Context-specific convention training

Resume with `python -u context_exception.py`. Seeds 3101–3103 use identical three-bit changes, base labels, input samples and variable-count budgets. One arm draws independent signs for the eight contexts defined by untouched bits. The other shares one sign everywhere. Both are trained on 32,768 worlds. Evaluate on fresh two-bit changes at 32, 60 and 63, including four unseen context coordinates. Main endpoints are exception and typical accuracy at 63. A model that simply inverts the common rule cannot pass both.

Independent training stayed near chance throughout the final 200 updates (49.66–50.29%). At 63, independent / universal scored 49.15 / 26.03% on exceptions and 50.29 / 82.02% on typical cases. Removing the bias without learning a predictive strategy is a failure.

Run `python context_one.py`. The two worlds in each of 4,096 pairs differ at exactly one observed answer plus the hidden target. The placebo flips an equally close neighbor outside the context. It is an input perturbation, not necessarily a valid world. Rates are percentages at 63.

| Training | Global | Exception | Both right | Critical flip | Placebo flip |
|---|---:|---:|---:|---:|---:|
| Independent |50.84|48.84|3.98|8.28|12.75|
| Universal |81.08|26.26|10.78|14.23|10.06|
| Variable |82.33|23.98|11.04|15.76|14.59|
| Constant |80.94|35.95|20.91|24.94|14.53|

The variable-count improvement on split routing does not transfer to reliable use of the one decisive answer.

## Evidence curriculum

Resume with `python -u context_order.py`. Seeds 3201–3203. Give 800 batches each with five, four and then three changed bits, yielding 16, 8 and 4 pairs per context. The control permutes these exact batches so the observation counts, labels and queries are preserved. Fresh two-bit stress suite and one-answer counterfactual. Evaluate both accuracy on exceptions and accuracy on typical queries, with paired exact and placebo specificity.

The ordered arm got both answers right in 30.40% of matched pairs versus 14.44% shuffled. Critical/placebo flips were 33.61/26.96 versus 18.59/16.81%. At 63 observations, ordered versus shuffled scored 48.32/46.32% exception, 78.69/63.02% typical and 60.30/55.21% parity-4. The gain on both answers is real in this sample but the exception remains near chance.

Run `python context_width.py` for fresh independent-sign transfer. At 63 examples the ordered seeds scored 70.21, 68.95, 70.46% for two changed coordinates versus shuffled 50.05, 57.37, 64.06%. At 32 the ordered scores were 50.68, 50.05, 50.15%. On five changed coordinates at 63 the ordered model fell to 54.00, 58.84, 52.64%. All three learned penalties were high (6.67–7.48). This suggests overly local comparisons. Full evidence alone cannot rescue every family.

## Cross-context diagnostic

Run `python context_cross.py`. Each of eight support positions serves as a temporary query. Mask every evidence pair touching that position. Use a soft dot product on signed coordinate products to align its candidate predictions with those of the actual query. Add the sum of bounded prediction agreements to candidate gate logits. Roll the agreements across candidates for a cost-matched control. This explicitly introduces an alignment bias and uses extra compute. Only observed support answers are used.

On 1,024 new pairs, base / aligned / rolled solved both answers in 30.27 / 33.56 / 25.07%. Alignment helped two seeds and hurt seed 3202 (299 to 275 pairs). Fixed addition is unreliable. Next fit the aggregation using only answer loss and compare to identical training with misalignment.

## Learned aggregation

Resume with `python -u context_fuse.py` after ordered training. Freeze the three ordered backbones, generate 24,576 additional independent-sign worlds with 3–5 changed coordinates, 63 observations, 4 passes of shuffled batches of 128. Fit a shared candidate MLP using answer loss on gate and magnitude features and three moments of probe agreement. Rolled uses identical compute and examples with the probe information shifted by one candidate. Test on 4,096 new matched two-bit exception pairs. Backbones and aggregation weights stay local.

| Model | Global | Exception | Both | Critical flip | Placebo flip |
|---|---:|---:|---:|---:|---:|
| Backbone |78.87|48.86|31.03|34.33|26.74|
| Learned aggregation |84.46|63.81|52.65|57.03|25.37|
| Rolled |76.28|47.74|28.70|33.39|23.43|

All three paired seeds improved over both controls on exact twins. Exact rates were 64.65, 43.31 and 50.00%. Extra supervision and compute versus the backbone are substantial. The rolled arm shares them. Results still rely on a supplied alignment operation and nearly complete evidence.

## Removing observations

Run `python context_partial.py`. In 2,048 new matched pairs keep all three other points from the query context plus the placebo. Drop unrelated observations with nested random subsets. No refitting. Exact fused / rolled / backbone percentages were 20.85 / 13.05 / 17.64 at 32, 21.70 / 19.11 / 21.66 at 48, 41.83 / 26.43 / 29.18 at 60 and 52.38 / 29.23 / 31.33 at 63. At 48 the fused model flipped 32.00% for critical versus 30.73% for placebo. At 60 the rates were 47.56 versus 26.61%. The dependence on near-complete evidence persists even though the local clues are always available.

## Learning alignment itself

Resume with `python -u context_align.py`. Use the same frozen backbones and aggregation training data. Replace the signed product similarity by a shared 3 by 3 matrix comparing unordered scalar input pairs. All nine scores start at zero. Given freezes a matrix algebraically equivalent to the supplied comparison up to a softmax offset. Reset erases the trained matrix at evaluation. Test on fresh paired worlds at 48, 60 and 63. The architecture still provides coordinate correspondence, symmetry of each pair, the probe procedure and attention.

Flat initialization failed in two seeds. At 63 observations, discovered / given / reset exact rates were 31.32 / 50.41 / 21.48%. Individual discovered counts were 524, 827 and 573 out of 2,048. Only seed 3202 developed the same preferences as the supplied similarity. Both other seeds scored unchanged pairs against changed ones more highly. The test suite checks that the given matrix reproduces the previous computation, and that a probe's own label cannot change its non-self predictions. A test through the unfrozen feature path identified an in-place gradient issue. Replacing the in-place operations preserves the frozen forward computation used above.

## Fresh replication

Resume with `python -u context_replica.py`. Train new ordered backbones 3301–3303 and four matched aggregation arms with the same prior data banks. Compare learned identity initialization (+1 on the diagonal and zero otherwise), learned zero initialization, supplied product equivalent and fixed identity. Reset restores identity after fitting. Primary outcome is exact paired accuracy at 63 on fresh worlds (122000). Check 48 and 60, worst seed and learned matrices. Completed seeds are skipped.

At 63 the identity / flat / supplied / fixed identity / reset totals were 1,666 / 1,766 / 1,860 / 1,617 / 1,171 successful pairs out of 6,144 seed-world trials. Identity learned the qualitative comparison in two seeds versus one flat, yet accuracy was lower. Even supplied alignment ranged from 359 to 839 of 2,048. Identity initialization does not solve the variability.
