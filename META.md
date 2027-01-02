# Frozen neural rule induction across worlds

## What transferred

A frozen 10,561-parameter network learned to carry an answer across changes in irrelevant input bits. Its training bank contained 32,768 worlds depending on exactly four or six variables. With 32 demonstrations and no parameter updates, it answered every remaining query in **85.99% of all 4,360 three-variable worlds** embedded in six inputs. It correctly applied a single changed demonstration to all seven affected queries in both versions of **83% of 3,579 paired worlds**. These numbers come from the last fresh-support evaluation after exploratory architecture changes.

The same model solved only **0.35% of 4,096 random five-variable worlds** at that budget. No world showed every relevant combination. Query accuracy was **99.00% when the relevant combination was represented and 50.23% otherwise**. This supports neural discovery of useful invariances in a finite domain. It leaves broad rule discovery across unrelated domains unproven.

The strongest model uses a supplied graph connecting inputs that differ in one bit. It learns how much to use each direction using support examples. It has no symbolic solver, no answers to queries, no relevance labels and no test-time gradient updates. The original fixed expert mixture averaged 48.30% on the initial three unseen families. Even after changes, no model won across all families. Results below are in experiment order so the initial negative findings and exploratory decisions remain visible.

## Protocol fixed before training

Each world is an unknown binary function on six observed bits. The model sees demonstrations (input and answer) and a different query input. Exact means the binary answer is correct. Also measure whether every unanswered input in a world is correct. This is a minimal local rule task. It does not supply or test instruction parsing, explicit slot routing or long-chain execution. There is no symbolic solver, fitted test-time parameter, state table available to the learner, or family identifier.

Train on 32,768 distinct randomly sampled four-input truth functions embedded among the six bits. Require exactly four influential coordinates and exclude four-input parity and its complement. Randomize examples and queries every episode. Hold out complementary functions as pairs to prevent gaining credit by seeing the inverted test rule during training. Use an independent in-distribution bank and exhaustive signed four-bit parity, signed five-bit majority, signed five-bit parity, six-bit multiplexers with randomized wiring and data polarity, random five-input rules and independent random full tables. The last is an unpredictability check. Majority and parity on five inputs are distinct from training by essential input count. Four-bit parity controls for input count. The five-input random bank controls for increasing dimensionality.

Primary comparison at 32 demonstrations on the three structured unseen families majority, five-bit parity and multiplexer, equally weighted. Secondary curves with 8, 16 and 48 demonstrations. Evaluate every remaining input, never a support input. Compare against chance (50%), no demonstrations via unrelated labels, wrong demonstration pairings and inverted labels. Shared deterministic episode draws and final-step frozen checkpoints. Keep the test families out of training and hyperparameter selection. Treat any follow-ups informed by test results as exploratory and reserve separate novel families for confirmation.

Neural comparisons include an ordinary Transformer and GRU on raw inputs, a Transformer with query-relative inputs and a conditional mixture on pooled relative representations. Relative encoding supplies bitwise equality to the query and the observed answer. No solver or rule-specific features. Compare against a shared pooled control. Use three training seeds 2301–2303, 2,000 updates with 128 worlds each, equal AdamW schedule. Record parameters and runtime separately since matching episodes does not match FLOPs. GPU checkpoints stay local. Save reproducible generation, aggregate and per-world evidence, stage commits and failure cases.

## Implementation

Run `python meta_data.py` and `python -u meta_train.py`. Each bank uses random truth tables, explicitly checking dependence on all four selected coordinates and deduplicating up to output inversion. The 32,768-world bank is sampled with replacement. Each run sees slightly fewer distinct worlds. The 256,000 episodes per model have uniform randomized query and demonstration order without overlap. Initial and final learning rates are 0.003 and 0.0006. Shared seed draws fix the same world, support and query for every architecture. No early stopping. The raw Transformer has two 24-wide three-head layers with a query flag and no position encoding. The relative Transformer has the same architecture and receives coordinate equality. The raw GRU reads the query last. Pooled and expert models use per-example relative features and mean pooling. The expert head mixes four scalar predictions with a learned soft gate. It evaluates all four heads.


## First frozen evaluation

Run `python -u meta_eval.py --score`, or omit --score for saved results. Each model encountered 32,752–32,756 distinct training rules. Support sets are nested random prefixes within a test episode. Test banks have 128 familiar, 30 parity4, 192 majority, 12 parity5, 128 selector, 128 random5 and 128 noise tables. Smaller families repeat with independent random demonstrations to get at least 128 draws. This does not increase the number of distinct rules. All checkpoint tensors were compared before and after scoring.

| Model | Params | Mean train s | Familiar | Majority | Parity5 | Selector | Primary mean | Worst seed primary |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Experts |10212|4.81|73.11|64.19|3.65|77.06|48.30|48.16|
| Pooled |10217|3.81|72.57|71.32|7.87|75.26|51.48|51.37|
| Transformer |9985|9.17|75.49|71.66|16.45|76.94|55.01|51.00|
| Relative Transformer |9985|10.31|73.70|64.26|4.49|77.16|48.64|47.91|
| GRU |11145|4.70|57.34|44.76|44.25|44.24|44.42|44.31|

Exact binary query accuracy in percent with 32 demonstrations. No model solved every remaining input of even one test episode at 32 shots. At 8/16/32/48 demonstrations the experts scored 36.8/19.9/3.6/0.1% on five-bit parity and 59.7/66.1/77.1/87.5% on selectors. Even four-bit parity scored only 20.16% for experts. The raw Transformer primary score fell to 49.53% with shifted labels and 50.00% with unrelated labels. Inverted denotes reversing both support and target labels. No-query-answer leakage was allowed. Training seconds exclude data generation and scoring. Different seeds and GPU load affect timings.

The training distribution over four-input functions always contains two irrelevant coordinates. This creates a strong preference for matching nearby demonstrations. That preference can mislead on new families. The next comparison will test a training distribution with broader local correlations, keeping the models and schedule matched. Results on the above tasks are now exploratory.

## Correlation intervention plan

Use the same expert, pooled and ordinary Transformer initializations and data draws with a changed training bank. Retain half the original functions, adding two groups of 8,192 random six-input functions. Visit the inputs once in random order and update each label toward its six neighbors' majority in one group and away from it in the other, retaining ties. Filter to all six influential bits, excluding test functions and inversions. Mean neighbor agreement is 58.28%, compared with 66.56% originally. This changes function dimensionality and smoothness together. A paired data ablation is needed to separate effects. The anti-correlated prior is motivated by poor parity results, so parity is exploratory.

Before scoring, fix three additional unseen families for comparison. Middle tests exactly three active bits. Adjacent tests whether a cycle of six bits contains an adjacent active pair. Pairs tests whether an odd number of three disjoint pairs have both bits active. Vary all input signs and output polarity. Primary comparison is mean accuracy of these three at 32 shots. The four-input base bank cannot contain any of them. Report exact episode success and label perturbations. Run `python meta_shift.py --train --score --show`.

## First confirmation

On the three reserved families at 32 shots, expert accuracy rose from 53.40% to 68.85% (worst seed 68.57%). Pooled rose from 56.46% to 67.10%, Transformer from 55.77% to 63.41%. The shifted expert scored 75.15% middle, 78.71% adjacent and 52.69% pairs. With shuffled support labels it scored 55.98%, unrelated 50.49% and inverted support and targets 68.87%. Shuffling preserves the class count and can help on imbalanced families. It solved only one whole adjacent episode in 384 and no whole middle or pairs episodes.

On exploratory majority/parity5/selector, shifted experts scored 81.03/51.12/68.68% and the Transformer 74.76/74.96/72.47%. Selector performance dropped for both. The training modification is a bias toward both agreement and disagreement, not family-independent learning. No parity label formula was used to generate the training examples.

## Matched neutral control

Run `python meta_neutral.py --train --score`. Reuse the same 16,384 original worlds in the same episode positions. Replace the other half with random six-input functions without the neighbor update. Both banks average 58.28% neighbor agreement. Their distributions across worlds differ. Neutral at 32 shots scored 57.40% experts, 58.50% pooled and 59.91% Transformer on the three confirmation families. The broader correlation bank gained 11.45, 8.60 and 3.50 points respectively. Middle was the largest single gain. Increasing dimensionality alone cannot account for this difference.

## Neural geometry test plan

Freeze the same broader bank, draws and optimizer. Use a neural message-passing model on the six-dimensional input cube, with one node per possible input and four rounds of learned local updates. Only demonstrated labels are present. Compare with the identical model on a fixed random permutation of the graph and the prior frozen expert and Transformer. This supplies input geometry and evaluates the entire finite domain internally. It is an architectural prior with extra computation. Reserve a signed weighted threshold, majority of three pairwise differences and an irregular count rule (counts 1, 4 or 6). Average these three at 32 shots. If a family overlaps a training table or its inversion, exclude that table from scoring. No tuning on this set.

## Neural geometry results

Run `python meta_cube.py --train --score`. All 64 weighted, 8 differences and 128 irregular tables were disjoint from the broader training bank up to inversion. These are signed versions of three families, not 200 independent mechanisms. The cube model embeds each node's observed label and availability, then uses four residual layers combining local activations with summed neighbor messages. No unseen labels enter the graph. The loss covers only the same single sampled training query. Scrambled reassigns the 64 nodes to random positions once, retaining graph degrees, architecture and optimizer. Both models compute all nodes internally.

| 32 demonstrations | Weighted | Differences | Irregular | Mean | Worst seed mean |
|---|---:|---:|---:|---:|---:|
| Cube |69.68|47.59|67.29|61.52|60.46|
| Scrambled |45.35|48.46|64.71|52.84|52.52|
| Experts |78.47|82.29|64.05|74.94|74.66|
| Pooled |79.85|77.88|64.64|74.12|73.87|
| Transformer |75.24|47.32|53.96|58.84|58.23|

The expert mean increased from 62.16 to 78.53% between 8 and 48 demonstrations. It fell to 49.73% after label shuffling at 32. The cube fell from 64.39% at 16 to 54.33% at 48. Whole-rule success on these three families was below 1% at 32 in every arm. On the exploratory parity5 test the cube reached 99.91% query accuracy and 97.47% whole-episode success. The scrambled control reached 45.45% and 0%. A targeted check will withhold nearby demonstrations to test whether local agreement explains this result.

## Distance stress

Run `python meta_gap.py --score`. Paired 2,048 new queries per family with 32 distinct examples sampled from inputs at minimum Hamming distance one, two or three from the query. The frozen cube scored 99.92/97.85/54.25% on parity5, 85.90/42.35/24.27% on parity4 and 81.14/56.71/34.59% on selectors. Noise remained near chance. Strong parity5 under random support does not establish a transferable parity algorithm. Changing the support geometry can remove the effect.

## Frozen controller plan

Use the broader bank to train a small neural gating network over four frozen networks (cube, pooled, expert and Transformer). For each 32-shot episode use two disjoint halves to measure how each model predicts the other half. These are demonstrations only. Learn gate weights from cross-prediction statistics with training-world queries, then freeze. No tuning or parameter updates on test worlds. Compare with averaged probabilities, each component and a control using the gate weights from another world. Reserve three new families before scoring, a conditional AND versus three-input XOR, cyclic runs of at least three, and equality of counts between two triples. Exclude training overlaps and output inversions. Gate costs include extra forward passes.

Pre-score correction. Equal counts is equivalent to the previously scored middle rule under complementing the second triple. Replace it with absolute count difference one (equivalently counts two or four after complementing the second triple). Explicitly check disjointness against previous test tables and their inversions too.

## Neural controller results and overlap audit

Run `python meta_gate.py --train --score`. Fit a 16→32→4 softmax network on 8,192 training worlds with 1,200 batches of 128 and eight queries per episode. Four support-only statistics per component are cross-prediction probability of the true answer, accuracy, probability standard deviation and mean log likelihood. Combine predicted probabilities, then freeze and check the weights. The displaced control rotates gate weights across the stacked evaluation episodes, without changing component outputs.

Mean at 32 shots was 82.16% gate, 82.21% displaced, 82.08% cube and 81.20% equal mean. The gate put 79–98% on the cube and essentially zero on pooled or expert on the three new families. This fails the learned switching test. Conditional and run3 scored 67.22% and 82.60%. Difference1 scored 96.66%, but one of its signed versions (up to output inversion) occurred in the shifted bank. Both overlapping tables were removed before evaluation, leaving 62. **Do not count difference1 as an entirely new family.** The above aggregate is descriptive only. Next require absence of the entire equivalence class under coordinate permutations, bit flips and output inversion.

The three additional families for a stricter test will compare two three-bit integers, require a majority in each of two triples, or test a fixed set of counts. Evaluate only families passing the orbit screen. Fit a separate gate using demonstrations from randomly generated neural teachers, excluding overlap with the new families. Keep the four base checkpoints frozen. Compare against identical base learners, fixed averaging, original gate and displaced weights.

## Strict unseen families

Run `python meta_orbits.py` and `python meta_strict.py --train`. The audit enumerates all permutations and sign flips of the six inputs and deduplicates output inversions. It confirmed the single difference1 collision and zero shifted-bank overlaps for all other structured families tested. Three final families had 5,760, 640 and 64 distinct functions respectively modulo inversion. No equivalent function appeared in the shifted bank, prior test families or the new gate's training set. Fit the same controller on 4,096 random tanh and 4,096 random sine neural teachers with disjoint functions. Base models remain frozen. No teacher function is used at inference. Test 128 comparison and 128 dual-majority tables plus 64 count tables, each with its complement. Query scores weight families equally.

| 32 demonstrations | Compare integers | Majority in both triples | Count in {0,1,4,5} | Mean |
|---|---:|---:|---:|---:|
| Cube |77.12|78.84|37.90|64.62|
| Pooled |79.67|79.20|55.03|71.30|
| Experts |77.86|79.37|54.66|70.63|
| Transformer |78.74|78.99|46.36|68.03|
| Mean probabilities |79.90|80.77|41.70|67.46|
| First gate |77.85|79.35|37.99|65.06|
| Teacher-trained gate |79.27|80.03|45.69|68.33|
| Teacher gate displaced |79.30|80.22|39.54|66.35|

Teacher-trained gating improved over displaced in all three seeds. The effect comes from the count family, where the model remains below chance. Pooled is the best fixed component on average. This comparison does not establish a general advantage for expert control. The new gate consumes extra training and inference compute.

## Does the model use more than distance?

Run `python meta_probe.py --score`. Recreate strict scores exactly per episode, then shuffle labels within equal Hamming distances of each query, retaining demonstration locations, total class counts and how many labels of each class occur at each distance. This is a query-specific diagnostic, not another coherent world. At 32 shots no individual network solved an entire remaining grid on any of the three strict families.

| Model | Compare original → shuffled | Both original → shuffled | Count original → shuffled |
|---|---:|---:|---:|
| Experts |77.86 → 77.73|79.37 → 79.38|54.66 → 54.52|
| Pooled |79.67 → 79.59|79.20 → 79.24|55.03 → 55.04|
| Transformer |78.74 → 69.42|78.99 → 76.29|46.36 → 48.14|
| Cube |77.12 → 60.04|78.84 → 71.25|37.90 → 47.45|

Expert and pooled performance is consistent with a distance shortcut. Fully shuffling expert comparison labels reduced accuracy to 50.53%. At 56 demonstrations (beyond the training maximum) experts reached 86.93/79.35/67.51%, but only 34.64/15.76/4.17% of episodes had all eight remaining answers correct. The cube fell to 17.77% on count.

## Coordinate-sensitive neural update plan

Let a neural network infer a weight for each axis of the input cube by pooling learned embeddings of neighboring observations across the episode. Retain the same training bank and one-query schedule. Compare a matched network forced to share the mean of these weights across coordinates. Repeat both clean and shell-shuffled tests. Reserve three further candidate families, a parity-controlled conditional branch, a majority of pairwise conjunctions and exactly two active inputs out of five. Drop any family with a training or earlier test equivalent under the full orbit check. No relevant-bit labels enter training.

## Coordinate-sensitive results

Run `python meta_axis.py --train --score`. At each coordinate the model averages learned embeddings of endpoint observations (missing, positive or negative) across cube edges. A neural controller produces a weight for each coordinate at each of four propagation layers. The tied control has identical parameters, initialization and draws, averaging weights across axes before each propagation. Neither sees which bits matter. Each family uses 128 held functions plus their output inversions checked against full relabeling orbits. Branch chooses XOR or OR of different bit pairs according to a third pair's parity. Conjunction requires two of three pairwise ANDs. Two requires exactly two active bits among five.

| 32 demonstrations | Branch | Conjunction | Two | Mean |
|---|---:|---:|---:|---:|
| Coordinate weights |58.55|81.97|77.24|72.58|
| Tied |55.51|83.64|57.48|65.54|
| Cube |53.52|82.82|64.20|66.85|
| Experts |55.71|86.14|60.29|67.38|
| Pooled |58.54|85.91|62.70|69.05|
| Transformer |57.65|83.33|58.02|66.33|

Coordinate-weighted accuracy averaged 64.29/66.23/72.58/79.41/81.33% at 8/16/32/48/56 demonstrations. It won all three seed comparisons against tied (worst mean 71.11%). The benefit centers on Two. Shuffling within equal distances dropped Two to 55.07%, branch to 49.85% and left conjunction near 82%. At 32 shots the model solved 0/768 entire branch episodes, 0/768 conjunction and 2/768 Two. On familiar four-input worlds it reached 94.08% and solved 41.67% entirely. On the separate noisy control it scored 49.88%. The direct selector result was weaker than tied, 74.19 versus 81.57%.

## Coordinate intervention and final replication plan

Run `python meta_rotate.py`. Rotate weights by each nonzero offset across the six axes without changing any other computation. Two falls from 77.24 to 48.01%, branch from 58.55 to 53.20%, familiar from 94.08 to 64.25% and majority from 74.42 to 66.30%. Conjunction increases from 81.97 to 83.77% and parity5 remains high at 96.73%. Correct assignment helps selectively.

Final family test fixed before evaluation. Exhaust all functions depending on exactly one, two or three of six inputs, across all placements. The training bank contains only functions of exactly four or six essential inputs, so no tested rule can be a relabeling of a training rule. Use one fresh random demonstration ordering per world, paired across all frozen models. Primary score is the fraction of complete worlds recovered at 32 shots for three-input rules. Report all fits and controls. Also test if the coordinate model can expand from six to eight total input positions without parameter changes. This is a separate structural generalization test with modified input graph and no retraining.

## Exhaustive rule-family transfer

Run `python meta_arity.py --score`. At six inputs there are 12 one-variable functions, 150 two-variable functions and 4,360 three-variable functions (218 distinct fully dependent three-bit tables × 20 placements). Evaluate all of them. One randomized demonstration ordering per table, shared across models and seeds. Each test query is a different six-bit input, but it can have the same values of the hidden relevant coordinates as some demonstrations. The test therefore measures generalization across irrelevant changes, not necessarily prediction of entirely absent relevant combinations.

| 32 demonstrations, three relevant inputs | Query accuracy | All 32 remaining correct | Worst seed all correct |
|---|---:|---:|---:|
| Coordinate weights |98.31|73.98|71.81|
| Tied |90.76|24.32|22.23|
| Cube |90.97|24.82|24.27|
| Transformer |87.27|11.40|10.00|
| Experts |79.34|2.12|1.90|
| Pooled |77.98|2.01|1.77|
| Original-bank GRU |60.97|0|0|

Coordinate model whole-world rates at 32 shots were 88.89% for one relevant input and 89.78% for two. For three inputs, whole-world success at 16/32/48 shots was 1.74/73.98/98.65%. Models except GRU used the same augmented bank. The GRU was only trained in the original comparison.

The wider test instantiates eight rather than six axes and normalizes neighborhood sums by the square root of eight, retaining learned parameters. Across all 12,208 three-variable functions at width eight, 32 demonstrations gave 83.34% query accuracy and zero perfect worlds out of 224 remaining answers. At 128 demonstrations accuracy was 99.83% with 86.03% perfect worlds versus 45.08% tied. At 192 it reached 99.60% perfect. This comparison changes the number of examples and remaining predictions. It shows transfer of the message-passing weights with a larger supplied graph.

## Replication plan

Fresh seeds 2401–2403, same broader bank, training schedule and three-variable grid with a fresh support ordering. Compare axis and tied. Withhold an entire relevant three-bit combination and sample 32 demonstrations from the other seven. Compare performance on withheld versus represented projections. Construct paired functions with opposite hidden answers but identical demonstrations to measure the information limit separately. Do not feed any ground-truth coordinates to the networks.

## Independent replication and information limit

Run `python meta_replicate.py --train --score`. Reuse the same 4,360 distinct three-input functions, with new model seeds and support ordering. The coordinate model attained 98.51% query and 76.79% whole-world (76.47–77.06% by seed). Tied achieved 90.65% and 25.41%. The replication establishes robustness to training and support draws on this finite family.

Withhold all eight inputs sharing a randomly chosen relevant combination. Ensure each of the other seven combinations has at least four demonstrations, 32 total. At evaluation the coordinate model scored 99.992% over the 24 unobserved inputs from represented combinations and 42.48% over the missing eight, versus 96.51% and 46.35% tied. For 3,622 cases the function that inverts only that missing answer still depends on all three relevant inputs. Both worlds have identical demonstrations. Testing both members gave exactly 28,976/57,952 for every frozen model, as required by indistinguishability. The single-world distribution need not be balanced conditional on the observations. No unobserved combinations are passed to the learner.

Next intervention. Reveal one example of the missing combination, with the other seven queries fixed. Compare against one extra example of a represented combination, matched at 33 demonstrations. Evaluate both members of the 3,622 pairs and test whether predictions reverse correctly without changing other answers.

## One-example counterfactual test

Run `python meta_reveal.py --score`. Choose one of the eight hidden inputs at random. Compare adding its label with adding another represented example. Both models receive 33 examples. The paired label change should reverse the seven remaining hidden predictions and preserve the same 23 other test answers. Score both members of all 3,622 pairs, averaged over fresh seeds.

| Model | Control | Reveal | Distance 1 | Distance 2 | Distance 3 | Other answers correct | All seven in both worlds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coordinate |50|91.03|99.96|97.77|43.97|99.99|3.29|
| Tied |50|69.64|85.08|60.33|51.25|95.39|0.42|

The reveal changes 86.44% of the coordinate model's predictions on affected inputs and 0.023% elsewhere. Averages conceal a major weakness at the farthest input. In the original augmented bank every rule has at most two irrelevant axes. A follow-up will compare training those same rules with an extra randomly placed irrelevant coordinate. Hold the final 6-bit evaluation fixed. This is exploratory since the distance-three failure motivated it. No three-variable training rules will be used.

## Adding one irrelevant bit during training

Run `python meta_seven.py --train --score`. Expand every augmented-bank rule from six to seven inputs by inserting an irrelevant coordinate at a random position. The learned parameter shapes, example counts, seeds, initializations, shot counts and single-query objective remain fixed. Seven-input support covers a smaller fraction of the domain. Test by transferring learned weights only back to the original six-input graph with no fine-tuning. The new training rules still depend on exactly four or six variables. This intervention is exploratory.

| Training width | Random 32-shot whole | One reveal, seven answers | Farthest answer | All seven in both worlds | Both worlds plus unchanged answers |
|---|---:|---:|---:|---:|---:|
| Six |76.79|91.03|43.97|3.29|3.29|
| Seven |86.44|98.14|92.97|83.47|83.35|

The seven-input weights achieved 98.73% query accuracy under random 32-shot support. In the paired test they retained 99.95% of the other 23 answers. All three controls without the informative label remained at 50%. The change broadens the number of irrelevant variables and changes observation density, so the role of these two factors is not separately identified.

## Final generalization check

Use fresh support draws on the entire three-variable bank and 4,096 new random five-variable rules. Pair identical training seeds and compare both training widths frozen on six and seven observed inputs. Score half-grid random support, then a targeted omission with every other relevant combination represented. Reveal one label and check the remaining outputs. The larger bank has fewer repetitions per combination, so it tests a distinct limit. No further fitting on these evaluations.

## Fresh demonstration and five-variable check

Run `python meta_final.py --score`. Width W denotes observed bits. K denotes essential bits, hidden from the model. For K=3 evaluate all functions and placements with fresh support. For K=5 generate 4,096 new fully dependent random tables, placing them randomly within the observed bits. Same frozen weight seeds 2401–2403. Half the grid provides random demonstrations. The separate targeted trial fills half the grid while representing every essential combination except one, then reveals one example from that combination. Score both possible answers when the counterfactual function also has K essential bits. Strict requires every remaining affected query and every other matched query to be correct for both functions. Each extra uninformative control gives 50% on affected queries.

| W | K | Training width | Random query | Whole world | Worst seed whole | Reveal query | Strict paired |
|---:|---:|---:|---:|---:|---:|---:|---:|
|6|3|6|98.46|76.49|76.26|90.90|3.01|
|6|3|7|98.66|85.99|85.32|98.01|82.80|
|6|5|6|74.47|0.16|0.12|70.41|1.48|
|6|5|7|75.09|0.35|0.27|78.61|5.30|
|7|3|6|99.65|87.26|86.47|73.81|0|
|7|3|7|99.77|94.39|93.68|85.33|1.36|
|7|5|6|93.89|20.87|20.46|98.36|85.05|
|7|5|7|94.01|24.62|22.17|99.74|94.87|

Adding one irrelevant training axis replicated the original effect. The weakness reappears when there are four irrelevant variables at test (W=7, K=3). Random support has many redundant examples then, but the targeted condition asks one demonstration to determine fifteen remaining variants. No increase in training width made the neural procedure unrestricted.

## Coverage audit and interpretation

Run `python meta_verify.py`. Reload and reproduce every per-world random-support count in the 24 final model/width/task evaluations. Both training banks were checked to contain 16,384 rules with four essential inputs and 16,384 with six. A coordinate is essential when at least one pair of inputs differing only at that coordinate gives different outputs. Only after inference, count how many queries share the values of the hidden relevant inputs with some demonstration. This diagnostic receives the simulator truth. Neither model prediction nor training gets this information.

| Observed / essential bits | Whole coverage of relevant combinations | Mean missing combinations | Queries uncovered | Accuracy covered | Accuracy uncovered |
|---|---:|---:|---:|---:|---:|
|6 / 3|4275/4360|0.019|0.49%|98.95%|40.10%|
|6 / 5|0/4096|7.844|49.03%|99.00%|50.23%|
|7 / 3|7630/7630|0|0%|99.77%|–|
|7 / 5|435/4096|1.878|11.74%|99.73%|50.94%|

Accuracy columns use the seven-input training checkpoints. Random five-input tables leave effectively unpredictable values when a relevant combination is absent. High query accuracy can therefore coexist with poor whole-world scores. Conversely, success on a represented combination means generalization to previously unseen raw inputs through irrelevant changes, not necessarily extrapolation of the underlying computation beyond demonstrated cases.

### Reproducibility

Use the repository Python environment with PyTorch and NumPy. The recorded GPU was an RTX 4060 Laptop GPU running PyTorch 2.11.0+cu128. Run the scripts in report order. Each training command reuses completed checkpoints. Raw per-episode counts and configuration JSON are committed. Model weights and curves remain local. The cleanest short rerun of the final result is below. Use a clean copy without the run directories to regenerate rather than overwrite existing evidence.

```powershell
python meta_replicate.py --train --score
python meta_reveal.py --score
python meta_seven.py --train --score
python meta_final.py --score
python meta_verify.py
python -m unittest -q
```

All benchmarks are synthetic. Rule families and input geometry are deliberately chosen. The number of trials includes equivalent signed and permuted cases, not independent samples of new scientific mechanisms. Different architectures have different inference costs. Exact repetition across devices is not guaranteed.
