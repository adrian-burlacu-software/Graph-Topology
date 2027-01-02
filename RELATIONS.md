# Can a frozen network use evidence for a genuinely missing outcome?

The previous random-table test left many queries unidentifiable. This test separates that information limit from failure to infer an available relation. The only learner inputs are 32 raw six-bit demonstrations, their binary labels and a query. No supplied graph, transformation labels, solver, fitted test parameters or inference-time search.

## Main finding

The best network scored **64.82% overall** on 12,288 previously unseen fixed-transformation worlds, averaged across three training seeds. The query’s related demonstration was present in 6,220 of them. Accuracy was **78.95% with that evidence** and **50.34% without it**. Context-dependent transformations and coordinate swaps gave about 60% even with the evidence. Initializing attention to favor close matching relations was critical. This establishes some transfer within a structural prior, without showing that a neural network can discover the comparison procedure itself.

## Protocol before training

Each world pairs every input with another by changing an unknown nonempty subset of its six bits. A fresh random answer is drawn for each pair. The two members agree or disagree according to a single hidden convention chosen per world. Exclude accidental extra symmetries when constructing the banks. This ensures a unique generating relation. Use training subsets of size one through three and reserve sizes four through six. Randomize all signs and demonstration ordering. Compare a standard raw Transformer with a neural relation model. Its prior is to compare pairs of examples using a shared representation and attention. It receives no indication which comparisons matter. Ablate the representation. Use three paired seeds, fresh worlds, 32 demonstrations and a single query target per training episode.

Primary measure is exact binary query accuracy when the partner of a withheld query appears among uniformly drawn demonstrations. Separately report answers with absent partners, where unobserved values are random. Record performance with label pairings destroyed, on independent random tables, and with one informative demonstration label inverted. Flipping the query partner and the query together preserves the generative relationship. Preserve per-seed scores, costs and failures. Recheck a separate family of transformations after initial results. This is finite relational induction with a known input format. It cannot establish arbitrary program discovery.

## First implementation

Run `python -u relation_train.py` then `python -u relation_eval.py --score`. Generate 32,768 worlds unique up to output inversion. Each seed uses the same shuffled 153,600 training episodes for all three models. Demonstrations are uniform samples without replacement, and the query is a different input. No support is forced to contain the partner. The first 2,000 batches use AdamW at 0.003 then 400 at 0.0006. Weights and curves are local.

The Transformer consumes raw demonstration tokens and one query token. Each relation network computes keys for all 496 unordered support pairs and a candidate vector for each query-to-example pair. The relative version embeds signed coordinate equality with a learned projection. The raw version learns from concatenated inputs in both orders. Learned attention aggregates embeddings of the two answers. A neural head scores and combines all candidates. No partner lookup, graph or operation identity is given. This is a stronger pair-comparison prior than the Transformer. Evaluation uses 4,096 paired new worlds per distance. Flipping one partner label and the correct query label together gives a counterfactual pair. A placebo flips a nonpartner. Same and opposite are scoring strata only.

## Attention diagnostic and next comparison

On seed 2501, preliminary attention to support pairs that have the same coordinate agreement pattern as a query-candidate pair was near their frequency. This is a scoring diagnostic only. Test a continuous cosine similarity kernel with trainable inverse bandwidth initialized at one or 24, paired relative encoders and identical training schedule. Add a learned per-coordinate alternative that receives raw ordered scalar pairs, embeds them with a shared MLP, symmetrizes and centers the four embeddings, then concatenates them. Its initial inverse bandwidth is 24. No operation labels or grouping targets are supplied. This inductive bias deliberately favors matching similar relations. The same test families are developmental once inspected. Use new transformations for a separate confirmation.

## First results and confirmation plan

Across available-partner queries with previously unseen transformation sizes 4–6, mean accuracy was 49.71% Transformer, 51.55% relative and 51.51% raw. Inverting the informative label changed 0/10.14/10.98% of answers respectively. A nonpartner inversion changed 0/11.17/12.17%. The raw and relative models scored similarly after destroying label alignment. This is a failure to identify useful evidence.

For confirmation, freeze all models and evaluate `python relation_confirm.py`. In split worlds an unknown context bit selects one of two disjoint two-coordinate changes. In swap worlds two coordinates exchange values and a third always flips. Independent random pairings provide a negative control. Each world has one global answer convention. Exclude every table admitting any constant bit-change relation, even accidentally. Each family has 2,048 new worlds shared across checkpoints. No new examples for training.

## Follow-up diagnostic plan

Run `python relation_diag.py` and `python relation_probe.py`. Measure attention mass on support pairs exhibiting a matching change pattern for the first candidate and rank of the actual query partner under the final learned gate. For an independent 1,536 worlds, ensure the partner is present at all support sizes and randomly ordered, adding only other evidence from 16 to 32 to 48. Compare trained scores to initialization and to resetting only the projection or both projection and inverse bandwidth while retaining the learned value and decision layers. Reset controls are distinct copies, never test-time optimization. The neural network is trained only at 32 shots.

## Frozen neural results

Run `python -u relation_kernel.py --train --score`, `python relation_diag.py`, `python relation_probe.py`, `python relation_confirm.py`, then `python relation_summary.py`. The two learned comparison models use 5,823 parameters for projected equality (wide and narrow) and 5,767 for learned channels. All 18 checkpoints used identical training worlds per seed (32,445–32,457 distinct tables seen). All 24,576 original test worlds and 6,144 confirmation worlds passed the training overlap screen up to output inversion.

| Available partner | Familiar changes | Unseen 4–6 | Worst seed 4–6 | Context split | Swap | Random pairs |
|---|---:|---:|---:|---:|---:|---:|
| Transformer |49.78|49.71|49.13|50.18|50.67|49.97|
| Relative sigmoid |51.38|51.55|49.57|50.47|50.80|50.38|
| Raw sigmoid |52.06|51.51|50.61|51.37|51.76|51.14|
| Wide cosine |50.91|50.89|49.13|50.63|51.59|50.03|
| Narrow cosine |87.18|78.95|76.37|60.71|60.07|50.03|
| Learned channel cosine |74.69|71.17|65.32|59.90|61.05|49.18|

The primary scores are conditional. With 32 of 63 possible demonstrations, roughly half include the partner. On unseen changes 4–6 the narrow model scored 50.34% without the partner, 49.98% after label shuffling and 49.26% on independent labels. Correct answers in both members of the partner flip intervention reached 58.83%, with flips on 59.77% of informative and 19.38% of placebo interventions. The narrow model favors opposite conventions (84.34% versus 73.55%). It falls to 66.78% when all six bits change. In confirmation only 26.60% of context and swap interventions had both answers correct.

## Where the benefit comes from

On a separate attention audit, matching comparisons comprise 1.53% of evidence pairs. Mean mass was 1.54% raw, 2.27% relative sigmoid, 6.13% wide, 97.14% narrow and 95.78% learned channel. Top candidate matched the actual partner in only 43.48% of available cases for narrow and 38.80% for channel. This is not reliable discrete recovery.

| Model | Initial | 16 | 32 | 48 | Reset projection at 32 | Reset projection and scale |
|---|---:|---:|---:|---:|---:|---:|
| Narrow |51.71|66.08|84.38|86.89|86.46|86.57|
| Channel |51.17|62.80|68.60|71.40|58.44|58.90|
| Wide |50.39|49.57|51.28|50.15|51.28|50.95|

The probe samples hidden subsets uniformly across the union of sizes 4–6, so most have size four. The primary table draws equally many worlds per size. Resetting the narrow encoder did not hurt. The useful similarity structure is largely present at initialization. The trained layers that use the evidence are necessary. Learning the channel encoder helped, with no evidence it had recovered a unique abstract algorithm.

## Additional intervention

Hold fixed the query, all demonstration inputs, the partner's label and the number of positive demonstrations. Change other labels to imply the opposite convention in the same world structure. Measure correctness on both versions to distinguish inference of the convention from copying the partner or responding to label counts.

## Changing the answer convention while keeping the partner fixed

Run `python relation_twin.py`. Each of 2,048 new trials per family contains eight completed pairs plus sixteen singletons including the query partner. Four complete pairs initially have two positives each and four have two negatives. Change one member of each completed pair, switching from same to opposite answers. Demonstration inputs, total label counts, the partner label and the query stay fixed. All queries now require the opposite answer. This is a designed paired challenge and differs from the original uniform support distribution. Score both versions per query across three seeds.

| Model | Both correct, larger fixed changes | Both, context split | Both, swap | Both, random control |
|---|---:|---:|---:|---:|
| Transformer |0|0|0|0|
| Relative sigmoid |1.53|1.38|1.17|1.30|
| Raw sigmoid |1.68|2.05|2.07|1.92|
| Wide cosine |0.15|0.15|0.23|0.16|
| Narrow cosine |74.15|37.79|36.96|21.96|
| Learned channel |46.22|35.16|38.43|21.42|

Pair success is sensitive to whether the network changes its prediction at all. For narrow, on larger fixed changes 74.15% were right on both and 0.88% wrong on both. For split the rates were 37.79% versus 13.33%, swap 36.96% versus 14.13%, random 21.96% versus 21.61%. A constant predictor always scores zero on both-right and both-wrong and half on individual queries. Random pairs have no reliable asymmetry. The controlled effect shows that the model uses evidence beyond a single label or the positive count.

## Decision and replication

A frozen neural model can infer how to use related examples without the supplied input graph, given a strong prior for pair comparison. It is not a general procedure for choosing its own representation. When the best comparison itself changes with context, performance drops sharply. Learning how to form and condition the comparison, and recognizing when the demonstrations do not support it, remain open problems. The generator and audit use the known rules solely to construct and evaluate episodes. There is no symbolic solver at inference. The family and support shape remain synthetic and fixed.

Reproduce in the repository using PyTorch and NumPy. Weights and curves are local. Scripts reuse completed checkpoints and JSON. Use a fresh copy without relation_runs for an independent rerun.

```powershell
python relation_train.py
python relation_eval.py --score
python relation_kernel.py --train --score
python relation_diag.py
python relation_probe.py
python relation_confirm.py
python relation_twin.py
python relation_summary.py
python -m unittest -q
```
