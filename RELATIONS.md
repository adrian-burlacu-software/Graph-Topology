# Can a frozen network use evidence for a genuinely missing outcome?

The previous random-table test left many queries unidentifiable. This test separates that information limit from failure to infer an available relation. The only learner inputs are 32 raw six-bit demonstrations, their binary labels and a query. No supplied graph, transformation labels, solver, fitted test parameters or inference-time search.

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
