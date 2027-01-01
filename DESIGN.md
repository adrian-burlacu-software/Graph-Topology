# Conditional state transitions

## What prior work establishes

[Vaswani et al.](https://arxiv.org/abs/1706.03762) mix token representations using learned query/key similarities and values. [Liu et al.](https://www.microsoft.com/en-us/research/publication/transformers-learn-shortcuts-to-automata/) show that transformers can compose automaton transitions hierarchically. A high score alone cannot identify a serial algorithm.

[State-regularized RNNs](https://arxiv.org/abs/1901.08817) learn transitions among finite states. [Neural Production Systems](https://arxiv.org/abs/2103.01937) bind learned rule templates to objects. [Differentiable inductive logic programming](https://arxiv.org/abs/1711.04574) learns explanatory clauses from noisy examples. [Neural Turing Machines](https://arxiv.org/abs/1410.5401) learn memory access, and [Adaptive Computation Time](https://arxiv.org/abs/1603.08983) learns how many updates to perform. These are substantial precedents. We claim no new computational principle. The experiment isolates whether conditioning each update on a learned source state helps under controlled recombination and noisy edits.

## Protocol

Three registers have four possible values each. Pick one query uniformly. Its stream contains a stale SET, a different SET, then 1–4 operations. Codes 0 and 1 toggle the low and high bit respectively. Code 2 toggles low if high is set. Code 3 toggles high if low is set. Codes 4–7 set a value. Interleave four random events on the other registers. All models see exactly three concatenated one-hot fields per event (query, address, opcode). Only the final four-way class supervises learning. Neither equality, bit structure, operation semantics, write positions nor intermediate labels are supplied.

For successive target operations a,b exclude (b−a) mod 4 = 1 in training. Each new-combination case inserts exactly one such pair at a uniformly chosen boundary. The split concerns the queried subsequence only. Individual operations and every position remain familiar. All four updates are permutations, so changing the corrected value always changes the answer. Random guessing averages 25%. A model that guesses the most probable result given a subset of operations can exceed chance.

## Computation

For each event x, a two-layer GELU network emits a 12 by 12 row-softmax matrix M(x). A learned initial probability vector evolves as h' = h M(x). Each source row defines an event-conditioned rule. The current mass selects how much that rule contributes. A linear classifier reads the final distribution. The latent mixture can express ambiguity but has no calibration guarantee. The query supplies the goal, the input stream supplies facts, and the recurrent vector is the entire working memory. There is no separate random-access store.

* **Transition** uses the matrix directly. **Gated** interpolates it with identity using one learned event-dependent sigmoid. Both evaluate all rows at every step.
* **Overwrite** interpolates the state with an event-only distribution. It removes source-specific destinations and widens/deepens the event network to approximate the same parameter count.
* **Transformer** uses two full self-attention blocks, width 24, four heads, sinusoidal positions, feed-forward width 48 and final-position readout. **GRU** uses 48 hidden units.

At ten events the matrix models generate 1,440 transition entries and execute ten serial vector-matrix products (1,440 multiply-accumulates excluding generation). The transformer computes 800 head-specific pair scores in two parallel layers, plus value aggregation and projections. GRU and overwrite each take ten serial recurrent steps. These counts measure different operations. All models process all events. The gate does not save FLOPs.

## Boundaries

Gradient descent creates and modifies soft mappings within a fixed bank. There is no explicit rule insertion, deletion, online weight adaptation, learned halting or test-time search. A follow-up could split a heavily used row with high held-out residual error, regularize row usage and prune redundant rows using validation loss, comparing against a fixed bank with identical maximum capacity. Test on independent streams after freezing the policy. Only pursue this if the fixed bank shows a capacity bottleneck.

Stale writes are always first and the query is known throughout. A model can discard other registers immediately. A stronger test would vary overwrite count and location and reveal the query last, forcing retention of several facts. No existing Graph Topology storage or language modules are needed for this isolated task.

