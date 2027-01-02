# Learning comparisons when a rule depends on context

Resume with `python -u context_train.py` from the repository root. Finished models are skipped. A partial seed restarts from its deterministic initialization. Checkpoints and curves stay local.

Freeze three paired seeds after 2,400 updates of 64 episodes. Each sees the same mixed bank of 32,768 worlds, half ordinary one-to-three bit changes and half single-bit changes selected by another hidden bit. Only the answer loss is supervised. Support is uniformly sampled without replacement, including trials where the relevant evidence is missing.

Compare the prior product encoder, Transformer and an exchangeable learned distance between unordered scalar pairs. Each of three distances starts equal. The network gets pair structure, coordinate alignment and additive distance across coordinates. It must learn which pairs to treat as alike. No solver or hidden masks enter inference.

Test fresh local, larger constant changes, disjoint two-bit split, swap, parity-controlled, four-way and random matchings. Report partner present and absent separately, pooled accuracy, worst seed and label interventions. Inspect the three distances. The primary comparison is learned versus product on held context families. Random matching is a negative control.
