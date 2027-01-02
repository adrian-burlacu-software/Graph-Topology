# Can learned state transitions replace attention?

**Latest experiment** — [Missing outcomes and hidden relationships](RELATIONS.md). Frozen neural pair attention reached 78.95% on new fixed changes when a related example was present and 50.34% when absent. It reached about 60% with the example present under new context and swap rules. Resetting the learned comparison projection showed how much the result depended on the initial similarity bias.

**Previous experiment** — [Frozen neural rule induction](META.md). After training on four- and six-variable rules, a neural network solved every remaining input in 85.99% of all 4,360 three-variable worlds with 32 demonstrations. On random five-variable rules, accuracy was 99.00% for represented combinations and 50.23% for absent ones. No symbolic solver or test-time optimization.

**Previous experiment** — [Discovering command effects](DISCOVERY.md). The learner recovered command behavior from two-command answers without known read or write rules. A discrete symmetry search recombined commands even when all state labels were scrambled. Direct neural expert predictions reached 25.93% on held histories. With deterministic constraints and graph transfer the shared model reached 100% in the same finite worlds.

**Previous experiment** — [Learning control from opaque commands](ROUTING.md). On five new splits with incomplete training histories, learned experts averaged 60.56% exact recall on withheld command pairs versus 53.26% for a routed shared model. A discrete estimator inferred the routing from the same raw observations and final answers. With those routes both neural cells reached 100%. This depends on known locality and fixed symbol roles.

**Previous experiments** — [Learning local updates](SLOTS.md) and [compiling frozen models](COMPILED.md). With explicit slot routing, three small networks learned all 48 ordered updates from final answers. Weight-based calibration kept the routed GRU accurate for 1,024 operations across 32 slots. A shared feed-forward model matched the experts without calibration. The [verified skip experiments](SKIPPING.md) separate safe decisions from unverified generalization.

**Earlier experiment** — [Learning from predicted consequences](FUTURES.md). Without privileged state labels, matching nine self-predicted outcomes raised five-path accuracy from 87.65% to 91.85% on three fresh seeds. Performance at 128 updates varied sharply. Run python future_repeat.py to read the replication.

**Previous experiment** — [Reusing a computed state](REUSE.md). A two-stage conditional update trained to align equivalent memories solved every sampled five-path case in three fresh runs. The same architecture with ordinary answer supervision averaged 84.20%. Alignment uses extra state-equivalence information during training. At 128 random links accuracy fell to 79.17%. Run python reuse_repeat.py and python reuse_stress.py for saved results.

**Earlier experiment** — [Linked conditional operations](LINKED.md). On two withheld B → A → C chains, signed tanh answered all three queries correctly on 79.86% of histories, GRU on 71.25% and transformer on 50.12%. The GRU led on familiar pairs. All three struggled at sixteen links. Run python linked_eval.py and python linked_probe.py for saved results.

**Previous experiment** — [Three registers with the query revealed last](MEMORY.md). The tuned GRU led on complete recall at four operations per register (97.61% vs 90.89%). Signed tanh led at sixteen independent operations per register (71.91% vs 55.61%), with substantial seed variation. Run python memory_eval.py --root delayed_confirm to inspect saved results.

## Earlier single-register experiment

The **signed tanh transition** reached 99.98% on four-operation sequences with an unseen pair, alongside 99.86% for the GRU. On fresh sequences of 128 independently sampled operations it averaged 98.05% versus 48.22% for the GRU across ten paired seeds. Both trained on at most four operations. The GRU was faster.

Read [the follow-up](FOLLOWUP.md) for the mechanism tests, failures, replication commands and limits. Run python compare.py and python distance.py to inspect the saved summaries without training. Checkpoints and per-step curves stay local.

## Original baseline

**The GRU was the strongest original model.** The learned stochastic transition model solved the held-out task in one run but failed to reproduce that result in the other two. Its average advantage over the transformer is exploratory. The results do not establish superiority or novelty.

Each model tracks a corrected two-bit register through unrelated events and conditional bit operations. The central test introduces an ordered pair of operations excluded from training. See DESIGN.md for the literature review, generator, model equations, operation counts and limitations.

## Four operations after the correction

Percentages are means over seeds 11, 22 and 33. The ± values give sample standard deviations across training runs. Every condition has 4,096 generated examples shared across models and seeds. Chance is 25%.

| Model | Familiar pairs | Unseen pair | Extra noise | Both facts | Selection |
|---|---:|---:|---:|---:|---:|
| GRU | 99.98 | 99.78 ± 0.20 | 85.82 | 99.53 | 99.56 |
| Transition | 76.75 | 70.52 ± 25.76 | 70.00 | 53.34 | 86.52 |
| Gated transition | 63.35 | 54.01 ± 36.73 | 53.82 | 40.79 | 89.27 |
| Transformer | 76.71 | 52.03 ± 1.82 | 26.28 | 29.08 | 68.47 |
| Overwrite | 29.22 | 26.29 ± 2.58 | 26.12 | 3.32 | 28.46 |

The last three columns use the unseen-pair set. Extra noise inserts eight unrelated events into the same sequences, also testing longer lengths. Both facts requires correct answers before and after modifying the corrected write. Selection requires a prediction change on that edit and invariance to separate edits of the stale write and distractor opcodes. It measures behavior, not internal attribution or correctness. The paired edits keep the two writes distinct.

## Interpretation

* Transition scored 59.2%, 52.4% and 100% on unseen pairs, versus 51.4%, 54.1% and 50.6% for the transformer. The mean gap depends heavily on seed 33. Overwrite performed near chance, suggesting that state-specific updates matter under this budget.
* The identity gate was added after observing slow early training, alongside the GRU control. It preserved more state but was unreliable. After 12 unrelated events the mean pairwise total variation distance between initially distinct basis states was 0.87–0.99 for gated and 0.72–0.85 for plain transitions (1 means fully distinguishable). This diagnostic averages all state pairs, including rarely used states. Retention alone cannot explain the failures. Two plain runs also struggled on familiar pairs, consistent with optimization difficulties.
* The transformer fell from 96.65% to 76.71% on familiar sequences going from three to four operations. Its gradient norm exceeded the clipping threshold on 57% of updates. A shared learning rate may disadvantage it. Extra noise also extrapolates beyond trained positions. The GRU nearly solved the original task and was fastest at inference here.

## Reproduce

Tested with Python 3.14, NumPy 2.5.2 and PyTorch 2.11.0+cu128 on an RTX 4060 Laptop GPU. CPU fallback is automatic. GPU runs may vary. Use an environment with PyTorch and NumPy installed.

```powershell
python -m unittest -v
python report.py
python train.py --root repeat
python train.py --root repeat --models gated gru
python evaluate.py --root repeat
python report.py repeat
```

The original runs used the default root runs for both training commands and evaluation. Git includes the config and evaluation JSON files. Training also writes model.pt and curve.csv locally. To rerun diagnose.py or trace_state.py on a fresh checkout, train with the default runs directory first or use python trace_state.py repeat for the alternate directory. Re-evaluating the original checkpoints with python evaluate.py replaces their metrics including timings. The diagnostic reads the original checkpoints. The report includes all depths, variability, training accuracy over the last 100 batches, clipping frequency, elapsed training seconds, peak allocated CUDA MiB and milliseconds per 256 examples (100 synchronized-batch timing loop iterations after 10 warmups, synchronization at loop boundaries). Timing is indicative and fluctuates with laptop load.

All models received 3,000 AdamW updates of 256 examples, learning rate 0.003, default weight decay 0.01, gradient clipping at 1 and no dropout. The maximum training depth increases by one every 375 steps until four, cycling through available depths. The generator is independently seeded to replay identical batches. Final checkpoints only. Parameter counts range from 9,112 to 10,204. Equal update budgets do not imply equal compute.

**Next experiment.** Repeat with ten fresh paired seeds and a validation-only learning rate sweep of identical size per model. Keep the GRU as the benchmark. Measure accuracy by depth and decoded state after each event to locate the first failing transition. Then vary overwrite positions and delay the query to test whether the same mechanism can manage several facts.







