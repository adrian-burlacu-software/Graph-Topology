# Discovering command effects from final answers

## Main result

The strongest method learns by comparing how commands behave under different continuations and finding consistent renamings of states and command symbols. It knows neither which memory entries can change nor how many inputs each output may depend on. It assumes repeatable commands and tests a specific kind of reusable symmetry. On 100 fresh randomly generated structured worlds it recovered all held maps. It also worked with opaque state IDs and no register layout. This is a discrete identification result. The neural mixture did not discover reliable recombination on its own.

| Exact held histories across 30 paired worlds | Shared | Experts |
|---|---:|---:|
| Final answers only, direct |2226/8640|2240/8640|
| Final answers only, graph transfer |4582/8640|4859/8640|
| Deterministic constraint, direct |2517/8640|2073/8640|
| Deterministic constraint, graph transfer |8640/8640|7360/8640|

Run `python verify_discovery.py` with local weights to audit all 270 checkpoints against generator truth independently of the identification solver. The saved scores for every checkpoint passed this audit. Mean maximum probabilities are recorded by checkpoint in discovery_runs/verified_confidence.json.

## Protocol

Starting point 85afe15. No supplied route labels, intermediate labels, known number of written or read slots, known operations, or known symbol groups. Each learner sees the same three initial bits, two bags of opaque cues and three final bits as before. Use the complete familiar-command split first. Only the evaluator sees held commands, their answers and the actual one-step maps.

1. Fit arbitrary deterministic functions of the full input state, shared across the two positions. Count compatible latent state labelings before using any simplicity prior. Compare prefix majority as a shortcut.
2. Test whether a shared description of the recovered functions up to permutations of the bits predicts unseen commands. Learn cue dependencies for function and orientation from familiar examples only. Compare a lookup baseline and ablate alignment. Measure exact one-command behavior, changed output sets, input influence and exact two-command accuracy on all held combinations. Report ties or abstentions.
3. Stress with qualitatively different command effects including multiple writes and nonlinear dependencies. Keep the same learner and disjoint compositions. Check new scrambled codebooks and all six exclusion permutations. Audit how performance changes when structural assumptions fail.

This is a finite identification experiment. Reusing the same deterministic function at both positions, observable bit coordinates and a bias toward shared descriptions are assumptions. This does not test unrestricted learning on large memories. Store compact evidence and keep prior results intact.

## Identifying the hidden intermediate step

Run `python discover_eval.py`. Each trial scrambles nine symbols, withholds six of eighteen commands and shuffles all 1,152 training rows. Seeds 14001–14006 pair with all six possible exclusion permutations. Group prefixes by their exact vector of final states across all twelve possible familiar continuations. Different vectors imply distinct intermediate states. When eight distinct vectors occur, there is a bijection to the eight bit patterns. Test all 40,320 assignments by requiring the same command map at step one and two. No distance-to-input or persistence preference enters the fit.

Across all 18 trials, exactly one assignment survived, recovering all 96 familiar command/input transitions per trial. Original commands affect one bit. Mixed commands include an inverted swap, a nonlinear three-input conditional flip and a three-write operation. The negative control uses independent random permutations of the eight states. Prefix majority scored 96/96 on original, 72/96 on mixed and 0–36/96 on random. Identifying a random familiar command says nothing about predicting an independent unseen one. Incomplete grids or fewer than eight distinguishable prefixes cause the current exact solver to abstain.

## Transfer to unseen commands

Run `python discover_transfer.py`. Group recovered maps if one becomes the other under a common permutation of input and output coordinates. Each family is a complete function of all three bits. Search relative coordinate alignments between families, fixing the first as a reference. Keep only facts shared across all observed occurrences of a cue. Require that a cue identifies the family and that the combined orientation constraints reconstruct all familiar behavior. Multiple surviving predictions or no prediction count as failure. The number of families, their effects and which cues name them are inferred. Coordinate reuse and the existence of consistent cue meanings are explicit inductive biases.

| World | Families per trial | Correct held maps | Correct held histories | Nearest lookup histories |
|---|---:|---:|---:|---:|
| Original |3|36/36|1728/1728|594/1728|
| Mixed effects |3|36/36|1728/1728|377/1728|
| Independent random |12|0/36|0/1728|190/1728|

One alignment survived in each structured trial. Both the exact set of coordinates that ever change and the complete 3×3 input influence matrix matched on every held command. An input influences an output if flipping it changes the output for at least one initial state. The independent random trials produced no admissible rules and the learner abstained. Using separate lexicographic canonical orientations without aligning families also abstained on all trials. Nearest lookup votes over familiar maps tied in Hamming distance, breaking ties by smallest output index. Permutations within each world share much of their semantic structure.

## Sparse evidence and previously unseen functions

Run `python discover_stress.py`. Seeds 15001–15030 each receive new cue permutations, exclusion choices and nested random subsets of the familiar answers. In the generated worlds each of three operations is an unrestricted random mapping of eight binary states into eight outputs, sampled with replacement independently for each input. A common coordinate relabeling mechanism is retained. The learner has no access to the sampled tables. The sparse solver finds eight mutually distinguishable prefix rows and merges only unambiguous rows. It filters labelings using any available first-position and second-position evidence, fills missing entries from the other position, checks every observed pair and abstains on unresolved cases.

| Familiar answers | Original | Mixed | Generated |
|---|---:|---:|---:|
|288|17/30|24/30|5/30|
|384|29/30|29/30|20/30|
|576|30/30|30/30|28/30|
|768, 960 or 1152, each|30/30|30/30|28/30|

Success requires all 288 held two-command histories exact. All failed trials abstained. No returned held map was wrong. Generated seeds 15005 and 15025 expose seven observable prefix classes even on the full grid. The eight-anchor algorithm cannot handle them. This is a solver limitation until identifiability is checked separately.

## Were the seven-class failures ambiguous?

Run `python discover_recheck.py`. For complete grids with seven classes assign distinct representative states to each class. The eighth physical state is either unused as an intermediate or shares one of seven signatures. In the first case each prefix has exactly one possible output. In the second, the signatures determine all eight states' outgoing transitions. Test each assignment against the supplied answers and deduplicate full maps.

Both failures had a unique solution. On a separate 100 generated worlds (16001–16100), 96 had eight classes and four had seven. All 100 recovered all 12 familiar maps, all six held maps, all held changed-coordinate sets and influence matrices, and all 28,800 held two-command answers. This result uses a complete familiar grid. It does not repair the sparse solver at reduced coverage.

## Hiding the state layout

Run `python audit_symmetry.py`. Use a fresh arbitrary bijection of the eight states for initial and final observations. The familiar-grid solver sees integer state IDs. Replace the coordinate model by a search over all 40,320 permutations of those IDs. Each candidate relabels both sides of each familiar map. Keep transformations that map at least half the familiar maps onto other familiar maps, move some outside the set, and imply a unique consistent symbol relabeling from incidence across the matched commands. Transfer transformed maps to new commands. Require agreement among the highest-support predictions for a query. No held inputs are used to learn relabelings.

Seeds 17001–17020 per family. The coordinate model abstained throughout. The permutation learner solved all 60 structured trials across original, mixed and generated worlds, all 360 held maps and 17,280 held pair histories. It abstained in all 20 independent-random controls. State relabeling hides any physical meaning of observed bit flips. We measure the complete input/output behavior here, without claiming discovery of a unique physical wiring diagram.

## Transfer beyond register worlds

Run `python discover_cycle.py`. Eight atomic states have a hidden random cyclic order. Each command combines two shuffled symbols from a twelve-symbol alphabet. Four independent random functions are shifted around the cycle. Each position withholds one function, each function is withheld twice. The learner receives neither the cycle nor position information. Only the input width parsing changed. For 30 seeds 18001–18030, the same symmetry learner recovered every held map at 1,152, 2,304 and 4,608 training rows, including all 15,360 held histories per budget. With four independent families of unrelated functions it abstained everywhere. It also abstained everywhere when just one family was independent. The global consistency check discards useful partial structure.

## Selective transfer

Run `python discover_local.py`. Restrict symmetry checks to symbols actually present in the matched commands. Any prediction requiring an unsupported symbol is excluded. On new seeds 19001–19030 with just 1,152 training rows, the original global method returned no maps on the partially structured cycles. The restricted method recovered all 180 held structured maps and declined all 60 independent maps. It got 8,640/15,360 held histories right counting abstentions as failures, exactly the histories containing two structured commands. It preserved all 240/240 held maps on fully structured cycles and abstained on all 240 independent controls. This does not guarantee safe rejection when exceptions are hidden exclusively in the test set.

## Removing factorial enumeration

Run `python discover_scale.py`. Group prefixes as before. Try each possible identity for one representative. Propagate its forced assignments across every second command, rejecting conflicts. This implementation requires reachability from the anchor. To discover symmetries, match ordered pairs of command graphs by joint incoming degrees, then iteratively distinguish vertices by their colored successors and predecessors. Keep only uniquely labeled pairs and validate the resulting permutations on all familiar commands. This stage uses no exhaustive state permutation list. The data generator applies a hidden permutation of order eight, with several disjoint cycles for larger sizes. Only the observations and cue vectors enter fitting.

| States | Familiar rows | Median assignment ms | Median symmetry ms | Shared maps exact |
|---:|---:|---:|---:|---:|
|8|4608|0.33|17.84|80/80|
|16|9216|0.63|29.41|80/80|
|32|18432|1.24|52.99|80/80|
|64|36864|3.04|107.32|80/80|
|128|73728|6.80|241.52|80/80|

Ten worlds per size and condition (20001–20010). Timings are CPU fits on the fully shared condition, excluding generation. With three shared families the solver recovered 60/60 predictable maps and abstained on all 20 unrelated maps per size. Fully unrelated controls had no transfers. The full 128-state structured trials included 81,920 held histories. These settings use complete tables and random functions with distinctive graph structure. Replaying the original and mixed scrambled worlds revealed an important failure under greater symmetry, investigated next.

## Symmetric graphs

Run `python discover_mark.py`. Hold the familiar-map solver fixed to complete-grid identification and replay seeds 17001–17020. The unmarked graph comparison returned no maps on original and mixed worlds because pairs lacked unique vertex colors. Retry unresolved pairs by temporarily marking each vertex in turn and retaining only proposed relabelings validated by actual map agreement. This supplies no state labels.

| World | Plain correct / 120 | Marked correct / 120 | Mean plain / marked ms |
|---|---:|---:|---:|
| Original |0|120|2.98 / 31.26|
| Mixed |0|120|2.05 / 51.01|
| Generated |120|120|4.47 / 5.20|
| Independent |0|0|2.03 / 30.40|

All failures abstained. Marking is a targeted fallback and can be costly. The large random-function results use unmarked matching.

## Neural control from final answers only

Run `python discover_neural.py --train`. Seeds 21001–21005 per scrambled world. Train a full 8×8 categorical transition for each command. For each of 800 full-batch AdamW updates (0.04), optimize the log probability of observed two-command answers under matrix composition. Compare 768 independent logits, a 952-parameter shared cue network and an 888-parameter soft mixture of twelve logit matrices. All see only the 1,152 familiar answers. Direct transfer hardens the inferred map of each novel cue. Lookup has no direct route for novel cues. Graph transfer runs marked matching only on hardened familiar predictions.

| World | Arm | Familiar one-step entries / 480 | Direct held histories / 1440 | Graph held / 1440 |
|---|---|---:|---:|---:|
|Original|Lookup|339|–|864|
|Original|Shared|154|468|310|
|Original|Experts|127|480|322|
|Mixed|Lookup|347|–|864|
|Mixed|Shared|188|288|720|
|Mixed|Experts|192|303|576|
|Generated|Lookup|480|–|1440|
|Generated|Shared|474|337|1280|
|Generated|Experts|478|391|1280|

Training averaged 0.30–0.48 seconds per checkpoint on one CPU thread. The symbolic solver is used as a scoring reference after predictions are complete. Direct generalization remains poor even when the familiar command maps are nearly perfect. Some wrong maps yield incorrect graph transfers, so abstention on independent random controls does not imply reliable rejection of fitting errors.

## Associativity as an auxiliary loss

Run `python discover_assoc.py --train`. With unknown one-step stochastic matrices P and observed two-step matrices M, train on the original loss plus four times the mean squared output-vector distance between P(a) M(b,c) and M(a,b) P(c). These are two ways to process the same three commands. No three-command labels enter training. All 800 optimization steps remain paired, but the constraint increases training to 1.26–1.54 seconds per fit.

On fresh seeds 22001–22005, familiar one-step matches out of 480 were as follows.

| World | Lookup plain → auxiliary | Shared plain → auxiliary | Expert plain → auxiliary |
|---|---:|---:|---:|
| Original |376 → 480|325 → 480|211 → 480|
| Mixed |116 → 192|238 → 42|286 → 55|
| Generated |480 → 480|480 → 480|480 → 480|

Graph transfer passed all 1440 held histories for each assisted arm on original and generated data. Direct expert transfer got 530 and 322 respectively. On mixed data all commands are permutations, so uniform stochastic rows satisfy the auxiliary constraint too. On the first cohort the five assisted shared and five expert models all had mean maximum next-state probability 0.125 to three decimals. The competing solution is a real failure of this soft loss.

## Deterministic consistency

Run `python discover_discrete.py --train`. This replaces the soft associativity penalty with an allowed-output mask computed from the same raw two-step answers. In P(a) M(b,c) = M(a,b) P(c), consider an output j of M(b,c). If j has no preimage, the corresponding indicator on the right is zero. If it has just one preimage i, the right indicator equals the unknown left indicator for i. Close these equalities transitively. Two equivalent indicators for different outputs of the same deterministic row must both be zero. When only one output remains, force it and propagate its consequences. This is a general determinism constraint and requires no knowledge of memory effects. Add negative log mass on the allowed set to the original loss, same training draws, architecture and optimizer steps.

Across the original, mixed and generated suites with both cohorts (30 worlds), every one of 2,880 familiar entries reduced to one allowed choice before training. This means the logic procedure has already identified the familiar maps. The neural models are being trained with derived supervision. Graph transfer receives their actual predicted maps only.

| Arm | Correct familiar entries | Direct held histories | Graph held histories | Mean fit seconds |
|---|---:|---:|---:|---:|
| Lookup |2880/2880|–|8640/8640|0.38|
| Shared |2880/2880|2517/8640|8640/8640|0.54|
| Experts |2850/2880|2073/8640|7360/8640|0.51|

Fit times include constraint extraction, exclude post-fit graph matching. The shared and lookup models transferred all 180 held maps. Experts transferred 156 and abstained on 24. Tests include 50 unrelated random map systems where elimination must preserve the correct answer, and a repeated command whose square is identity, where both identity and swap must remain possible.

## Conclusion

The experiments establish behavioral discovery for these deterministic worlds. Neither the solver nor the neural arms receive known read/write rules, operator types, cue roles or intermediate answers. A discrete algorithm inferred command maps and reusable relabelings even on opaque atomic states. Neural networks alone remained unreliable on held compositions. The shared network with derived supervision and graph transfer matched the direct solver. The extra expert machinery gave no demonstrated benefit.

The method assumes finite observed state IDs, stationary deterministic commands and sufficient observations. Transfer requires repeated structure under joint relabelings of symbols and states. Two worlds can agree on all familiar commands and differ on an unseen one, so no finite familiar-only audit can rule out a hidden exception. Unrelated commands usually trigger abstention here. The full-grid solver is sensitive to missing rows and noise, and the graph matcher can miss valid symmetries. Timing comparisons are descriptive local measurements.

Run `python -m unittest -q` for the regression suite. The commands in each section run in order from the repository root. Saved JSON is reused. For a full rerun use a clean copy without discovery_runs, discovery_neural, discovery_assoc and discovery_discrete, preserving the original evidence. Checkpoints remain local.
