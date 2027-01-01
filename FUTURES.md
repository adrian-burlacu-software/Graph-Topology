# Can predicted consequences replace state labels?

## Primary test

Use the two-stage model with 9,832 parameters, the linked task, and the same three seeds 401–403 as the previous replication. Keep the 4,000 batches of 256 programs, one ordinary queried answer per program, optimizer and learning rate fixed. The previous answer-only and simulator-aligned checkpoints are paired references. The principal comparison is self versus answer-only on five paths to a common memory, followed by a withheld continuation. No checkpoint selection.

After 1,000 answer-only steps, compare two hidden vectors per program: one after its SETs and one after its last operation. Sample three shared hypothetical continuations per batch. For each register, choose a random order of the two remaining addresses, apply action 4 along the first edge, then action 4 or 5 along the second, and query the destination. The initial action 4 ensures that neither held-out pair (4,6) or (6,5) appears, including across the history boundary. Training histories still have at most four operations. The hypothetical branches can reach six.

* **Self** uses the model's own three predicted answers, detached from gradient computation. It groups vectors with identical predictions and adds their within-group variance to the original answer loss. It never requests an extra answer from the environment. The training task still supplies a single ordinary answer. This is self-generated grouping, not unsupervised task learning.
* **Observed** substitutes three actual answers from the environment for each hidden vector. The trainer only sees the grouping. This costs six additional observations per program after warm-up. It checks the effect of replacing guesses with actual outcomes. It is not a matched-label comparison.
* **Earlier references** use either only the ordinary answer or the simulator's full state equality directly. The latter used the penalty from the beginning. All models use identical inference code.

A random sample of three questions can merge different states. A model can also predict the same wrong answer across histories. Report exact correctness separately from agreement. Use fresh test draws shared across every method. Freeze weights before diagnostic access to true state labels.

```powershell
python -m unittest -q
python futures.py
```

