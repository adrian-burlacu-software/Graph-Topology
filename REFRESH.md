# Seed 603 and accumulated error

Checkpoint on experiment/conditional-transitions. Resume with the following commands. Training skips completed checkpoints. The evaluation uses identical weights, histories and questions within each pair.

```powershell
python failure603.py --score
python refresh_train.py
python refresh.py --score
python -m unittest -q
```

If interrupted, finish the commands above, compare fresh seeds 701–703 at 128 links, and save the findings with the compact JSON files. Only final weights and per-batch training curves were saved for seeds 601–605. No historical weights exist for a training-time replay.

The original replay checks all five published scores against the standard evaluation path. Prefix diagnosis uses cached rules and separate query reads. Seed 605 had one additional correct result out of 2,048 in this alternate computation. All other scores matched. Use original inference for the final paired comparison.

**Intervention.** After every two links, read all three predicted values and use those values alone as the three initialization tokens for the next chunk. The one-link version is a secondary diagnostic. No true state or correct answer is provided during the rollout. This explicitly uses knowledge of the three-register input and output format. It adds reads, discrete decisions and writes, so it tests the effect of interrupting hidden-state propagation under extra computation. It is not a free change to the original architecture.

Development uses seeds 601–605 and the same 2,048 histories as the previous 128-link test. The 64-link measurement here uses their prefixes. Fresh training seeds 701–703 share 2,048 new histories. The primary outcome is 128-link complete recall with a two-link interval versus no refresh. Record both rescues and newly introduced errors.

