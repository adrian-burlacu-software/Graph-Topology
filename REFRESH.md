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


## Findings

Seed 603 failed to preserve a bystander register. From (0,3,0), operation 5 from register 1 to 2 should produce (0,3,2). Instead it decoded (2,3,2). This is the first failing case in enumeration order. All 6,912 combinations of starting triple, SET order and single directed update were checked. Seed 603 decoded every initial triple correctly but missed 16 after one update. Seeds 601, 602, 604 and 605 missed none. The test measures transition and readout together.

Over the original random histories seed 603 was already at 98.83% after two links, 91.16% after four and 35.45% after sixteen. The median first wrong answer occurred at ten links. For every other development seed more than half of histories stayed correct throughout. Training accuracy in steps 251–500 was 84.0% for 603 but only 77.9% for eventual success 604. Early training accuracy alone would not have isolated the failure.

At 128 links seed 603 rose from 1.71% to 49.85% with refresh every two links and 68.36% every link. The latter rescued 1,374 cases but lost nine that originally ended correctly. Weights and grouping were frozen. This implicates accumulated path dependence alongside the local errors. Final grouping precision/recall was 79.73%/83.54% despite theoretically sufficient triples on 28 of 30 refreshes. The grouping errors could be either a cause or a symptom of poor transitions. This intervention does not establish causality during training.

## Fresh paired results

Percent of histories with every answer correct at 128 links.

| Seed | Single-update errors | Original | Every two | Every one |
|---|---:|---:|---:|---:|
| 701 | 0 | 64.79 | 100 | 100 |
| 702 | 0 | 85.21 | 100 | 100 |
| 703 | 3 | 1.17 | 57.03 | 93.21 |
| Mean ± sample SD | | 50.39 ± 43.83 | 85.68 ± 24.81 | 97.74 ± 3.92 |

At 64 links the means were 58.51%, 91.57% and 98.63%. The primary two-link intervention improved every fresh seed. The one-link result is exploratory. For seed 703, the final triple grouped short histories at 60.12% precision and 66.30% recall versus over 99.99% for 701 and 702. No grouping is done during inference.

Only three new seeds were used. This method assumes every relevant fact fits into three readable registers. With shared prefixes, 128 links require 134 recurrent token updates including the initial writes and three final reads. Rebuilding every two links adds 63 × 6 updates, and every link adds 127 × 6. The test code batches separate queries and may duplicate work. Next compare less frequent or uncertainty-triggered refresh at a matched cost. Preserve single-update checks as an early diagnostic.

Raw prefix curves and counts are in future_results/diagnostic603.json and future_results/refresh-*.json. Run `python refresh_audit.py` for fresh grouping diagnostics using local checkpoints. The fresh training histories are independent of development. All fresh models share the same test histories.

