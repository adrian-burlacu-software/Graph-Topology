# Learned timing for prediction-only refresh

Run `python timing.py` then `python timing_eval.py --score` on experiment/conditional-transitions. Both resume from completed files. Run `python timing_eval.py` to read the saved results. The frozen base checkpoints come from online.py (601–605) and refresh_train.py (701–703). Controller weights stay local. Save timing/*/fit.json and timing/*/eval*.json with the code and report.

For each frozen two-stage model fit a separate 12→24→1 SiLU network. Generate 131,072 independent training histories with prefixes 1–16 and suffixes 1, 2, 4 or 8 links. Compare the same suffix from the original memory and from memory reconstructed with the model's three predictions. Target the clipped reduction in mean cross-entropy against the three eventual answers. This uses synthetic outcomes offline. At inference only the current 12 hidden coordinates enter the predictor. It never sees future inputs or true register labels. AdamW, 1,500 updates, learning rate .004 and batch size 1,024.

Use 2,048 new paired random histories per depth. Report 601–605 and 701–703 separately. No refresh after the final link. Each eligible step refresh the top eighth or quarter of the batch by predicted benefit. This is a fixed batch quota, not an independent stopping rule for single inputs. Compare no refresh, always refresh, round-robin periodic refresh at identical quota, and periodic refresh with an increased quota covering scorer matrix multiplies. Shuffled control runs identical scoring and top-k then randomly reassigns the selected indices with a precomputed permutation. It preserves compute and per-step counts but changes per-history allocation. Always refresh is a reference, not a mathematical upper bound.

Count actual dense multiply-accumulates (MACs) for selected rows: each recurrent update costs 576, three reads cost 1,872, a refresh including three writes costs 3,600, and each ranking score costs 312. The cost-matched periodic quota rounds cumulative counts to the nearest refresh. Cache the shared 72 event rules once per model (657,216 MACs), outside steady-state latency. Exclude bias, activation, indexing and sorting from MACs but include them in measured runtime. Synchronized timing covers input tensors already on device through final predictions, including online decisions, with static schedules prepared ahead of time. One warm-up and three timed passes in randomized order per model and length. Times depend on device and batch size.


## Result

Keep periodic refresh as the budgeted baseline. Learned ranking improved recall over no refresh but lost to periodic refresh at both tested rates on both seed groups at 128 links. At the quarter quota, the 701–703 mean was 63.02% versus 67.45% for periodic and 71.06% for arithmetic-matched periodic. Giving the controller extra computation did not establish a timing benefit.

### Complete recall at 128 links

Percent correct requires all three registers. Pairs are mean / worst seed. Refreshes and MACs are per history. Milliseconds are median synchronized latency for the entire 2,048-history batch, seeds 701–703. Both seed groups were used in previous work. These are fresh histories, not new model seeds.

| Policy | 601–605 | 701–703 | Refreshes | MACs | ms |
|---|---:|---:|---:|---:|---:|
| None | 63.25 / 1.81 | 50.23 / 1.42 | 0 | 77,328 | 21.51 |
| Periodic eighth | 77.18 / 2.10 | 63.77 / 1.61 | 15.88 | 134,478 | 118.24 |
| Learned eighth | 71.78 / 3.03 | 60.40 / 2.49 | 15.88 | 174,102 | 133.22 |
| Shuffled eighth | 73.87 / 2.10 | 60.76 / 1.90 | 15.88 | 174,102 | 136.79 |
| Cost-matched periodic | 80.17 / 6.59 | 66.06 / 1.42 | 26.88 | 174,103 | 119.56 |
| Periodic quarter | 81.07 / 9.03 | 67.45 / 4.20 | 31.75 | 191,628 | 117.98 |
| Learned quarter | 74.82 / 4.83 | 63.02 / 3.86 | 31.75 | 231,252 | 134.32 |
| Shuffled quarter | 77.90 / 3.22 | 64.16 / 2.25 | 31.75 | 231,252 | 137.28 |
| Cost-matched periodic | 83.86 / 20.41 | 71.06 / 13.57 | 42.76 | 231,253 | 118.00 |
| Always | 93.86 / 69.29 | 97.87 / 93.60 | 127 | 534,528 | 106.64 |

At 64 links on seeds 701–703, complete recall averaged 58.37% with no refresh, 67.56% with learned quarter, 70.44% with periodic quarter, 78.19% with cost-matched periodic, and 98.65% with always refresh. The dense always-refresh path avoided indexing and ranking. It was faster here than sparse refresh despite more arithmetic. GPU conditions varied between benchmark sessions, so compare latency within the same randomized run.

### Why timing failed

On seed 603 some histories got zero refreshes and others got all 127. The score can repeatedly favor the same histories. In an exploratory follow-up, require exactly one refresh per history per complete block of four or eight decisions. Mask already selected histories until the next block. The shuffled version permutes scores before masking. Run `python timing_eval.py --blocked` after the main benchmark.

The four-step constraint raised mean 128-link recall from 74.82% to 80.19% on seeds 601–605 and from 63.02% to 66.67% on 701–703. Shuffled constrained timing achieved 80.10% and 66.31%. Most of the gain is consistent with enforcing coverage. At eight steps constrained timing reached 76.99% and 64.13%, within 0.4 points of periodic. No evidence here justifies deploying the additional controller.

The next useful test is whether a controller can safely skip selected scheduled refreshes by estimating the harm of waiting until the next scheduled opportunity. Preserve a maximum gap and compare to evenly spaced refreshes at the same measured budget. No such controller was tested here.

Raw counts and latencies are in timing/{seed}/eval{depth}.json and blocked{depth}.json. Controller weights stay local. Run `python timing_eval.py` to print all tables including SD and both lengths from the saved JSON.

