# Closing the recurrent baseline gap

## 1. Paired state traces

Run `python trace_state.py`. Each row follows 2,048 matched unseen-pair sequences with two distinct valid corrections and identical subsequent inputs. Columns measure mean distance right after the correction and each subsequent target operation. Intervening distractors count. Transition uses total variation, GRU uses Euclidean distance. Only within-model changes are comparable.

| Model and seed | Write | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Transition 11 | .859 | .809 | .765 | .702 | .635 |
| Transition 22 | .862 | .744 | .687 | .638 | .589 |
| Transition 33 | .996 | .992 | .986 | .980 | .974 |
| GRU 11 | 2.359 | 3.705 | 4.269 | 4.492 | 4.547 |
| GRU 22 | 2.348 | 3.663 | 4.372 | 4.624 | 4.701 |
| GRU 33 | 2.296 | 3.641 | 4.235 | 4.443 | 4.491 |

Under a shared row-stochastic matrix M, the triangle inequality gives ||(a−b)M||₁ ≤ ||a−b||₁. Once two memories merge, later identical inputs cannot separate them. The best seed nearly preserves distinctions. Contraction alone does not establish a causal explanation for errors. Test whether a nonlinear normalization step can restore weak differences during learning. Retain the same raw inputs, final-answer supervision and training schedule.


## 2. Three candidate updates

Use the original seeds (11, 22, 33) as development data. All variants generate a 12×12 matrix A from the current input. The first retains the stochastic design, and the other two use signed memory and generate a bias vector b alongside A.

* sharpen raises each probability after the stochastic transition to power 1.5 and renormalizes.
* signed takes tanh of h + hA + b.
* norm applies parameter-free layer normalization to h + hA + b. It can amplify differences and does not have to learn to copy the state from scratch. It has no reset or update gates and uses no QKV attention.

After seeing the first pilot seed, select norm for confirmation. Both signed models were perfect on its held-out pairs and norm also handled the added noise perfectly. This is exploratory model selection. Retain all pilot results. Freeze the choice before examining confirmation runs.

Compare norm and GRU at 3,000 updates with seeds 101–110. Keep the original hyperparameters for both without a learning-rate sweep. Primary metric is four-operation accuracy with one unseen pair on fresh cases. Secondary tests include paired edits, eight additional distractors and longer operation chains. Report performance per seed and the paired gap. No checkpoint selection.

```powershell
python train.py --models norm signed sharpen --root pilot
python evaluate.py --root pilot
python report.py pilot
python train.py --root confirm --models norm gru --seeds 101 102 103 104 105 106 107 108 109 110
```


## 3. Development results

| Update | New pair % | Additional distractors % | Parameters |
|---|---:|---:|---:|
| Original transition | 70.52 ± 25.76 | 70.00 ± 26.12 | 9,112 |
| Sharpen | 81.93 ± 31.29 | 81.93 ± 31.29 | 9,112 |
| Signed with tanh | 100.00 ± 0.00 | 99.82 ± 0.19 | 9,796 |
| Signed with normalization | 99.99 ± 0.01 | 99.48 ± 0.90 | 9,796 |

Means and sample SD over the three development seeds. A second nonlinearity works at least as well here. This argues against attributing the gain uniquely to layer normalization. The shared changes include signed weights, residual carry, an input-dependent bias and nonlinear state recovery. Sharpening alone left one seed near 46%.

Confirmation uses an evaluation seed offset of 200,000 and the same 4,096 cases per condition across models. The stress check enumerates every noiseless stream of two distinct writes and four operations (3 queries × 4 stale values × 3 corrections × 256 sequences = 9,216). It also samples 4,096 sequences per depth with four distractors and one novel pair at 8, 16 and 32 operations.

```powershell
python evaluate.py --root confirm --offset 200000
python stress.py --root confirm
python report.py confirm
```


## 4. Checking what the matrices control

Run `python intervene.py` and then `python compare.py`. The latter reads only JSON and also works on a fresh checkout. Use the same confirmation cases on CPU for interventions. Set the generated A to zero on every event, leaving the residual path, bias and normalization intact. In a separate test, swap just A or just b for the corresponding output under a different opcode (toggle its lowest bit). Do this separately for the correction, all queried operations, or all distractors. Keep the rest of the computation unchanged.

After observing the early probes, add an exploratory comparison to the exact answer for the edited sequence. This distinguishes predictable execution of the alternative operation from a generic loss of accuracy. Labels are computed only after selecting the edits and are never given to the model. An inference intervention measures reliance in fitted models, not whether another model could learn without that component.


## 5. Confirmation results

Each cell gives percent correct, mean ± sample standard deviation over ten training seeds. Seeds share cases, including all 4,096 examples of the primary test. The tests do not represent 40,960 independent input draws.

| Condition | Normalized transition | GRU |
|---|---:|---:|
| Unseen pair, four operations | 100.00 ± 0.00 | 99.86 ± 0.10 |
| Both versions of a corrected fact | 100.00 ± 0.00 | 99.75 ± 0.23 |
| Eight additional distractors | 99.76 ± 0.60 | 91.73 ± 4.28 |
| Exhaustive, no distractors | 100.00 ± 0.00 | 99.10 ± 0.62 |
| Eight operations | 99.92 ± 0.08 | 99.53 ± 0.23 |
| Sixteen operations | 87.64 ± 10.16 | 98.26 ± 0.88 |
| Thirty-two operations | 53.21 ± 32.74 | 94.58 ± 4.23 |

Replacing all learned matrices with zeros drops accuracy to 24.82%. Swapping only the corrected write's matrix changes the answer to the edited target in every case. Swapping the four operation matrices yields the edited answer in virtually every case (100.00% rounded). Swapping the bias or the distractor matrices alone leaves all original answers correct. The learned matrices carry the opcode's effect. These probes cannot establish that the bias can be removed during training.

The normalized model used 9,796 parameters and 25.29 MiB peak allocated CUDA memory versus 9,412 and 40.85 MiB for GRU. Its training time was 12.90 versus 6.53 seconds, and a 256-example inference batch took 1.15 versus 0.33 ms. The GRU uses an optimized recurrent kernel while our Python loop materializes matrices and stores intermediate states.

### Post-confirmation exploration

Running `python stress.py --root pilot` after discovering the long-chain failure gave 99.83%, 100% and 100% at depth 32 for signed tanh. This motivated a separate ten-seed follow-up. Keep the original result visible and use additional independent sequences for long-chain comparisons.


## 6. Signed tanh replication protocol

Retain the same ten training seeds and compare the final checkpoint with the two saved models. Use the same main cases for direct reference. For independent evaluation, distance.py generates 4,096 new cases per condition (four distractors, 4–128 operations). One set has exactly one withheld pair. Another draws operations independently so withheld pairs can recur many times. Depth 128 is 32 times the maximum training depth. Hyperparameters remain unchanged.

```powershell
python train.py --root longrun --models signed --seeds 101 102 103 104 105 106 107 108 109 110
python evaluate.py --root longrun --offset 200000
python stress.py --root longrun
python intervene.py longrun
python report.py longrun
python distance.py --score
```

On a fresh checkout, use `python distance.py` without the flag to summarize saved scores. Scoring requires all 30 local checkpoints.


## 7. Signed tanh results

On the same cases used in Section 5 the signed tanh model achieved 99.98 ± 0.06% with one unseen pair, 99.96 ± 0.12% on both versions of a corrected fact, 99.75 ± 0.44% with extra distractors and 99.99 ± 0.02% on exhaustive noiseless four-operation streams. At 32 operations it reached 99.48 ± 1.43%. The weakest seed there scored 95.46%. This comparison follows model selection on the pilot length test.

The signed model uses 9,796 trainable parameters and 25.29 MiB peak allocated CUDA memory. It took 12.45 ± 0.45 seconds per training run and 1.07 ± 0.01 ms per batch of 256 for inference. Its structure and parameter count match the normalized model, with the normalization replaced by an elementwise tanh. This comparison directly isolates that activation choice under this schedule. Saturation could help restore stable state patterns between updates, but these tests do not establish how the model represents each value.

Zeroing the matrices left 24.86% accuracy. Swapping the corrected write's matrix led to the alternative answer 99.85% of the time. Swapping only the queried operation matrices led to the alternative sequence's answer 99.98% of the time. Changing distractor matrices left 99.98% correct against the original answer. This is strong behavioral evidence that the learned transition performs the operation.


## 8. Independent length results

The table shows percent accuracy across ten seeds (mean ± sample SD). All models trained on a maximum of four operations. Every row uses new test sequences, shared across models and seeds. Each sequence contains four distractors regardless of depth, so the distractor fraction declines at greater depths.

| Operation sampling | Depth | Signed tanh | Normalized | GRU |
|---|---:|---:|---:|---:|
| One held-out pair | 4 | 99.98 ± 0.07 | 100.00 ± 0.00 | 99.88 ± 0.10 |
| | 16 | 99.78 ± 0.62 | 87.67 ± 10.06 | 98.28 ± 0.87 |
| | 32 | 99.58 ± 1.13 | 53.23 ± 32.99 | 94.77 ± 3.52 |
| | 64 | 98.96 ± 2.78 | 41.66 ± 24.76 | 87.50 ± 7.07 |
| | 128 | 97.99 ± 5.27 | 33.77 ± 15.91 | 77.70 ± 9.95 |
| Independent uniform draws | 4 | 99.98 ± 0.06 | 100.00 ± 0.00 | 99.86 ± 0.10 |
| | 16 | 99.72 ± 0.82 | 88.41 ± 9.76 | 94.65 ± 1.70 |
| | 32 | 99.45 ± 1.70 | 53.91 ± 33.70 | 82.95 ± 5.45 |
| | 64 | 98.90 ± 3.25 | 42.78 ± 26.67 | 65.33 ± 8.99 |
| | 128 | 98.05 ± 5.66 | 35.35 ± 18.84 | 48.22 ± 9.86 |

The paired gap against the GRU at uniform depth 128 was 49.83 ± 12.73 percentage points. Seven signed runs made zero errors there. Seed 110 reached only 82.01%. The model is slower than the GRU in this implementation. The training schedule was shared and the GRU did not receive an independent tuning budget. The main four-operation test was effectively saturated.

**Recommendation.** Keep signed tanh as the lead candidate for this task. Repeat on a task that reveals the query after the stream, varies the number and timing of writes and includes more than four possible values. Give each architecture the same validation tuning budget and retain the length tests. The current model may be learning a very small state machine specialized to invertible operations. It does not yet demonstrate general reasoning, online rule creation or superiority on language tasks.

