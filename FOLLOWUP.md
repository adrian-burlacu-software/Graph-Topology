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

