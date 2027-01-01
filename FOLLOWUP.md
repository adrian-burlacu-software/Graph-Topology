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

