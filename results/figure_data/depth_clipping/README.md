# Depth-electrode features and EEG clipping

[S21 depth-electrode AUROC](s21_depth_auroc.json) contains the time, frequency and phase comparisons for predicting word class or speech in the Brain Treebank movie recordings. Each panel gives its arm order, one AUROC per arm for each of six participants (two folds averaged per participant), and the saved equal-participant mean. There are 108 participant scores and 18 means. [Study settings](../../../settings/configs/ieeg/movie_preprocessing.json)

[S22 clipping results](s22_clipping.json) contains 12 ZuCo participants’ top-1 accuracies (fractions), mean reciprocal ranks, correct predictions and test-window counts across three inputs. The original arm names `full`, `retained` and `residual` correspond to the figure labels “Unclipped”, “Clipped” and “Zero input”. Participant numbers in panel C follow file order. The saved input and output checks record whether clipping left the test input unchanged, whether the removed component was zero and whether it gave constant scores. The saved group means weight each participant equally. Panel C pools 246 windows.

## Source records

These files contain the fields used by the paper plots from the completed experiments’ `summary.json` files. The SHA-256 digests identify the source summaries before field selection.

| Figure | Experiment summary | SHA-256 |
| --- | --- | --- |
| S21 | `M03_temporal/summary.json` | `e935cacde1e5f8aff930dc7cc905152fb9feea29a1e7c6f0a13ff2f73da80abb` |
| S21 | `M03_frequency/summary.json` | `512b8dde3036471d6df0d68116b10f302899a36d8428099ebdf63039d2ace144` |
| S21 | `M03_phase/summary.json` | `399e8174093b5f258a65936d73e83cbe1f299be3c6b1e347d6be276b56f0c81c` |
| S22 | `clipping_full_execution/summary.json` | `8498b9fa30a050fe24f5e7504e7f2c99957dea4e6116db0550abf1d42d43df6c` |
