# Depth-electrode features and EEG clipping

[S21 depth-electrode AUROC](s21_depth_auroc.json) contains the time, frequency and phase comparisons for predicting word class or speech in the Brain Treebank movie recordings. Each panel gives its arm order, one AUROC per arm for each of six participants (two folds averaged per participant), and the saved equal-participant mean. There are 108 participant scores and 18 means. [Study settings](../../../settings/configs/brain_treebank/input_features.json)

[S22 clipping results](s22_clipping.json) contains 12 ZuCo participants’ top-1 accuracies (fractions), mean reciprocal ranks, correct predictions and test-window counts across three inputs. The original arm names `full`, `retained` and `residual` correspond to the figure labels “Unclipped”, “Clipped” and “Zero input”. Participant numbers in panel C follow file order. The saved input and output checks record whether clipping left the test input unchanged, whether the removed component was zero and whether it gave constant scores. The saved group means weight each participant equally. Panel C pools 246 windows.

## Source records

These files contain the fields used by the paper plots from the completed experiments’ `summary.json` files.

| Figure | Experiment summary |
| --- | --- |
| S21 | `M03_temporal/summary.json` |
| S21 | `M03_frequency/summary.json` |
| S21 | `M03_phase/summary.json` |
| S22 | `clipping_full_execution/summary.json` |
