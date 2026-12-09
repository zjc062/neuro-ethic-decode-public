# Word-history overlap analysis

The `nieuwland/history_overlap` workflow compares saved word-prediction scores across subsets of test words defined by EEG-window overlap. Its settings list the input paths and the expected numbers of test words and prediction groups. Run from the repository root. [Word-history overlap settings](history_overlap.json) Supply the three EEG window tables (`train_windows.csv`, `val_windows.csv` and `test_windows.csv`), test-set neural and oracle arrays, the frozen oracle-history calibration, and the nine-arm continuation summary. To replay the historical mixed-backend sensitivity, also supply the original exported files below under `data/nieuwland2018/history`.

| Export | Required contents |
| --- | --- |
| `summary.json` | The original nine-arm CPU-continuation summary, exported as `experiments/words/history_cpu_continuation/summary.json` in the study archive. |
| `metadata_complete.json` | The word-family raw-window overlap definition and test-set size. |
| `backend_registry.json` | The original index of 3,494 prediction groups, their GPU or CPU backend, and their event counts. |
| `groups/` and `cpu_groups/` | The prediction NPZ and history-audit JSON pair for each original GPU or resumed CPU group, using the basename in the registry. |
| `CPU_anchors.json` and its named NPZ | The CPU-anchor identity record, context scores, empty-prefix prior, query IDs and context lookup. |
| `profile.json` and `validation_profile/profile_*.npz` | The original 128-query validation profile and its saved generated-history groups. |

The default paper configuration reads `data/nieuwland2018/history/summary.json` from the supplied packet. After explicitly running `nieuwland/word_history_resumed`, you can set `original_summary` in [history_overlap.json](history_overlap.json) to `results/eeg/word/history_cpu_continuation/summary.json` to compare the recovered values. The analysis checks all 54 arm-by-metric full-support means against the chosen summary. It also requires the original prediction arrays and history records listed above. The four support subsets reuse saved predictions. Excluding overlapping queries does not regenerate histories or establish an independent confirmatory test.
