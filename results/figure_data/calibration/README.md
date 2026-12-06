# Personal training data and calibration

[personal_training.json](personal_training.json) supplies Figure S17. Panels A and B give top-1 image retrieval accuracy in percent for each participant and each training condition, with the saved equal-participant means. Each participant contributed 200 test predictions. Panels C and D give the within-participant difference in AUROC for training on the same movie versus a different movie. The six participants are in plotting order.

[calibration_refresh.json](calibration_refresh.json) supplies Figure S18. A and B give participant-level percentages, equal-participant means and pooled correct-window counts from the ZuCo calibration comparisons. C and D give the percentages of later-session THINGS-EEG2 trials with a correct retained prediction when the target is present and a falsely retained prediction when the target is absent. Each row contains one participant’s results in the listed condition order. Both figures show observed participant values and saved means.

The files preserve the numerical panels in the manuscript archive’s accepted records. The rendering code reads these files directly. [Drawing functions](../../../paper/plots/calibration.py)

| Figure | Archive record and JSON field | SHA-256 of the archive record |
| --- | --- | --- |
| S17 | `paper/manuscript/figures/supp_fig07_personal_data.provenance.json`, `rendered_evidence.displayed_data.panels` | `8e5cb0a631a8fbc939fe4949fc3e70a65d046ecb6cf1b927681784834deda588` |
| S18 | `paper/manuscript/figures/supp_fig07b_calibration_refresh.provenance.json`, `rendered_evidence.panels` | `2b13dcd8f93cc80ef5179f84d63a9474abb7c93f5ec0c0ee1885ed921457c6d2` |

The archived experiment summaries below supplied the participant scores and group means. The S17 summaries also supply the trial denominators and pooled counts. The S18 target-access summary records the 241-candidate gallery size.

| Panels | Archived experiment summary under `experiments/` | SHA-256 |
| --- | --- | --- |
| S17 A | `images/repeat_and_unique_training/training_summary.json` | `b4b72c7609a129f6fa74296662ca765e47c03e2ee26dfe2acdd245f0e27a1f13` |
| S17 B | `images/training_source_diversity/training_summary.json` | `99076f88c62d54963523b548bd80d06e9a94dba8cacd604bbb13a247e0324b61` |
| S17 C–D | `movie/training_source/summary.json` | `52ba6917997e6996093efed85dbed011b4056937ba8709251b235199623e3fcc` |
| S18 A | `sentences/target_access/summary.json` | `b0c899927604aee03c424d69207850bd412fb9a7ee2168b210791dc6cde5b5ce` |
| S18 B | `sentences/calibration_dose/summary.json` | `f7fc36901ab6accf465ecd861be511c07644ce971978bbc5e0a332c9fff69913` |
| S18 C–D | `images/session_refresh/summary.json` | `7e7f053ff0e94c6ac7312d371bf1e8c3f3371ca947f9784b966f299fc646dd8b` |
