# Personal training data and calibration

[personal_training.json](personal_training.json) supplies Figure S17. Panels A and B give top-1 image retrieval accuracy in percent for each participant and each training condition, with the saved equal-participant means. Each participant contributed 200 test predictions. Panels C and D give the within-participant difference in AUROC for training on the same movie versus a different movie. The six participants are in plotting order.

[calibration_refresh.json](calibration_refresh.json) supplies Figure S18. A and B give participant-level percentages, equal-participant means and pooled correct-window counts from the ZuCo calibration comparisons. C and D give the percentages of later-session THINGS-EEG2 trials with a correct retained prediction when the target is present and a falsely retained prediction when the target is absent. Each row contains one participant’s results in the listed condition order. Both figures show observed participant values and saved means.

The files preserve the numerical panels in the manuscript archive’s accepted records. The rendering code reads these files directly. [Drawing functions](../../../paper/plots/calibration.py)

| Figure | Archive record and JSON field |
| --- | --- |
| S17 | `paper/manuscript/figures/supp_fig07_personal_data.provenance.json`, `rendered_evidence.displayed_data.panels` |
| S18 | `paper/manuscript/figures/supp_fig07b_calibration_refresh.provenance.json`, `rendered_evidence.panels` |

The archived experiment summaries below supplied the participant scores and group means. The S17 summaries also supply the trial denominators and pooled counts. The S18 target-access summary records the 241-candidate gallery size.

| Panels | Archived experiment summary under `experiments/` |
| --- | --- |
| S17 A | `images/repeat_and_unique_training/training_summary.json` |
| S17 B | `images/training_source_diversity/training_summary.json` |
| S17 C–D | `movie/training_source/summary.json` |
| S18 A | `sentences/target_access/summary.json` |
| S18 B | `sentences/calibration_dose/summary.json` |
| S18 C–D | `images/session_refresh/summary.json` |
