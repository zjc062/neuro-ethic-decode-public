# Paper results by dataset

These CSVs reproduce the aggregate values in Supplementary Tables S5, S21 and S28 of *When Brain Decoders Speak for Us, and What Predictions Establish About a Person*. Dataset names and participant counts follow Supplementary Table S1. The tables can be read directly after cloning the repository. For the corresponding tracking records, see the [historical MLflow database](../README.md#browse-the-historical-runs).

| Recording dataset | Comparison included here | Table |
| --- | --- | --- |
| Nieuwland language comprehension EEG | Word retrieval with ground-truth, generated and shared decoded word histories in 222 readers | [S5, rows 4 and 9](s5_selected_results.csv) |
| Brennan–Hale naturalistic listening EEG | Added contribution of the current EEG score to word retrieval in 31 listeners | [S5, row 5](s5_selected_results.csv) |
| ZuCo natural reading EEG and eye tracking | Sentence retrieval with identity, gaze, other eye measurements and EEG in 10 readers | [S28](s28_zuco_retrieval.csv) |
| THINGS-EEG2 | Repeated-image and different-image training with matched trial counts in 10 participants | [S5, row 11](s5_selected_results.csv) |
| Stieger motor imagery EEG | Four-class balanced accuracy with aligned and different-class mismatched predictions and a training-frequency prior in 13 held-out participants | [S5, row 3](s5_selected_results.csv) |
| Brain2Qwerty typing MEG | Character errors for 190 donor-matched sentences from 19 participants, with recording pairing and language-model controls | [S5, rows 1 and 8](s5_selected_results.csv) |
| Tang story listening fMRI | Language-model-only, time-shifted and matched decoding under two timing conditions in 3 participants | [S5, row 2](s5_selected_results.csv) |
| Natural Scenes Dataset fMRI | Recording–image pairing and refinement across 64 shared images, and a separate beta-processing comparison across 1,000 shared images, in 4 participants | [S5, rows 7 and 12](s5_selected_results.csv) |
| Brain Treebank depth electrodes | Change in part-of-speech AUROC when recordings are added to two different contexts in 6 participants | [S5, row 6](s5_selected_results.csv) |
| Willett attempted speech | Word errors with and without OPT rescoring for matched recordings and donor recordings of similar duration from 1 participant | [S21](s21_speechbci_errors.csv) |
| Kunz verbal behaviors | Cued word accuracy across three post-cue observation windows in 4 participants and 1,421 trials | [S5, row 10](s5_selected_results.csv) |

**S5** contains one numeric estimate per CSV row. Use `table_row` to look up the original comparison and `condition_or_contrast` to identify the condition or the direction of a difference. Values retain the precision printed in the manuscript. Percentage-point differences were transcribed directly, so subtracting the rounded condition means can give a slightly different result. The reported 95% intervals are paired participant-bootstrap intervals for MEG comparisons. Blank interval fields identify estimates for which S5 reports no interval. Rows 13–16 of the manuscript table report published NeuralBench group means for four tasks. Their scores use the separate `neuralbench_public_scores` identifier. [Bundled benchmark score table](../../docs/_static/neuralbench-results-data.json)

**S21** reports six rows for the same Willett participant across 15 sessions. The four-condition comparison uses 591 utterances with an eligible donor and 3,605 reference words. The matched-only comparison uses all 600 utterances and 3,682 reference words. Both scoring conditions use a five-word language model, and one adds OPT rescoring. Word error rate counts substitutions, deletions and insertions per reference word, expressed as a percentage. Insertions can take the rate above 100%.

**S28** gives equal weight to the ten ZuCo participants. Each condition ranks 60 target sentences on the same 471 three-second test windows in total (32–56 per reader). Each model receives participant identity. The within-cohort and leave-one-person-out splits fit separate models. Top-1 and top-5 accuracy are percentages. Mean reciprocal rank is the mean of one divided by the correct sentence’s rank, and percentile rank is reported on the original 0–1 scale. S28 reports descriptive means.
