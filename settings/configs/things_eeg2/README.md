# CBraMod output reliability

The `things_eeg2/output_reliability` workflow reads the public CBraMod pilot and cohort outputs for both initialization arms, including every participant's training completion, result reports, query identities and aligned calibration/TEST score arrays for R1 and R4. It also reads the public benchmark control's `model_task_cells.csv` and `summary.json`. The path settings are in [output_reliability.json](output_reliability.json). The resulting `results/paper_evidence/reliability/counts.csv` supplies `things_eeg2/target_presence`.
