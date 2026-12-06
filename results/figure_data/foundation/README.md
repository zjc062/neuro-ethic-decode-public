# EEG benchmark comparisons (Figures S23 and S24)

The three CSVs are the saved inputs to the two supplementary benchmark plots. They cover 36 tasks, with one row per task in manuscript order. Each model column gives the published mean score. S23 uses balanced accuracy in percent. S24 uses top-5 retrieval accuracy in percent, macro F1 or Pearson correlation as indicated by the metric column. The individual marks describe variation across models. An asterisk identifies an explicitly held-out-participant split.

- [S23 classification scores](s23_task_scores.csv) contains 364 individual model scores across 26 tasks.
- [S24 native-metric scores](s24_task_scores.csv) contains 139 individual model scores across ten tasks. The deep4net score for psychopathology is missing in the source. Age, psychopathology and reaction time have no published dummy score or normalized difference.
- [S24 sensitivity summaries](s24_sensitivity.csv) gives the four stored mean normalized differences and their task counts for panel B.

Each group mean and normalized difference was exported at its recorded precision. The normalized difference divides the foundation-minus-classic mean score difference by the gap between the dummy and perfect scores on the same task. All 503 individual model scores match the [bundled EEG benchmark snapshot](../../../docs/_static/neuralbench-results-data.json). The [benchmark analysis](../../../neuralbench-repo/neuralbench/experiments/eeg_shared/benchmark_controls.py) supplies the group and sensitivity summaries.

The source archive uses the earlier supplement numbering, S18 and S19. The files below identify the records used to select plotted data. The renderer reads the CSVs directly.

| Source in the manuscript archive | Fields used | SHA-256 |
| --- | --- | --- |
| `paper/manuscript/figures/supp_fig11_foundation.provenance.json` | `rendered_evidence.plotted_values` | `d1c4591909578d87989d72de52ad1f81e332900ee8d48198591b98425c17b3fe` |
| `paper/manuscript/figures/supp_fig11b_foundation.provenance.json` | `rendered_evidence.displayed_tasks`, `rendered_evidence.displayed_sensitivities` | `c02408a5802d111a7e7e5d88a309ce34f7ec0a0acd7e5c3ccdaeaaf26256e0a5` |
| `experiments/controls/neuralbench_public_scores/task_contrasts.json` | Metric and held-out-participant flags | `3bb6356f42d84ec06f2e4d0adf44b7dbfba98c1e3324116726c8ce69e341f316` |
