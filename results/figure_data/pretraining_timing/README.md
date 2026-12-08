# Supplementary Figures S15 and S16

[cbramod_initialization.json](cbramod_initialization.json) contains the S15 CBraMod retrieval results. For each initialization and repetition count, it records the ten participant IDs, their top-1 accuracies and the saved mean. The values are fractions. The plot displays percentages and connects the two observations from each participant. Both initializations use the same 200-candidate gallery.

[observation_and_timing.json](observation_and_timing.json) contains all six S16 panels. The first two record word and instruction accuracy at 100, 200 and 500 ms for four participants, with their equal-participant means. The fMRI panels record the neural-timing minus training-rate contrasts for three participants in 60-second blocks. BERTScore recall gain is in native score units and word-error reduction is in percentage points. The MEG panels use key-edit rates and event counts for 142 observed presses.

The following paths identify the saved inputs within the manuscript archive.

| Panels | Source |
| --- | --- |
| S15 | `paper/manuscript/analysis/figure_revision_evidence.json`, `figures.cbramod_initialization` |
| S16 A–B | `experiments/words/intracortical_prefix_access/figure_brief.json`, `rows` and `equal_person` |
| S16 C–D | `experiments/speech/tang_native/final_report.json`, `effects` with `scheme=blocks60s` |
| S16 E–F | `experiments/typing/continuous_detection/summary.json`, `raw_press_content_metrics` and `event_metrics` |
