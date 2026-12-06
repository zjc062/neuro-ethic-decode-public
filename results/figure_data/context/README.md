# Word history and the added contribution of the recording

These saved results supply Supplementary Figures S6 and S7. The plots use the condition order, point estimates and participant observations recorded for the manuscript. [Drawing code](../../../paper/plots/context.py)

## Figure S6

[history_effects.json](history_effects.json) contains the three fixed-history contrasts in panel A and the two comparisons between systems that generate their own histories in panel B. Each observation is one participant’s difference in top-1 accuracy, stored as a fraction and displayed in percentage points. The diamonds show the saved participant means. The original cohort has 222 participants and the second laboratory has 38.

Panel C uses the 66,060 pairs of held-out word losses, in nats, shared with Figure S3. Panel D compares predictions with the eight presented words for the same example used in Figure 2. The shading marks positions where a prediction differs. The stimulus words come from Nieuwland et al. (2018) under CC BY 4.0. The shared results folder includes the original stimulus source, attribution and transformations. [Word losses and example](../history/) · [Study](https://doi.org/10.7554/eLife.33468) · [License](https://creativecommons.org/licenses/by/4.0/)

## Figure S7

[context_effects.json](context_effects.json) contains the four condition accuracies for word EEG, speech EEG and sentence EEG, the participant-level changes when the current recording is added to the available history, and the counts of corrected and newly incorrect test words. Top-1 accuracy is in percent. Changes in accuracy are in percentage points. The depth-electrode data give changes in AUROC for six participants under two history conditions. The diamonds use the means recorded by the study. Panel F pools test words, with 66,060 word-EEG and 13,330 speech-EEG observations.

## Source records

The paths below identify the original records in the manuscript archive. Source checksums are SHA-256. The two baseline figure names predate the final PNAS supplementary numbering.

| Source in the archive | Columns or fields used | SHA-256 |
| --- | --- | --- |
| `paper/manuscript/figures/supp_reader_history.provenance.json` | `rendered_evidence.panels.A`, `B`, `C`, `D` | `394d12f69fd15863717a452c0536b656c8edbd22378e184da6f5377a9f7aedb3` |
| `paper/manuscript/analysis/figure_revision_evidence.json` | `figures.word_history.contrasts` | `28efa8b1f487f6f45f53ac6167cf9266a8e763663df6ffde53894ebcff38a80d` |
| `paper/manuscript/figures/supp_fig02_context.provenance.json` | `rendered_evidence.panels.A` through `F` | `be561016213ecf55aff8c5a1e5e69b2a222bbcf830c75f9142dee8b1a80b13bd` |
| `experiments/multimodal/context_and_neural_fusion/comparison.json` | The three `oracle_past_transcript` cases, accuracy, pooled transitions and cohort means | `0e4d518a321c1ca7e6f08d193262fce0cb938ba5c7dd80bf733586c1c2b112eb` |
| `experiments/multimodal/context_and_neural_fusion/participant_effects.csv` | `delta_percentage_points` for each participant | `83d35236c468f31a4e60e4fed4a1bb05cd448405b1e170e54ae9e02eaf8aa1dd` |
| `experiments/movie/context_increment/M03/summary.json` | `full_gain_joint_minus_context.auroc` for each participant and the cohort | `8995e244e06da7602515a632637601e7976d26333caa23f25342ac84484899ea` |
