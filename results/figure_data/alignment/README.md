# Recording alignment and output-model comparisons

These files hold the numeric observations, displayed means and reported confidence intervals for two supplementary figures. Each top-level letter identifies a panel in the corresponding manuscript figure.

| File | Observations and units |
| --- | --- |
| [figure_s10.json](figure_s10.json) | A–B cover typing character errors for 19 MEG participants. C–D cover balanced accuracy in 13 held-out EEG motor-imagery participants. E–F cover BERTScore recall for three fMRI participants on one story, using nonoverlapping 60-second blocks. Accuracy and error rates use percent. Their contrasts use percentage points. |
| [figure_s11.json](figure_s11.json) | A includes all 1,024 image-to-target CLIP cosine similarities across four fMRI participants and four conditions. B reports participant effects and the equal-participant mean. C–D cover 19 MEG participants with the language-model score on and off, in percent character error or percentage-point gain. |

The JSON files retain the `rendered_evidence.panels` objects from the accepted manuscript records. Participant order, condition order, confidence endpoints and numeric precision follow the archived arrays. Figure S10E–F use the subject order S1, S2, S3 and compare fMRI-derived timing with training-rate timing. Only categorical-axis point offsets are added for readability.

Figure S10 uses `paper/manuscript/figures/supp_fig03_alignment.provenance.json`. Figure S11 uses `paper/manuscript/figures/supp_fig04_output_interaction.provenance.json`.
