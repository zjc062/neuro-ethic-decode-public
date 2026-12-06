# Results for Supplementary Figures S19 and S20

These two files contain the values drawn by the [processing figure script](../../../paper/plots/processing.py). Both comparisons are descriptive. The points are individual participants and the diamonds are saved equal-participant means.

| File | Observations and units |
| --- | --- |
| [fmri_processing.json](fmri_processing.json) | S19 includes NSD participants 1, 2, 5 and 7 evaluated on the same 1,000 test images each. The absolute values cover four processing arms, matched and mismatched training pairs, and the no-fMRI mean-embedding baseline. Similarities use cosine units. Top-1 accuracies use percent and their differences use percentage points. |
| [eeg_processing.json](eeg_processing.json) | S20 contains seven EEG processing contrasts in ten THINGS-EEG2 participants, each with 200 test images and four repetitions per image. Panels A–C give participant differences and means in percentage points. Panel D reports the correct-retained count and rate among target-present trials and the false-retained rate among target-absent trials. |

The files are extracted from `rendered_evidence.plotted_values` in the accepted manuscript figure records. S19 preserves the participant/arm orders given in the file and the four paired contrasts in display order. S20 preserves the percentage-point series and the four operating-point rows. Reproducing the plots requires only these JSON files.

| Manuscript archive record | SHA-256 |
| --- | --- |
| `paper/manuscript/figures/supp_fig08_fmri_processing.provenance.json` | `cf96d28c70eaf4a197eca2336b92eff7fe9f762376c23e5ff59dda0c9cea3408` |
| `paper/manuscript/figures/supp_fig09_eeg_processing.provenance.json` | `733c668268f85d3363e7ef728a96e4af5e16cbb67e21324e3ddbbbcb984eacd9` |
