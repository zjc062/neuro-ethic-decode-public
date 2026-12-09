# Recording comparisons in Figure 1 and Figure S1

The files in this folder contain the saved observations used for the MEG and fMRI panels. The figure script reads these values directly. It preserves the published condition means, participant pairing, story timing and axis limits.

| Panels | Input and unit |
| --- | --- |
| Figure 1A, B | `meg_participants.csv` and `fmri_participants.csv` give one row per participant. `condition_means.csv` holds the corresponding reported means. Character error rates are stored as fractions and displayed as percentages. BERTScore recall is unitless. |
| S1A, B | `examples.json` gives the fixed participant and example IDs, the displayed decoded strings and the scores for the selected MEG sentence. The MEG example follows a length filter and stable ID selection. The fMRI example uses the first 24 words of each saved string in the earliest eligible 20-second window. |
| S1C | `meg_sentence_errors.csv` contains one row per cued sentence, with the aligned, mismatched and language-model-only character error rates. These 190 sentences are nested within the 19 participants in Figure 1A. |
| S1D | `fmri_window_differences.csv` contains two matched-minus-control BERTScore recall differences for each of three participants at 563 midpoints. The 20-second windows overlap within one story. `axis_limits.json` gives the shared zero-centered color range. |
| S1E–G | `fmri_encoding.csv` contains all 24 held-out mean voxelwise R² values, one per participant, nested training budget and feature model. The 12 rows retain the full training minutes and number of stories for each pair of models. The three plots share the saved vertical limits in `axis_limits.json`. |

**Provenance.** The source manuscript record is `fig02_prediction_uses.values.json`. Figure 1A and B use its `evidence.B` and `evidence.E` fields. S1A–G use `evidence.A`, `D`, `C`, `F`, `G`, `H` and `I` in that order. The English glosses for the selected Spanish example come from the archived `fig02_prediction_uses.provenance.json` field `panels.A.glosses`.

**Spanish stimulus.** The eight-word cue in `examples.json` comes from the BCBL SpanishBCBL release (Lévy, Zhang, Pinet et al. and Zhang et al.). It is reproduced in the normalized lower-case form used for scoring and accompanied by the manuscript authors’ English reading gloss. The original stimulus and its translation are distributed under CC BY-NC 4.0. [SpanishBCBL dataset and citation details](https://huggingface.co/datasets/bcbl190626/SpanishBCBL) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

**Story excerpt.** S1B pairs the model outputs with the corresponding interval in Jenifer Hixson’s *Where There’s Smoke*. The first column of the offline data plot reads the displayed 24 words from the [manuscript figure PDF](../../figures/figure_S01.pdf). The other columns show the language-only and matched-recording outputs for the same 10–30 s interval (49 reference words). The optional asset preparation checks the same excerpt in the public OpenNeuro transcript. To use a local copy, place the original transcript at `recording/wheretheressmoke.TextGrid` in the figure assets directory. [Original performance](https://www.themoth.org/stories/where-theres-smoke) · [OpenNeuro TextGrid](https://s3.amazonaws.com/openneuro.org/ds004510/derivative/TextGrids/perceived_speech/wheretheressmoke.TextGrid)
