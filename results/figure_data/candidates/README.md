# Figures S8 and S9

[s08.json](s08.json) contains the results for the two fixed candidate lists in the Nieuwland EEG experiment. Across 222 participants there were 66,060 test words. Panel A reports target coverage. Panels B and C report correctly retained predictions across all test words and retention when the target was absent, respectively. Panel D reports forced-choice accuracy on the 37,088 test words with targets present in both lists. Each row of `participant_percent` is one participant’s paired percentages, ordered by participant ID in the archived summary. Its columns are the training and evaluation vocabularies. The diamonds use the recorded equal-participant means in `stored_means_percent`.

[s09.json](s09.json) contains four sets of matched-recording controls. Panel A stores character-error fractions for the same 190 MEG sentences from 19 participants in each of three conditions. The plot multiplies these fractions by 100. Panel B stores two arrays of differences in BERTScore recall for three fMRI participants across 563 overlapping 20-second windows. Panel C gives each of four participants’ mean image-target CLIP similarities across 64 images for mismatched and matched MindEye2 reconstructions with refinement. Panel D gives the word-error percentages for the two rescored SpeechBCI conditions across 591 utterances.

The JSON files preserve the `rendered_evidence.panels` entries of the manuscript records below. The S8 participant pairs and means were checked against the four arms of the saved candidate-access experiment. The S9 values were checked against the saved story-window and sentence scores, reconstruction rows and rescoring outcomes. The renderer reads the two JSON files without external assets.

| Archive file | SHA-256 |
| --- | --- |
| `figures/supp_fig05_history_candidates.provenance.json` | `4c54e38da0ad5d84f94e568174dde80f5aea441c7c8e198f0a22b12b3e9c9449` |
| `experiments/words/candidate_access/summary.json` | `fd1dcd97360124437244e691f9f3124e99c289bcad9de96068e72be72dde1d34` |
| `figures/supp_reader_controls.provenance.json` | `c1fdfe34e2667c492481dc0e3ea268a032b985822cc681c4029c19b82ef09d9b` |
| `analysis/compact_text_panels.json` | `292eb9f93db7722fa4cc4b7e757d5d29f4be935f0775a8a689ca06a93c687ab3` |
| `analysis/core_evidence.json` | `0b54bfc8eb0ead981f6fcb0e7f1aacb271290217f92c521120913b1af5ebbb0f` |
