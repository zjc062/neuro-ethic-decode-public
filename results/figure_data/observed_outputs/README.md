# Speech rescoring and EEG image selection

`panels.json` contains the saved results used for Figure 3 and Supplementary Figure S4. The keys follow the original analysis panel letters.

| Manuscript panels | JSON keys | Saved result |
| --- | --- | --- |
| 3A–B | A, B | Two examples of corrected speech and two of newly introduced errors. Each row gives a trial ID, decoder words before and after rescoring, and their saved alignment to the intended words. |
| 3C | C | Reference words corrected and made incorrect, insertions removed and added, and the before/after error totals. |
| 3D–E | K, L | Correctness among retained target-present predictions and retention among target-absent predictions. |
| 3F–H | F, G, H | Viewed and selected image IDs, scores, menus and cutoffs for participant 1. F and G use the same four recordings. |
| S4A | D | Word error percentages in matched and mismatched recordings, each before and after rescoring. |
| S4B–C | I, J | Unfiltered retrieval among 200 candidates and correct retained yield among 199 candidates. |
| S4D | E | One rejected query and its three highest-scoring candidates. |

The speech aggregate covers one participant, 591 utterances and 3,605 reference words. The four trial examples were selected by error type. Within each `aligned` list, reference positions start at zero. The operations are match (`M`), substitution (`S`) and deletion (`D`). A deletion has a null decoded word. Each `reference_sha256` identifies the exact reference phrase encoded as UTF-8 with no trailing newline.

Each of the four selected speech examples has one error-free model output. The renderer checks that output against the saved reference hash and uses the matching words in the reference row.

The EEG bars use pooled numerators and denominators. Each of the ten points is one participant's ratio, in the same participant order across one, two and four recordings per prediction. The image examples preserve the original stimulus names, dataset-relative `image_key` paths and SHA-256 checksums.

In the offline version, Figure 3F–H gives one row per observed prediction, including the viewed and selected items, candidate-list condition, score, cutoff and outcome. S4D follows a rejected prediction from the viewed aircraft carrier through the three highest-scoring candidates to the decision to withhold it.

To include the original stimuli, run `python paper/plot_figures.py --figure 3 S4 --fetch-assets` from the repository root. The command downloads the 8.1 MB Gifford test-image archive and verifies the seven selected photos against their saved hashes. To use photos already on disk, pass `--assets-dir` pointing to the directory that contains `test_images/`, or put that directory under `things_eeg2/` inside the asset directory. [Gifford stimulus release](https://osf.io/y63gw/) · [Image terms](https://osf.io/download/3765v/)

## Source records

The panel values were exported from the manuscript archive's `paper/manuscript/figures/fig04_observed_outputs.values.json` (SHA-256 `dc143315c1b8cae6ca555da345125ebc4af2a949d2dd217d21296f15ef12c2a3`). The word transitions and four error rates were checked against `paper/manuscript/analysis/core_evidence.json`, under `studies.speechbci.factorial591.overall`. The 120 participant ratios and twelve pooled comparisons were checked against the aligned rows in `archive/results/analyses/prediction_scope/eeg_repetitions/summary.json`.
