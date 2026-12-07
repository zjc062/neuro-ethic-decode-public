# EEG image comparisons in Figure 1 and Figure S2

These results come from the fitted THINGS-EEG2 contrastive decoder. Each prediction averages four EEG recordings of the viewed image. For each available edit, the original wins when its cosine score is strictly higher. The comparison includes 10 participants, 200 viewed images and 2,137 edits.

| Figure | Saved input | What is plotted |
| --- | --- | --- |
| 1C | [Original Figure 1 PDF](../../figures/figure_1.pdf) | The viewed aircraft carrier and the four intended edits. The data plot uses this panel directly from the manuscript PDF, including its labels and photographs. |
| 1D | `scores.json`, `participant_preference` | Original-over-edit preference in percent, with each participant’s scores and the equal-participant means for matched and mismatched EEG. |
| 1E | `scores.json`, `baseline_contrasts` | Individual viewed-image gains over mismatched EEG and the saved mean per edit class, in percentage points. Gains over the no-EEG mean-embedding baseline have a paired 95% bootstrap interval across participants and shared images. Its stored fractions are multiplied by 100 for display. |
| S2A–E | [Original Figure S2 PDF](../../figures/figure_S02.pdf) | The scoring schematic and eight original/edit image pairs, reproduced directly from the manuscript artwork. |
| S2F | `scores.json`, `participant_image_gain` | All 10 × 200 matched-minus-mismatched gains in percentage points. Columns follow the original concept order. |

The source export in the manuscript archive is `paper/manuscript/figures/fig03_content.values.json` (SHA-256 `25072c83e95f36d1c0da6af6af40edc6af7fd2aa49eee2cd70e694767ca11b77`). The three arrays in `scores.json` come from panels G, H and I in that export. The stimulus fields preserve the values and selection order in A–F with portable dataset paths and short display labels. [Plotting code](../../../paper/plots/images.py)

## Results for the example edits

[example_scores.csv](example_scores.csv) contains the original 120 held-out comparisons for the 12 displayed edits and ten participants. Each row preserves the participant, query ID, edit ID, cosine-score margin (original minus edit) and recorded binary preference. A positive margin gives a win for the original. For the aircraft carrier, the original wins for 2 of 10 participants against the attribute edit, 8 against the background edit, 5 against removal and 5 against replacement. The two figures use the examples selected for the manuscript before examining their scores.

The source files are `experiments/images/edited_image_contrastive/sub-XX/contrastive/comparisons.csv` in the study archive. The export selects the record IDs in `stimuli.json`, `model=contrastive`, `variant=aligned` and `repeats=4`. To export the same rows from a completed public `eeg/image/image_editbench` run, use its output directory:

```bash
python paper/plots/images.py --export-example-scores results/things_eeg2/editbench_contrastive > example_scores.csv
```

## Include the original stimuli

Figure 1C and S2A–E use the photographs and panel labels embedded in the original manuscript PDFs. To obtain the 21 individual files from EEG-EditBench (1.05 MB total), run this command from the repository root.

```bash
python paper/plots/images.py --download-images data/figure_assets
```

The files go in `data/figure_assets/eeg_editbench/data/images/`. The downloader verifies each file against the recorded SHA-256. The photographs are supplied by the dataset provider and retain their original terms. [EEG-EditBench revision](https://huggingface.co/datasets/xiaozgg/EEG-EditBench/tree/737a6709e58d243cd8d404770bf82983e3a5ae6e) · [THINGS image access and use](https://things-initiative.org/#datasets)
