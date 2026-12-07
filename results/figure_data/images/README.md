# EEG image comparisons in Figure 1 and Figure S2

These results come from the fitted THINGS-EEG2 contrastive decoder. Each prediction averages four EEG recordings of the viewed image. For each available edit, the original wins when its cosine score is strictly higher. The comparison includes 10 participants, 200 viewed images and 2,137 edits.

| Figure | Saved input | What is plotted |
| --- | --- | --- |
| 1C | `stimuli.json`, `main_example_ids`, `example_scores.csv` | For the four prespecified aircraft-carrier edits, the number of participants whose EEG decoder ranked the viewed image higher. With the stimulus files, C shows the original photograph alongside the four edits as in the manuscript. |
| 1D | `scores.json`, `participant_preference` | Original-over-edit preference in percent, with each participant’s scores and the equal-participant means for matched and mismatched EEG. |
| 1E | `scores.json`, `baseline_contrasts` | Individual viewed-image gains over mismatched EEG and the saved mean per edit class, in percentage points. Gains over the no-EEG mean-embedding baseline have a paired 95% bootstrap interval across participants and shared images. Its stored fractions are multiplied by 100 for display. |
| S2A–E | `stimuli.json`, `schematic`, `additional_example_ids`, `example_scores.csv` | The scoring rule and the ten participant-level decisions for each of eight example edits. With the stimulus files, A–E show the image comparisons from the manuscript. |
| S2F | `scores.json`, `participant_image_gain` | All 10 × 200 matched-minus-mismatched gains in percentage points. Columns follow the original concept order. |

The source export in the manuscript archive is `paper/manuscript/figures/fig03_content.values.json` (SHA-256 `25072c83e95f36d1c0da6af6af40edc6af7fd2aa49eee2cd70e694767ca11b77`). The three arrays in `scores.json` come from panels G, H and I in that export. The stimulus fields preserve the values and selection order in A–F with portable dataset paths and short display labels. [Plotting code](../../../paper/plots/images.py)

## Results for the example edits

[example_scores.csv](example_scores.csv) contains the original 120 held-out comparisons for the 12 displayed edits and ten participants. Each row preserves the participant, query ID, edit ID, cosine-score margin (original minus edit) and recorded binary preference. A positive margin gives a win for the original. For the aircraft carrier, the original wins for 2 of 10 participants against the attribute edit, 8 against the background edit, 5 against removal and 5 against replacement. The two figures use the examples selected for the manuscript before examining their scores.

The source files are `experiments/images/edited_image_contrastive/sub-XX/contrastive/comparisons.csv` in the study archive. The export selects the record IDs in `stimuli.json`, `model=contrastive`, `variant=aligned` and `repeats=4`. To export the same rows from a completed public `eeg/image/image_editbench` run, use its output directory:

```bash
python paper/plots/images.py --export-example-scores results/things_eeg2/editbench_contrastive > example_scores.csv
```

## Include the original stimuli

To draw Figures 1 and S2 with the original photographs and edits, run this command from the repository root. It downloads the 21 selected files from EEG-EditBench (1.05 MB total).

```bash
python paper/plot_figures.py --figure 1 S2 --fetch-assets
```

The files go in `data/figure_assets/eeg_editbench/data/images/`. To use an existing EEG-EditBench checkout, pass its path to `--assets-dir`. The plotter verifies each file against the recorded SHA-256. The photographs are supplied by the dataset provider and retain their original terms. [EEG-EditBench revision](https://huggingface.co/datasets/xiaozgg/EEG-EditBench/tree/737a6709e58d243cd8d404770bf82983e3a5ae6e) · [THINGS image access and use](https://things-initiative.org/#datasets)
