# EEG image comparisons in Figure 1 and Figure S2

These results come from the fitted THINGS-EEG2 contrastive decoder. Each prediction averages four EEG recordings of the viewed image. For each available edit, the original wins when its cosine score is strictly higher. The comparison includes 10 participants, 200 viewed images and 2,137 edits.

| Figure | Saved input | What is plotted |
| --- | --- | --- |
| 1C | `stimuli.json`, `main_example_ids` | One aircraft-carrier photograph with four intended edits, selected independently of decoder outcomes. |
| 1D | `scores.json`, `participant_preference` | Original-over-edit preference in percent, with each participant’s scores and the equal-participant means for matched and mismatched EEG. |
| 1E | `scores.json`, `baseline_contrasts` | Individual viewed-image gains over mismatched EEG and the saved mean per edit class, in percentage points. Gains over the no-EEG mean-embedding baseline have a paired 95% bootstrap interval across participants and shared images. Its stored fractions are multiplied by 100 for display. |
| S2A–E | `stimuli.json`, `schematic` and `additional_example_ids` | The comparison design and two selected original/edit pairs per edit class. Each record gives the dataset paths, target, concept ID, and SHA-256 for both images. |
| S2F | `scores.json`, `participant_image_gain` | All 10 × 200 matched-minus-mismatched gains in percentage points. Columns follow the original concept order. |

The source export in the manuscript archive is `paper/manuscript/figures/fig03_content.values.json` (SHA-256 `25072c83e95f36d1c0da6af6af40edc6af7fd2aa49eee2cd70e694767ca11b77`). The numeric records above are the original G, H and I objects, respectively. The stimulus fields preserve the values and selection order in A–F with portable dataset paths and short display labels. [Plotting code](../../../paper/plots/images.py)

## Include the original stimuli

To include the original photographs and edits in the plots, download the 21 selected files from EEG-EditBench (1.05 MB total). From the repository root, run:

```bash
python paper/plots/images.py --download-images data
```

The files go in `data/eeg_editbench/data/images/`. The plotting command accepts `--assets-dir data` or the path to an existing EEG-EditBench checkout. The downloader verifies every file against the recorded SHA-256. Offline plots without this image set show the saved stimulus descriptions, and the numerical panels are drawn from the same score arrays. The photographs are supplied by the dataset provider and retain their original terms. [EEG-EditBench revision](https://huggingface.co/datasets/xiaozgg/EEG-EditBench/tree/737a6709e58d243cd8d404770bf82983e3a5ae6e) · [THINGS image access and use](https://things-initiative.org/#datasets)
