# Recording requirements and the outputs obtained (Figure S5)

[panel_values.json](panel_values.json) contains the values used in the manuscript’s Figure S5. The numerical results come from `fig05_resources.values.json`. Panels A–D identify the twelve images by their NSD image IDs and MindEye2 model conditions. [Plotting code](../../../paper/plots/resources.py)

| Panels | Saved result |
| --- | --- |
| A–D | Four outcome-selected P1 examples from 1,000 shared NSD images. Each triplet shows the viewed image and its one- and forty-session model reconstructions, followed by the two CLIP similarities. For an offline data plot the twelve displayed images come from the [manuscript PDF](../../figures/figure_S05.pdf), and the scores come from `panel_values.json`. |
| E | CLIP cosine, pixel correlation and structural similarity for three released MindEye2 models. Each bar is the equal-weight mean of the four participants shown as points. |
| F | Per-image CLIP changes for each participant, with the original bins and counts. The adjacent scanner-fee plot applies the internal and external 7T rates checked on 2 November 2026 to one or forty assumed billable hours. These are hypothetical USD amounts for scanner time. [CMRR rates](https://www.cmrr.umn.edu/intranet/resource_rates/) |
| G | Correct and incorrect retained EEG answers, from the same 8,000 recordings grouped into sets of one, two or four. Each repetition level supplies its own set of queries. |
| H | Held-out intracortical word accuracy by participant, word and feature window. The counts cover 1,421 trials across four participants, each evaluated at 100, 200 and 500 ms. The seven word labels pool the two instructions after predicting the joint word–instruction label. |

## Replot from released model tensors

The manuscript shows the four viewed NSD images alongside the one- and forty-session reconstructions released by Scotti et al. (2024). After accepting the provider’s NSD data terms, run the following from the repository root to regenerate the twelve images from the model tensors. The command reads about 28 MB from the published release and writes the data plot to `results/data_plots/figure_S05.pdf`. [MindEye2 paper](https://proceedings.mlr.press/v235/scotti24a.html) · [Source release](https://huggingface.co/datasets/pscotti/mindeyev2/tree/main) · [NSD terms](https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions)

```bash
MINDEYE2_NSD_TERMS_ACCEPTED=1 python paper/plot_figures.py --from-data --figure S5 --fetch-assets
```

If the MindEye2 release is already on disk, run `python paper/plots/prepare_resource_images.py --package-dir /path/to/mindeyev2 --assets-dir data/figure_assets`, then `python paper/plot_figures.py --from-data --figure S5`.

The [session-budget settings](../../../settings/configs/nsd/session_budget.json) locate each result tensor. The [figure asset settings](../../../settings/configs/figure_assets.json) specify its dimensions and byte range layout.
