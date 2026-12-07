# Figure S12 · Recording–image pairing and refinement

Each page shows one of the first two Natural Scenes Dataset (NSD) images in the study’s fixed, prescoring order of 64 targets. For each of four participants (P1, P2, P5 and P7), the figure displays reconstructions from the target’s own fMRI recording and from another image’s recording, each with refinement off and on. The number below each reconstruction is its saved CLIP cosine similarity to the target. The 32 reconstructions are paired examples. Higher similarity is possible with a mismatched recording.

## Model outputs

[scores.csv](scores.csv) contains the exact scores for the 32 displayed rows of the study’s 1,024-row `image_metrics.csv`. Each row identifies the target, source of the recording, participant, refinement setting and [PNG preview](previews/). Each 256 × 256 RGB preview uses the manuscript’s 8-bit rendering of the saved reconstruction tensor, computed as `(image * 255).astype(uint8)` for RGB values in [0, 1]. The original scores used the floating-point model outputs. The CSV includes SHA-256 digests for each PNG file and for the original contiguous floating-point tensor values.

| Original study file | SHA-256 |
| --- | --- |
| `experiments/reconstruction/pairing_and_refinement/image_metrics.csv` | `c37df683250cbcbbdf8403f77eef2849ff66bcb22aabf34d94fafcbd7ebc91c0` |
| `experiments/reconstruction/pairing_and_refinement/identity_manifest.json` | `a43ba9fdbbdef574dd7a6ae662f6241172b60187383a7ee4c9164560dc70c5d5` |
| `paper/manuscript/figures/supp_fig12_examples.provenance.json` | `7efca690cba155a72f4703bb34f6e48855393124eac8cf130fb43d983b0418d7` |

## Reference photographs

The data plot reads the target and mismatch-source photographs at left from each page of the [manuscript PDF](../../figures/figure_S12.pdf). The plotted model reconstructions and their CLIP scores come from the individual PNGs and CSV above. The three full photographs under [photos/](photos/) are licensed COCO train2017 JPEGs. [reference_images.csv](reference_images.csv) gives their hashes, NSD and COCO identifiers, source links, licenses and horizontal crop boundaries. [NSD stimulus catalogue](https://natural-scenes-dataset.s3.amazonaws.com/nsddata/experiments/nsd/nsd_stim_info_merged.csv)

| NSD ID | Photographer and photograph | License for the photo and its displayed crop | COCO source |
| ---: | --- | --- | --- |
| 7409 | [“Moose Pass” by howderfamily.com](https://www.flickr.com/photos/96225726@N08/8830730952/) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | [275902](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/000000275902.jpg) |
| 38853 | [“Dennis the Double Decker #2” by kenjonbro](https://www.flickr.com/photos/kenjonbro/9120558339/) | [CC BY-NC-SA 2.0](https://creativecommons.org/licenses/by-nc-sa/2.0/) | [282631](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/000000282631.jpg) |
| 10507 | [“Baby broccoli” by Magnus Franklin](https://www.flickr.com/photos/adjourned/7728512012/) | [CC BY-NC 2.0](https://creativecommons.org/licenses/by-nc/2.0/) | [547367](https://s3.us-east-1.amazonaws.com/images.cocodataset.org/train2017/000000547367.jpg) |

The offline data plot reproduces both manuscript pages. To read the original floating-point gallery tensors directly, users with NSD access can set `MINDEYE2_NSD_TERMS_ACCEPTED=1` after accepting the NSD terms and run `python paper/plot_figures.py --figure S12 --from-data --fetch-assets`. It retrieves the three selected rows of the pinned gallery (1.81 MB total), verifies the saved tensor hashes and caches them locally. [NSD data terms](https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions) · [Pinned MindEye2 gallery](https://huggingface.co/datasets/pscotti/mindeyev2/blob/26421f100e4c6012a35ecadb272a0ec1d999202d/evals/all_images.pt)

Natural Scenes Dataset data collection was supported by NSF IIS-1822683 and IIS-1822929. [Allen et al., 2022, *A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence*](https://doi.org/10.1038/s41593-021-00962-x)
