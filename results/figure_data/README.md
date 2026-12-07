# Results behind the manuscript figures

From the repository root, run `python paper/plot_figures.py --from-data` to draw figures from these saved participant scores, trial counts, predictions and reconstruction examples. To draw individual figures, use their manuscript numbers, for example `python paper/plot_figures.py --from-data --figure 2 S3`. The output is in `results/data_plots/`. [Plotting instructions](../../README.md#plot-all-27-manuscript-figures)

The figure numbers below follow the manuscript and SI Appendix. Each linked folder describes the inputs for the data plot. The gallery displays the original PDFs used by the manuscript. [Original figures](../README.md#manuscript-figures)

| Figure | What is plotted | Result files |
| --- | --- | --- |
| 1 | MEG typing errors and fMRI story decoding (A–B). The viewed aircraft carrier and four edits (C), and EEG decoder scores for the viewed images and edits (D–E). | [Recording controls](recording/README.md) · [Image edits](images/README.md) |
| 2 | Word predictions under different supplied histories, participant differences in accuracy, and intracortical word decoding across instructions. | [Word history and instruction transfer](history/README.md) |
| 3 | Words corrected or made incorrect by speech rescoring, and EEG image predictions retained with the target present or absent. | [Speech and image predictions](observed_outputs/README.md) |
| S1 | MEG typing and fMRI story examples, sentence and story-window comparisons, and fMRI response encoding at four training budgets. | [Recording controls](recording/README.md) |
| S2 | Eight pairs of viewed and edited images, with a heatmap of matched-minus-mismatched EEG scores for each participant and image. | [Image edits](images/README.md) · [Selected comparisons](images/example_scores.csv) |
| S3 | Supplied histories and predictions for one word, cross-laboratory accuracy differences, and paired word-level log loss. | [Word history](history/README.md) |
| S4 | Speech word errors before and after rescoring, EEG image retrieval and correct retained yield, and a rejected image prediction. | [Speech and image predictions](observed_outputs/README.md) |
| S5 | fMRI reconstructions from one or forty training sessions, scanner-fee scenarios, EEG output counts by trial averaging and intracortical word accuracy by recording duration. | [Recording resources](resources/README.md) |
| S6 | EEG word prediction with fixed and model-generated histories, including participant effects, log loss and one decoded sentence. | [Participant effects](context/README.md) · [Sentence example and word losses](history/README.md) |
| S7 | The change in retrieval and classification when a current EEG or depth-electrode score is added to language context. | [Recording and language context](context/README.md) |
| S8 | Word retrieval and score filtering with two fixed 128-word lists that can omit the intended word. | [Candidate lists](candidates/README.md) |
| S9 | Matched-recording controls for MEG typing, fMRI story decoding, fMRI image reconstruction and intracortical speech. | [Recording controls across tasks](candidates/README.md) |
| S10 | MEG typing, motor-imagery EEG and story fMRI compared with mismatched recordings and baseline predictions. | [Recording alignment](alignment/README.md) |
| S11 | Effects of recording alignment with image refinement or language-model scoring switched off and on. | [Recording alignment](alignment/README.md) |
| S12 | Reconstruction examples for two shared NSD images across four participants, with matched or mismatched recordings and refinement off or on. One page per target. | [Images and similarity scores](reconstructions/README.md) |
| S13 | Correct and incorrect EEG image predictions retained with the viewed image present or absent from the candidate list. | [Selection outcomes](selection/README.md) |
| S14 | Error rate among retained EEG image predictions versus the fraction retained at 14 score cutoffs. | [Risk and coverage](selection/README.md) |
| S15 | EEG image retrieval from pretrained and randomly initialized CBraMod fits using single trials and four-trial averages. | [Pretraining and retrieval](pretraining_timing/README.md) |
| S16 | Intracortical prediction from shorter recording windows, fMRI story timing and MEG keystroke detection in continuous time. | [Recording duration and timing](pretraining_timing/README.md) |
| S17 | How repeated versus distinct training examples and the people or recordings used for training affect EEG image retrieval and depth-electrode classification. | [Training data comparisons](calibration/README.md) |
| S18 | Effects of additional participant or session data on ZuCo sentence retrieval and THINGS-EEG2 image retrieval. | [Calibration and session updates](calibration/README.md) |
| S19 | NSD image-feature prediction and retrieval across fMRI input-processing choices. | [Input processing](processing/README.md) |
| S20 | Effects of EEG preprocessing on image retrieval and score filtering, with the viewed image present or absent. | [Input processing](processing/README.md) |
| S21 | Depth-electrode word-class and speech classification using temporal and frequency components of the input. | [Depth-electrode input features](depth_clipping/README.md) |
| S22 | ZuCo sentence retrieval for unclipped EEG, clipped EEG and the component removed by clipping. | [EEG clipping](depth_clipping/README.md) |
| S23 | Balanced accuracy for pretrained and task-specific models on 26 NeuralBench classification tasks, with a baseline that ignores EEG. | [Benchmark comparisons](foundation/README.md) |
| S24 | Scores in the original units for the remaining ten NeuralBench tasks, and sensitivity of the overall comparison to the choice of summary. | [Benchmark comparisons](foundation/README.md) |

## Original example images and text

The data plots work offline. Figures 1 and S2 reuse the illustrated EEG-EditBench panels from the manuscript. Figures 3, S4 and S5 use the photographs in the original PDFs, and S1 uses the story excerpt shown in the manuscript. The source guides also explain how to access the original datasets. [EEG-EditBench images](images/README.md) · [THINGS-EEG2 images](observed_outputs/README.md) · [Story transcript](recording/README.md)

S12 pairs 32 saved reconstructions with the stimulus images displayed in the original PDF. To generate the S5 or S12 examples from the source image tensors, first accept the NSD data terms, then set `MINDEYE2_NSD_TERMS_ACCEPTED=1` and run the data plotting command with `--fetch-assets`. [NSD data terms](https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions) · [S5 inputs](resources/README.md) · [S12 inputs and photo credits](reconstructions/README.md)

The source guides give the licenses and credits for the short text examples and the independently sourced photographs. [Nieuwland sentence](history/README.md) · [SpanishBCBL cue](recording/README.md) · [S12 photographs](reconstructions/README.md)
