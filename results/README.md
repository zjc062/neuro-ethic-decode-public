# Results for the 11 recording datasets

Browse the [three main figures](#manuscript-figures), [supplementary figures](#supplementary-figures) or [MLflow run history](#browse-the-historical-runs). The paper tables give the reported estimates in their original units, sample sizes and uncertainty across all 11 recording datasets. [Tables S5, S21 and S28 by dataset](paper/README.md)

## Manuscript figures

From the repository root, run these commands in a Python 3.12 environment to draw all 27 figures on CPU. The plotter reads the bundled results and writes PDFs to `results/plotted_figures/`. Each figure below also has a command to draw it on its own.

```bash
python -m pip install -r paper/requirements.txt
python paper/plot_figures.py
```

These previews show the default offline output. Add `--fetch-assets` to include optional stimulus photos or the original story excerpt as described in the source guides. To rerun an underlying experiment, first set up its environment and inputs. [Figure data and optional assets](figure_data/README.md#original-example-images-and-text) · [Experiment setup](../settings/README.md#inputs-by-experiment-family)

### Figure 1. Recording alignment across decoding tasks

Across 19 people typing sentences, the mean character error rate was 28.9% with aligned MEG recordings and 74.5% after permuting the recordings. Panel B shows story decoding for three fMRI participants. In A and B, each line connects one participant’s scores and the labels give the group means. In C, the EEG decoder favored the viewed aircraft carrier over the color edit for 2 of 10 participants and over the background edit for 8 of 10. D and E summarize the comparisons across images. [MEG and fMRI results](figure_data/recording/README.md) · [Individual EEG comparisons](figure_data/images/example_scores.csv)

![Figure 1. MEG typing error, fMRI story recall and EEG preference for viewed images under recording controls.](figures/figure_1.png)

```bash
python paper/plot_figures.py --figure 1
```

To see the viewed photograph and the four edits in panel C, run `python paper/plot_figures.py --figure 1 --fetch-assets`. To rerun the MEG typing comparison in panel A after setup, use `python main.py --experiment meg/typing/meg_prior_and_pairing --execute`. [Original stimulus and edits on EEG-EditBench](https://huggingface.co/datasets/xiaozgg/EEG-EditBench/tree/737a6709e58d243cd8d404770bf82983e3a5ae6e/data/images/00001_aircraft_carrier)

### Figure 2. Word history and instruction

Across 222 participants, mean word accuracy with EEG was 31.0% when the decoder received the true preceding words and 2.8% when it used its own earlier predictions. The lower panels show how intracortical word decoding transfers between instructions. [Participant accuracies and instruction-transfer scores](figure_data/history/README.md)

![Figure 2. A decoded sentence, EEG word accuracy under different word histories, and intracortical word decoding across instructions.](figures/figure_2.png)

```bash
python paper/plot_figures.py --figure 2
```

To rerun the EEG history comparison once the saved neural and language-model scores are in place, use `python main.py --experiment eeg/word/history_condition_comparison --execute`.

### Figure 3. Speech rescoring and EEG image selection

On the same 591 attempted utterances from one participant, OPT rescoring reduced word errors from 595 to 499 across 3,605 reference words. Panels A–C show both corrections and newly introduced errors. The remaining panels show which EEG image predictions passed the score cutoff when the viewed image was present or absent from the candidate list. [Speech error counts](paper/s21_speechbci_errors.csv) · [Speech and image predictions](figure_data/observed_outputs/README.md)

![Figure 3. Words corrected or made incorrect by rescoring, and correct or incorrect EEG image predictions retained by the decoder.](figures/figure_3.png)

```bash
python paper/plot_figures.py --figure 3
```

To rerun the speech analysis from the released decoder, use `python main.py --experiment ieeg/speech/speechbci_decoding_and_rescoring --execute` after setting up the CPU decoder and GPU rescoring environments. [SpeechBCI setup](../settings/configs/ieeg/README.md#willett-speech-decoding)

### Supplementary figures

Expand a figure to see its panels, the command to redraw it and the saved inputs.

<details>
<summary>Figure S1 · Recording controls for MEG typing and fMRI story decoding</summary>

![Example sentences, decoding differences by sentence or story window, and fMRI encoding at four training budgets.](figures/figure_S01.png)

```bash
python paper/plot_figures.py --figure S1
```

[Saved results and sources](figure_data/recording/README.md)

</details>

<details>
<summary>Figure S2 · EEG responses to viewed images and edited alternatives</summary>

![Image edits by class and matched-minus-mismatched EEG scores across 10 participants and 200 images.](figures/figure_S02.png)

```bash
python paper/plot_figures.py --figure S2
```

Each dot in B–E is one participant’s held-out decision for the indicated edit. For the stimulus pairs shown in the manuscript, add `--fetch-assets`. [Individual decisions and score margins](figure_data/images/example_scores.csv) · [Image sources](figure_data/images/README.md)

</details>

<details>
<summary>Figure S3 · Word histories, participant accuracy and word-level loss</summary>

![Word prefixes for a decoded example, participant accuracy gains and paired held-out word losses.](figures/figure_S03.png)

```bash
python paper/plot_figures.py --figure S3
```

[Saved results and sources](figure_data/history/README.md)

</details>

<details>
<summary>Figure S4 · Speech errors and rejected EEG image predictions</summary>

![Speech error rates with matched and mismatched recordings, image retrieval and an example rejected by its score.](figures/figure_S04.png)

```bash
python paper/plot_figures.py --figure S4
```

[Saved results and sources](figure_data/observed_outputs/README.md)

</details>

<details>
<summary>Figure S5 · Recording time, scanner fees and decoding performance</summary>

![Reconstruction similarity at two fMRI training budgets, scanner-fee scenarios, EEG trial averaging and intracortical word accuracy by recording duration.](figures/figure_S05.png)

```bash
python paper/plot_figures.py --figure S5
```

Panels A–D show the original model scores for the same four reconstruction examples at one and forty training sessions. To display the corresponding image triplets, follow the [S5 source and access instructions](figure_data/resources/README.md#show-the-original-image-triplets).

</details>

<details>
<summary>Figure S6 · EEG word prediction with fixed and model-generated histories</summary>

![Participant-level changes in word prediction, log losses and a sentence example.](figures/figure_S06.png)

```bash
python paper/plot_figures.py --figure S6
```

[Saved results and sources](figure_data/context/README.md) · [Sentence and word losses](figure_data/history/README.md)

</details>

<details>
<summary>Figure S7 · Adding the current recording to language context</summary>

![Word retrieval and classification with language context alone or with EEG or depth-electrode scores.](figures/figure_S07.png)

```bash
python paper/plot_figures.py --figure S7
```

[Saved results and sources](figure_data/context/README.md)

</details>

<details>
<summary>Figure S8 · Word retrieval when the candidate list omits the target</summary>

![Retrieval and score filtering for two fixed 128-word lists.](figures/figure_S08.png)

```bash
python paper/plot_figures.py --figure S8
```

[Saved results and sources](figure_data/candidates/README.md)

</details>

<details>
<summary>Figure S9 · Recording controls across four decoding tasks</summary>

![Matched recordings and controls for MEG typing, fMRI story decoding, fMRI reconstruction and intracortical speech.](figures/figure_S09.png)

```bash
python paper/plot_figures.py --figure S9
```

[Saved results and sources](figure_data/candidates/README.md)

</details>

<details>
<summary>Figure S10 · Recording alignment and baseline predictions</summary>

![MEG typing, motor-imagery EEG and story fMRI with aligned recordings, mismatches and baselines.](figures/figure_S10.png)

```bash
python paper/plot_figures.py --figure S10
```

[Saved results and sources](figure_data/alignment/README.md)

</details>

<details>
<summary>Figure S11 · Recording alignment with refinement or rescoring</summary>

![Alignment effects with image refinement or language-model scoring switched on or off.](figures/figure_S11.png)

```bash
python paper/plot_figures.py --figure S11
```

[Saved results and sources](figure_data/alignment/README.md)

</details>

<details>
<summary>Figure S12 · fMRI reconstructions for two shared images</summary>

![Target 1. Matched and mismatched fMRI reconstructions with and without refinement, across four participants.](figures/figure_S12_page_1.png)

![Target 2. Matched and mismatched fMRI reconstructions with and without refinement, across four participants.](figures/figure_S12_page_2.png)

```bash
python paper/plot_figures.py --figure S12
```

The reference photos are cropped from images by howderfamily.com, kenjonbro and Magnus Franklin. [Reconstruction scores](figure_data/reconstructions/scores.csv) · [Photo credits and licenses](figure_data/reconstructions/README.md#reference-photographs)

</details>

<details>
<summary>Figure S13 · Correct and incorrect EEG image predictions after filtering</summary>

![Retained EEG image predictions when the viewed image is present or absent.](figures/figure_S13.png)

```bash
python paper/plot_figures.py --figure S13
```

[Saved results and sources](figure_data/selection/README.md)

</details>

<details>
<summary>Figure S14 · Error rate versus coverage for EEG image predictions</summary>

![Error among retained predictions and fraction retained across fourteen score cutoffs.](figures/figure_S14.png)

```bash
python paper/plot_figures.py --figure S14
```

[Saved results and sources](figure_data/selection/README.md)

</details>

<details>
<summary>Figure S15 · Pretrained and randomly initialized EEG image decoders</summary>

![CBraMod retrieval on single EEG trials and four-trial averages under two initializations.](figures/figure_S15.png)

```bash
python paper/plot_figures.py --figure S15
```

[Saved results and sources](figure_data/pretraining_timing/README.md)

</details>

<details>
<summary>Figure S16 · Recording windows and continuous-time decoding</summary>

![Intracortical word prediction with shorter windows, fMRI story timing and MEG keystroke detection.](figures/figure_S16.png)

```bash
python paper/plot_figures.py --figure S16
```

[Saved results and sources](figure_data/pretraining_timing/README.md)

</details>

<details>
<summary>Figure S17 · Repeated and distinct training examples</summary>

![Effects of training examples, participants and recordings on EEG retrieval and depth-electrode classification.](figures/figure_S17.png)

```bash
python paper/plot_figures.py --figure S17
```

[Saved results and sources](figure_data/calibration/README.md)

</details>

<details>
<summary>Figure S18 · Adding participant and session data</summary>

![ZuCo sentence retrieval and THINGS-EEG2 image retrieval with additional calibration data.](figures/figure_S18.png)

```bash
python paper/plot_figures.py --figure S18
```

[Saved results and sources](figure_data/calibration/README.md)

</details>

<details>
<summary>Figure S19 · fMRI preprocessing and image retrieval</summary>

![NSD image-feature prediction and retrieval under different fMRI input-processing choices.](figures/figure_S19.png)

```bash
python paper/plot_figures.py --figure S19
```

[Saved results and sources](figure_data/processing/README.md)

</details>

<details>
<summary>Figure S20 · EEG preprocessing and image selection</summary>

![Image retrieval and score filtering under different EEG preprocessing choices.](figures/figure_S20.png)

```bash
python paper/plot_figures.py --figure S20
```

[Saved results and sources](figure_data/processing/README.md)

</details>

<details>
<summary>Figure S21 · Temporal and frequency features in depth recordings</summary>

![Depth-electrode word-class and speech classification from temporal and frequency inputs.](figures/figure_S21.png)

```bash
python paper/plot_figures.py --figure S21
```

[Saved results and sources](figure_data/depth_clipping/README.md)

</details>

<details>
<summary>Figure S22 · EEG clipping and sentence retrieval</summary>

![ZuCo retrieval with unclipped EEG, clipped EEG and the component removed by clipping.](figures/figure_S22.png)

```bash
python paper/plot_figures.py --figure S22
```

[Saved results and sources](figure_data/depth_clipping/README.md)

</details>

<details>
<summary>Figure S23 · Balanced accuracy on 26 EEG classification tasks</summary>

![Pretrained and task-specific models compared with a baseline that ignores EEG.](figures/figure_S23.png)

```bash
python paper/plot_figures.py --figure S23
```

[Saved results and sources](figure_data/foundation/README.md)

</details>

<details>
<summary>Figure S24 · Ten additional EEG tasks and benchmark sensitivity</summary>

![Scores in the original task units and sensitivity to the choice of summary across tasks.](figures/figure_S24.png)

```bash
python paper/plot_figures.py --figure S24
```

[Saved results and sources](figure_data/foundation/README.md)

</details>

To rerun the benchmark analysis behind S23–S24, use the main experiment environment with MLflow tracking. The command reads the bundled scores for 36 tasks and writes `summary.json` and `model_task_cells.csv` under `results/controls/public_benchmark/`. [Experiment environment setup](../settings/README.md#environment-setup)

```bash
python main.py --experiment project/shared/public_benchmark_controls --stage analysis --execute
```

## Browse the historical runs

The repository includes a portable SQLite copy of the paper’s MLflow records. From the repository root, install the version used to check the database and start the UI.

```bash
python -m pip install 'mlflow==3.18.0'
mlflow ui --backend-store-uri 'sqlite+pysqlite:///file:results/mlflow/tracking.db?mode=ro&uri=true' --host 127.0.0.1 --port 5000
```

Open **Experiments** and start with **neuro-ethic-decode**. Select a run to see its parameters and status. Under **Metrics**, select a metric to inspect recorded values by step. The `neuroai.family` tag groups runs by analysis family. [Open the local MLflow UI](http://127.0.0.1:5000)

| MLflow experiment | Runs | Contents |
| --- | ---: | --- |
| `neuro-ethic-decode` | 278 | Primary study runs and analyses |
| `neuro-ethic-decode Slurm jobs` | 2,264 | Scheduler jobs and attempts |
| `neuro-ethic-decode archive` | 271 | Includes 172 typing records (such as EEG and eye-signal comparisons), 60 image records (such as retrieval with different amounts of participant training data) and 16 reconstruction records. |

The snapshot preserves all 2,813 original run IDs, statuses and timestamps, 460 parent–child links and 60,867 metric observations. The source store includes failed and cancelled attempts. The public copy retains scientific parameters and selected tags. Raw artifact files, run notes, machine paths and internal log references stay in the research archive. Use the CSVs above for the manuscript values and the database for the run history. [SQLite database](mlflow/tracking.db)

The figure lookup lists the run IDs associated with each figure in the earlier manuscript layout (main figures 1–5 and supplementary figures S1–S19). The paper tables above use the PNAS numbering. [Historical figure-to-run lookup](mlflow/figure_runs.tsv)
