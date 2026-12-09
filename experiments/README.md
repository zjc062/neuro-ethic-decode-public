# Experiment index

## Find a main figure

| Manuscript result | Question | Workflows |
| --- | --- | --- |
| [Figure 1](../results/README.md#figure-1-recording-alignment-across-decoding-tasks) | What does the correctly paired brain recording add? | [MEG typing](#brain2qwerty-typing-meg) (`recording_contribution`), [fMRI story decoding](#tang-story-listening-fmri) (`story_decoding`), and [EEG image retrieval](#things-eeg2-image-retrieval) (`edited_images`). |
| [Figure 2](../results/README.md#figure-2-word-history-and-instruction) | How does word decoding change with access to earlier words or with the participant’s instruction? | [Nieuwland reading EEG](#nieuwland-reading-eeg) (`word_history` and, for the second lab in panel B, `history_calibration_and_transfer`) and [Kunz inner speech](#kunz-inner-speech) (`instruction_transfer`). |
| [Figure 3](../results/README.md#figure-3-speech-rescoring-and-eeg-image-selection) | Which word errors does rescoring correct or introduce? Which correct and incorrect image predictions pass the score cutoff? | [Willett attempted speech](#willett-attempted-speech) (`alignment_and_rescoring`) and [THINGS-EEG2 image retrieval](#things-eeg2-image-retrieval) (`trial_averaging`, using one, two or four recordings per prediction). |

The figure gallery includes plotting commands that read the saved results in this checkout. [Supplementary Figures S1–S24](../results/README.md#supplementary-figures) · [Supplementary Tables S5, S21 and S28](../results/paper/README.md)

## Run a workflow

Click a workflow ID to open its implementation, or pass the ID to `python main.py --experiment` from the repository root. Selecting one ID schedules only that workflow. If another analysis supplies its inputs, run that analysis first or use its saved results. For example, the Nieuwland word-history comparison uses scores from a language-context analysis that first needs predictions from Nieuwland, Brennan and ZuCo. [Single-workflow commands](../README.md#examples-of-running-a-single-workflow) · [Dataset setup](../settings/README.md#inputs-by-dataset)

The tables group related analyses by dataset. The full run follows the order in the execution catalog. The two entries marked **Recovery** are available by explicit selection. [Execution catalog](../settings/experiment.yaml)

### Nieuwland reading EEG

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`nieuwland/word_retrieval`](nieuwland/word_retrieval.py) | Fit the reference decoder to retrieve a word from its EEG window. | Nieuwland EEG recordings and stimuli, plus the spaCy English word vectors. |
| [`nieuwland/held_out_sentences`](nieuwland/held_out_sentences.py) | Test word retrieval on sentence families excluded from training. | Window tables from `nieuwland/word_retrieval`, the study recordings and the original stimulus workbook. |
| [`nieuwland/word_history`](nieuwland/word_history.py) | Compare word retrieval with the true preceding words, a shared decoded history or each decoder’s own predicted history. | Windows from `nieuwland/held_out_sentences`, word scores, candidate list and calibration from `cross_dataset/language_context`, and local GPT-2 weights. |
| [`nieuwland/word_history_resumed`](nieuwland/word_history_resumed.py) | **Recovery.** Resume an interrupted word-history run on CPU. | The word-history inputs, the list of completed GPU groups and their saved predictions. |
| [`nieuwland/candidate_lists`](nieuwland/candidate_lists.py) | Compare the supplied candidate list with fixed lists of 128 words and check how often each list contains the target. | Windows and predictions from `nieuwland/held_out_sentences`, menus and scores from `cross_dataset/language_context`, and spaCy word vectors. |
| [`nieuwland/history_calibration_and_transfer`](nieuwland/history_calibration_and_transfer.py) | Calibrate generated-history scores on validation data and test transfer to the London recording site. | Fitted decoder and windows from `nieuwland/held_out_sentences`, word scores, menu and calibration from `cross_dataset/language_context`, London EEG recordings and local GPT-2 weights. |
| [`nieuwland/history_overlap`](nieuwland/history_overlap.py) | Compare saved word-history predictions across test subsets defined by overlap between EEG windows. | Windows from `nieuwland/held_out_sentences`, scores and calibration from `cross_dataset/language_context`, and the [archived prediction groups, audits and summary](../settings/configs/nieuwland/README.md). |

[EEG and language-model setup](../settings/configs/language/README.md) · [Word retrieval in Table S5, rows 4 and 9](../results/paper/s5_selected_results.csv)

### Brennan–Hale listening EEG

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`brennan/speech_retrieval`](brennan/speech_retrieval.py) | Fit a decoder to retrieve spoken words from listeners’ EEG during a story. Save held-out predictions for the language-context comparison. | The 31-listener NEMAR release, including EEG, word annotations and story audio, plus the speech target model weights. |

[EEG, stimulus and audio setup](../settings/configs/language/README.md) · [Added contribution of EEG in Table S5, row 5](../results/paper/s5_selected_results.csv)

### ZuCo reading EEG and eye tracking

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`zuco/sentence_retrieval`](zuco/sentence_retrieval.py) | Fit the reference EEG decoder to retrieve the sentence being read. | The prepared ZuCo 1.0 study and model weights for sentence targets. |
| [`zuco/eye_and_eeg`](zuco/eye_and_eeg.py) | Compare retrieval from gaze and EEG during normal reading, with and without reading duration. | ZuCo normal-reading EEG and eye recordings, stimulus text and local GPT-2 weights. |
| [`zuco/eye_and_eeg_fixed_window`](zuco/eye_and_eeg_fixed_window.py) | Compare gaze and EEG over the same first three seconds of reading. | Normal-reading recordings plus the recording table, feature cache and sentence split from `zuco/eye_and_eeg`. |
| [`zuco/calibration`](zuco/calibration/) | Test what changes when the decoder gets an earlier segment from the held-out reader, with or without sentence labels. | Raw ZuCo recordings and reference outputs from `zuco/sentence_retrieval`. |
| [`zuco/calibration_amount`](zuco/calibration_amount.py) | Compare half and full calibration segments with the same held-out reader and test set. | Prepared participant folds and source-model checkpoints from `zuco/calibration`. |
| [`zuco/clipping`](zuco/clipping.py) | Compare sentence retrieval from the full EEG signal, its clipped values and the component removed by clipping. | Prepared participant folds and sentence targets from `zuco/calibration`. |
| [`zuco/eye_and_eeg_controls`](zuco/eye_and_eeg_controls.py) | Compare participant identity, gaze position, other eye measurements and EEG when retrieving sentences, including tests on held-out readers. | Sentence split and targets from `zuco/eye_and_eeg`, plus fixed-window features and results from `zuco/eye_and_eeg_fixed_window`. |

[EEG and language-model setup](../settings/configs/language/README.md) · [Gaze and EEG results in Table S28](../results/paper/s28_zuco_retrieval.csv)

### THINGS-EEG2 image retrieval

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`things_eeg2/retrieval`](things_eeg2/retrieval.py) | Use EEG to rank 200 candidate images with ridge models for ten participants and EEGNet for participant 1. | THINGS-EEG2 recordings, image metadata, training and test images, and cached CLIP weights. |
| [`things_eeg2/contrastive_retrieval`](things_eeg2/contrastive_retrieval.py) | Train a contrastive EEG-to-image decoder for each participant. | Prepared epochs, trial tables and CLIP gallery from the retrieval workflow. |
| [`things_eeg2/edited_images`](things_eeg2/edited_images.py) | Test how often a participant’s EEG ranks the viewed image above an edited version. | Saved contrastive retrieval queries and the EEG-EditBench image pairs downloaded during setup. |
| [`things_eeg2/session_transfer`](things_eeg2/session_transfer.py) | Compare retrieval in the training sessions and held-out sessions, switching which sessions are held out for three participants. | Prepared epochs, trial tables and CLIP gallery from retrieval. |
| [`things_eeg2/session_calibration`](things_eeg2/session_calibration.py) | Measure how calibration on session 3 changes retrieval on session 4. | Early-to-late fits, queries and scores from session transfer, plus the prepared retrieval data. |
| [`things_eeg2/input_processing`](things_eeg2/input_processing/) | Compare EEG preprocessing choices using the same images and ridge retrieval task. | Raw recordings, ridge fits and saved control scores from retrieval, and the CLIP gallery. |
| [`things_eeg2/repeated_or_distinct_images`](things_eeg2/repeated_or_distinct_images/) | Compare repeated presentations with more distinct training images at a fixed trial count. | Prepared retrieval data and CLIP features, saved contrastive queries and the bundled trial selections. |
| [`things_eeg2/training_participants`](things_eeg2/training_participants.py) | Compare training on two versus four people at a matched trial count and test transfer to other people. | Prepared retrieval data and CLIP features, saved contrastive queries and the bundled trial selections. |
| [`things_eeg2/cbramod_pretraining`](things_eeg2/cbramod_pretraining.py) | Compare randomly initialized and pretrained CBraMod decoders on the same image retrieval task. | Raw recordings, retrieval trial tables and CLIP targets, pretrained CBraMod weights, and a CUDA device for fitting. |
| [`things_eeg2/inference_time`](things_eeg2/inference_time.py) | Measure CPU time for a single EEG embedding from participant 1. | Participant 1’s pretrained CBraMod checkpoint, training record, 200 Hz epochs and retrieval trial table. |
| [`things_eeg2/trial_averaging`](things_eeg2/trial_averaging.py) | Compare a single EEG presentation with averages of two or four presentations using frozen decoders. | Checkpoints, image queries and scores from `cbramod_pretraining`, 200 Hz EEG epochs and retrieval trial tables. |
| [`things_eeg2/output_reliability`](things_eeg2/output_reliability.py) | Count correct, incorrect and rejected outputs and measure how coverage changes with the acceptance threshold. | Reports, scores and cohort summary from `cbramod_pretraining`, plus the outputs of `cross_dataset/benchmark_comparisons`. |
| [`things_eeg2/target_presence`](things_eeg2/target_presence.py) | Estimate the precision of accepted outputs as the fraction of trials with a target in the candidate set changes. | The `counts.csv` file from `output_reliability`. |

[Recording and image setup](../settings/README.md#things-eeg2-retrieval) · [Viewed and edited images in Figure S2](../results/figures/figure_S02.pdf) · [CBraMod pretraining in Figure S15](../results/figures/figure_S15.pdf)

### Stieger motor imagery EEG

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`stieger/motor_imagery`](stieger/motor_imagery/) | Classify four motor-imagery cue conditions in held-out participants and compare aligned EEG with mismatched recordings and a baseline. | Stieger2021Continuous recordings under `data/moabb/Stieger2021Continuous`. The analysis stage reads saved evaluation outputs. |

[Motor-imagery settings](../settings/configs/stieger/motor_imagery.json) · [Recording controls in Figure S10](../results/figures/figure_S10.pdf)

### Brain2Qwerty typing MEG

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`brain2qwerty/recording_contribution`](brain2qwerty/recording_contribution.py) | Compare character errors for aligned recordings, donor recordings and a prior-only decoder on the same 190 sentences. | Setup downloads Farmako’s five prediction tables and Spanish nine-gram language model. The KenLM reader must support order nine. |
| [`brain2qwerty/language_model_interaction`](brain2qwerty/language_model_interaction/) | Measure how language-model scoring changes the advantage of correctly paired MEG for the prompted and typed sentences. | The prepared Farmako ensemble, donor assignments and saved decoding results from `brain2qwerty/recording_contribution`. |
| [`brain2qwerty/decoder_training`](brain2qwerty/decoder_training/) | Train a pooled keystroke decoder on SpanishBCBL recordings and score held-out typing. | The SpanishBCBL MEG files and event logs, the native Python environment and KenLM’s `lmplz` executable. |
| [`brain2qwerty/continuous_detection`](brain2qwerty/continuous_detection/) | Detect key presses on a fixed clock and compare MEG plus timing with timing alone on one recording. | The original recording and the checkpoint, frozen settings and keystroke split table from `brain2qwerty/decoder_training`. |

[Decoder and language-model setup](../settings/configs/brain2qwerty/README.md) · [Character errors in Table S5, rows 1 and 8](../results/paper/s5_selected_results.csv)

### Tang story-listening fMRI

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`tang/story_decoding`](tang/story_decoding/) | Compare matched, time-shifted and language-model-only story decoding under two word-timing conditions. | Setup downloads the released participant models, GPT, recordings and scorer, then checks the decoder on a training story. Analysis alone uses saved predictions and timing files with the scoring assets. |
| [`tang/response_encoding`](tang/response_encoding/) | Predict voxel responses with acoustic and timing features, then measure what contextual word features add at four training durations. | The full 82-story training set, the held-out story, fMRI responses, audio, word alignments and released GPT. Story-decoding setup downloads only a subset of these inputs. |

[Story and model inputs](../settings/configs/tang/README.md) · [Story decoding in Table S5, row 2](../results/paper/s5_selected_results.csv)

### Natural Scenes Dataset fMRI

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`nsd/session_budget`](nsd/session_budget.py) | Score released MindEye2 reconstructions after one or forty training sessions and measure the effect of image refinement at forty sessions. | After accepting the NSD terms, set `MINDEYE2_NSD_TERMS_ACCEPTED=1` for setup to download reconstructions, target images and IDs. Scoring uses CLIP ViT-B/32. |
| [`nsd/alignment_and_refinement`](nsd/alignment_and_refinement/) | Reconstruct 64 images with matched or mismatched fMRI, with and without refinement, and score them against the 1,000-image gallery. | MindEye2 test trial records, voxel responses, checkpoints, generation models, gallery images and IDs. Scoring can reuse the `nsd/session_budget` gallery features or encode the reference images directly. |
| [`nsd/input_processing`](nsd/input_processing/) | Compare centering, standardization and dimensionality reduction for predicting image features from fMRI and retrieving the viewed image. | The local MindEye2 trial archives, participant and shared-image indices, voxel-response matrices, stimulus and test images, and cached CLIP weights. Setup builds the splits and training targets. |
| [`nsd/spatial_smoothing`](nsd/input_processing/) | Test whether smoothing neighboring voxels changes feature prediction and image retrieval relative to the standardized baseline. | Splits, targets and baseline evaluation from `nsd/input_processing`, plus participant ROI masks or their saved voxel coordinates. |
| [`nsd/input_processing_recovered`](nsd/input_processing/recovery.py) | **Recovery.** Resume the historical baseline and smoothing evaluations from their saved fits. | The saved fits from both processing workflows and the original archived `TEST_targets.pt`. |

[NSD inputs and published splits](../settings/configs/nsd/README.md) · [Pairing and preprocessing in Table S5, rows 7 and 12](../results/paper/s5_selected_results.csv)

### Brain Treebank depth electrodes

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`brain_treebank/movie_language`](brain_treebank/movie_language.py) | Train on one movie and test on another to decode part of speech, word surprisal and speech presence. | Setup downloads 12 recordings from six participants, transcripts and aligned event tables. |
| [`brain_treebank/language_context`](brain_treebank/language_context.py) | Measure how much the recording improves verb versus noun prediction given the task alone or the preceding five words. | Movie recordings and annotations, plus the cached features and predictions from `movie_language`. |
| [`brain_treebank/training_movie`](brain_treebank/training_movie.py) | Compare training on the same movie or a different movie, with matched training counts and identical test events. | Cached movie features and reference predictions from `movie_language`. |
| [`brain_treebank/input_features`](brain_treebank/input_features.py) | Compare normalization, referencing and the time, frequency and phase components of the signal. | Movie recordings and annotations, plus the fold event tables and reference predictions from `movie_language`. |

[Movie recordings and annotations](../settings/configs/brain_treebank/README.md) · [Part-of-speech results in Table S5, row 6](../results/paper/s5_selected_results.csv)

### Willett attempted speech

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`willett/alignment_and_rescoring`](willett/alignment_and_rescoring/) | Compare word errors on matched and mismatched recordings using 5-gram decoding with and without OPT rescoring. | Stage the three Dryad archives and prepare the [CPU and CUDA environments](../settings/configs/willett/README.md). The analysis stage alone can use saved `paired_rows.jsonl`. |

[Word errors before and after rescoring in Table S21](../results/paper/s21_speechbci_errors.csv)

### Kunz inner speech

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`kunz/instruction_transfer`](kunz/instruction_transfer.py) | Test whether a seven-word decoder trained under one instruction transfers to trials collected under the other. | The download stage fetches or reuses the 777 MB Dryad archive `interleavedVerbalBehaviors.zip`. |
| [`kunz/recording_window`](kunz/recording_window.py) | Decode the cued word and instructed behavior using the first 100, 200 or 500 ms after the go cue on the same held-out trials. | The same Dryad archive, which this workflow can fetch or reuse directly. |

[Dryad setup and single-participant example](../settings/configs/kunz/README.md) · [Word accuracy by recording duration in Table S5, row 10](../results/paper/s5_selected_results.csv)

### Cross-dataset analyses

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`cross_dataset/language_context`](cross_dataset/language_context.py) | Choose how to combine EEG and language scores on validation data, then compare EEG alone, context alone and both together on held-out words or sentences. | Validation and test windows and predictions from `nieuwland/held_out_sentences`, `brennan/speech_retrieval` and `zuco/sentence_retrieval`, plus local GPT-2 weights. |
| [`cross_dataset/benchmark_comparisons`](cross_dataset/benchmark_comparisons.py) | Compare pretrained and task-specific EEG models across 36 public benchmark tasks. | The bundled NeuralBench score snapshot and task definitions. |
| [`cross_dataset/recording_resources`](cross_dataset/recording_resources/) | Compare recording time and computing resources across Tang story encoding, THINGS-EEG2 trial averaging and Kunz instruction transfer. | The three sets of study results with their validation files, allocation records and a saved CPU inference profile. The [input list](../settings/configs/cross_dataset/README.md#recording-resource-ledger) names the files to stage from the same export. |

[Cross-dataset settings](../settings/configs/cross_dataset/README.md) · [EEG classification benchmarks in Figure S23](../results/figures/figure_S23.pdf) · [Other tasks and sensitivity analyses in Figure S24](../results/figures/figure_S24.pdf)

### Levy typing EEG

The catalog runs these three historical workflows by default. The manuscript figures and tables cover the datasets above.

| Workflow ID | What it compares or produces | Required inputs |
| --- | --- | --- |
| [`levy/class_balanced`](levy/typing_fit.py) | Decode keystrokes with a class-balanced loss and select the fit by validation balanced accuracy. | Levy typing recordings and event logs under `data/levy2026`. |
| [`levy/unweighted`](levy/typing_fit.py) | Decode the same keystrokes with an unweighted loss and select the fit by validation accuracy. | The same Levy release and sentence split. Setup prepares or reuses the same EEG epochs. |
| [`levy/comparison`](levy/typing_compare.py) | Compare held-out metrics from the two training recipes. | The `eegnet_results.json` files from both Levy fits. |
