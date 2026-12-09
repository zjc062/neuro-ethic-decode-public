# THINGS-EEG2 settings

The image retrieval workflows use EEG from participants viewing objects in THINGS-EEG2. Run from the repository root. To inspect a workflow's stages and input files, use its catalog name, for example `python main.py --experiment things_eeg2/edited_images --json`.

| Analysis | Settings |
|---|---|
| Prepare image features and fit retrieval models | [Image folders and CLIP encoder](image_features.json), [EEG trial selection and model settings](retrieval.json), [EEGNet optimization and bootstrap summaries](retrieval_training.json), [contrastive training](contrastive_retrieval.json) |
| Compare original and edited images | [EEG-EditBench source, edit-pair file, scoring prompt and evaluation settings](edited_images.json) |
| Transfer and calibrate across sessions | [Training and test sessions](session_transfer.json), [calibration design](session_calibration.json) |
| Compare waveform processing | [Waveform transforms, timing probes and contrasts](input_processing.json), [probe trial memberships by participant, session and onset sample](input_processing_trials.csv) |
| Compare training on repeated or distinct images | [Matched training conditions](repeated_or_distinct_images.json), [published trial assignments](repeated_or_distinct_images_trials.csv) |
| Compare training on different participants | [Participant groups and training budget](training_participants.json), [published trial assignments](training_participants_trials.csv) |
| Fit and evaluate CBraMod | [Pretrained weights and fine-tuning](cbramod_pretraining.json), [inference timing](inference_time.json), [trial averaging](trial_averaging.json), [output reliability](output_reliability.json), [target prevalence](target_presence.json) |

The image encoder reads the Hugging Face model and processor from the local cache. The default model is `openai/clip-vit-base-patch32`. For pretrained CBraMod fits, place the released `model.safetensors` at the `backbone_weights` path in the fine-tuning settings. [CLIP model](https://huggingface.co/openai/clip-vit-base-patch32) · [CBraMod pretrained weights](https://huggingface.co/braindecode/cbramod-pretrained)

For the two training-design comparisons, the `training_trials` table lists the observations used in the paper. For a different cohort, omit that setting to generate assignments using the original selection rule and the configured seed.

## CBraMod output reliability

The `things_eeg2/output_reliability` workflow reads the public CBraMod pilot and cohort outputs for both initialization arms, including every participant's training completion, result reports, query identities and aligned calibration/TEST score arrays for R1 and R4. It also reads the public benchmark control's `model_task_cells.csv` and `summary.json`. The path settings are in [output_reliability.json](output_reliability.json). The resulting `results/paper_evidence/reliability/counts.csv` supplies `things_eeg2/target_presence`.
