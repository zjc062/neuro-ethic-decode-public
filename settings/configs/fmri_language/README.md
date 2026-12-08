# Inputs for language fMRI and cross-study analyses

Run from the repository root. Relative paths in the experiment catalog and these JSON files start there. The scientific data, trained model files, predictions and allocation receipts are supplied separately.

## Tang perceived-speech decoding

The NeuralBench perceived-speech decoder uses the released GPT weights, participant encoding and word-rate models, and fMRI responses. Setup downloads these to `data/tang_native_v1`, acquires the historical NLTK English stopwords for candidate filtering, and prepares the specified RoBERTa-large scorer. The decoder uses NumPy, h5py, SciPy, Torch, Transformers and NLTK. Scoring uses bert-score 0.3.13, jiwer and the released `data_test/idf_segments.npy`. Dataset and model settings are in [tang/native.json](tang/native.json).

The default CPU setup compares the first four decoded words on S1's TRAIN story `alternateithicatom` against an archived run of the original Tang decoder. It checks all 126 ordered hypotheses, their log probabilities and embeddings, and the full 1,870-word onset schedule. It also resumes the beam from the first word and checks the result. The packaged reference was recorded with Torch 2.7.1+cu126 on CPU, NumPy 2.3.5, eight threads and deterministic algorithms. To reproduce its numerical environment, export these settings before starting Python:

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_CBWR=COMPATIBLE
```

An exact match is required for the 18 participant/condition TEST calls. For a different device, prefix length or decoder settings, set `train_reference` in the Tang JSON to a project-relative path to an independently recorded reference NPZ for that configuration. Analysis reads `prediction.npz` and `timing.npz` from each `formal/<subject>/<condition>/` under the output root and writes the participant-paired scores. Existing predictions can be scored independently. [Packaged CPU reference](../../../neuralbench-repo/neuralbench/experiments/fmri_language/tang/train_reference.npz)

## Response encoding

`fmri/response_encoding` also uses `data/tang_native_v1`. Supply the full 82-story ds003020 training collection and the held-out ds004510 `wheretheressmoke` recording. For all three participants the loader reads HDF5 BOLD matrices, WAV files, story TextGrids, the training session index and response counts. It uses the released perceived-speech GPT and vocabulary. Tang decoding setup retrieves only the subset it uses, so encoding also requires all training responses, transcripts and WAVs. The loader accepts the native `data_train`/`data_test` organization with `stimuli/<story>.wav` and equivalent local OpenNeuro tree locations described in `encoding.inputs.load_story_inputs`. Set `story_inputs` to a JSON file to supply the training order, response timing and expected response dimensions for each story. The full fit writes `outputs/fmri/response_encoding/result.json` and a colocated directory of per-voxel NPZ blocks. The analysis requires the blocks and the original BOLD inputs for target support.

## Paper evidence and reliability

The first paper analysis reads the public CBraMod pilot and cohort outputs for both initialization arms, including every participant's training completion, result reports, query identities and aligned calibration/TEST score arrays for R1 and R4. It also reads the public benchmark control's `model_task_cells.csv` and `summary.json`. The path settings are in `paper/reliability.json`. The resulting `results/paper_evidence/reliability/counts.csv` supplies the candidate-presence analysis.

The second analysis uses the paths in `paper/word_history.json`. Supply the three EEG window tables (`train_windows.csv`, `val_windows.csv` and `test_windows.csv`), TEST neural and oracle arrays, the frozen oracle-history calibration, and the nine-arm continuation summary. To replay the historical mixed-backend sensitivity, also supply the original exported files below under `data/nieuwland2018/history`.

| Export | Required contents |
| --- | --- |
| `summary.json` | The original nine-arm CPU-continuation summary, exported as `experiments/words/history_cpu_continuation/summary.json` in the study archive. |
| `metadata_complete.json` | The word-family raw-window overlap definition and TEST count. |
| `backend_registry.json` | The original index of 3,494 prediction groups, their GPU or CPU backend, and their event counts. |
| `groups/` and `cpu_groups/` | The prediction NPZ and history-audit JSON pair for each original GPU or resumed CPU group, using the basename in the registry. |
| `CPU_anchors.json` and its named NPZ | The CPU-anchor identity record, context scores, empty-prefix prior, query IDs and context lookup. |
| `profile.json` and `validation_profile/profile_*.npz` | The original 128-query validation profile and its saved generated-history groups. |

The default paper configuration reads `data/nieuwland2018/history/summary.json` from the supplied packet. After explicitly running `eeg/word/history_cpu_continuation`, you can set `original_summary` in `paper/word_history.json` to `results/eeg/word/history_cpu_continuation/summary.json` to compare the recovered values. The analysis checks all 54 arm-by-metric full-support means against the chosen summary. It also requires the original prediction arrays and history records listed above. The four support subsets reuse saved predictions. Excluding overlapping queries does not regenerate histories or establish an independent confirmatory test.

## Recording-resource ledger

`analysis/recording_resource_ledger` combines each experiment’s outcomes with its input validation and resource accounting records. Point its catalog parameters to the following four directories from the same export.

| Catalog path | Required records |
| --- | --- |
| `artifacts/encoding_budget` | `summary.json`, `validation.json`, `story_inputs.json` (called `input_manifest.json` in the original export), `input_readiness.json`, `paired_outcomes.csv` and `resource_accounting.json` |
| `artifacts/eeg_repetitions` | `summary.json`, `validation.json` and `launches.json` |
| `artifacts/word_behavior_transfer` | `summary.json`, `validation.json` and `resource_accounting.json` |
| `artifacts/inference_profile` | `inference_profile.json`; optional previously exported rate and fee tables are checked when supplied |

For historical replay, supply `analyses/prediction_scope/resource_ledger/inference_profile.json` from the study archive at `artifacts/inference_profile/inference_profile.json`. Keep the E1 encoding, E2 repetition and E3 word-transfer outcomes with their respective validation and allocation receipts from the same export. A fresh `eeg/image/frozen_embedding_cpu_profile` run writes measurements for the current host to `results/things_eeg2/frozen_embedding_cpu_profile/inference_profile.json`. A ledger for a new run needs the corresponding scientific outputs, validation, accounting and profile measurements. Fee scenarios use the dated FY27 rates in the original analysis. Nineteen unmeasured burdens remain blank.
