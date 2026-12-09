# Running the paper experiments

## Environment setup

Run the following commands from the repository root on Linux to create the main Python 3.12 environment. This installs the four packages from this checkout and enables MLflow tracking for new runs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./neuralfetch-repo -e ./neuralset-repo \
    -e ./neuraltrain-repo -e './neuralbench-repo[tracking]' 'transformers==4.57.6'
```

We ran the manuscript experiments on Stanford Marlowe and NCSA Delta. The recorded Marlowe environment used PyTorch 2.7.1, NumPy 2.3.5 and MNE 1.13.2. Some workflows use additional packages in the main environment, including the English spaCy vectors for EEG language and KenLM compiled for order 10 for the released MEG predictions. [EEG language setup](configs/language/README.md) · [MEG language model setup](configs/brain2qwerty/README.md#farmako-prediction-ensemble)

The catalog uses separate environments for the following model implementations. Create the ones used by your selected workflows at the paths below.

| Workflow | Python executable | Packages and setup |
| --- | --- | --- |
| SpanishBCBL MEG training and readout | `.venvs/brain2qwerty/bin/python` (3.12) | Uses the released NeuralSet, NeuralFetch and NeuralTrain 0.2.2 packages and a KenLM build with the `lmplz` executable. [Brain2Qwerty setup](configs/brain2qwerty/README.md#spanishbcbl-recordings) |
| Willett SpeechBCI RNN and 5-gram decoding | `.venvs/speechbci-cpu/bin/python` (3.9) | Uses TensorFlow 2.7, PyTorch 1.13.1 CPU and the compiled WFST decoder. [SpeechBCI CPU setup](configs/willett/README.md#rnn-and-wfst-environment) |
| Willett SpeechBCI OPT rescoring | `.venvs/speechbci-opt/bin/python` (3.9) | Uses PyTorch 2.5.1 with CUDA 12.4 and bitsandbytes 0.45.5. [OPT setup](configs/willett/README.md#opt-rescoring-environment) |
| NSD MindEye2 reconstruction | `.venvs/mindeye2/bin/python` (3.11) | Create the environment with `python3.11 -m venv .venvs/mindeye2`, then run `.venvs/mindeye2/bin/python -m pip install -r settings/configs/nsd/alignment_and_refinement_requirements.txt` to install PyTorch 2.1.0 and the SGM diffusion backend. [MindEye2 requirements](configs/nsd/alignment_and_refinement_requirements.txt) |

The [experiment catalog](experiment.yaml) specifies the execution order and the paths that each workflow reads and writes. The [configuration files](configs/) set the data locations, checkpoints and analysis parameters for each study. Before running a workflow, stage its required recordings, weights and any saved predictions or accounting records listed in the [input guide](#inputs-by-dataset).

## Cluster resources

For a full rerun, use a Linux cluster with high-memory CPU nodes, an 80 GB NVIDIA GPU and roughly 2–3 TB of working storage. The disk budget is a planning estimate based on roughly 1.1 TB of inventoried inputs plus room for other data, extraction, caches and results. Peak storage and total CPU/GPU hours for a complete rerun have not been measured.

## Running a workflow

Selecting a workflow runs just its selected stages. If it reads another workflow’s outputs, run that workflow first or supply its saved files. For example, Brain2Qwerty’s language-model comparison reads the sentence-level outputs of its recording-contribution analysis. [Workflow inputs by dataset](../experiments/README.md)

Use the following commands to list workflows for a dataset, preview a workflow, or analyze the bundled benchmark scores.

```bash
python main.py --dataset things_eeg2 --list
python main.py --experiment things_eeg2/retrieval --json
python main.py --experiment cross_dataset/benchmark_comparisons --stage analysis --execute
```

The default is a preview. Paths start at the repository root, including when you pass a different catalog with `--config`. For one selected experiment, use `--set KEY=VALUE` to override a catalog parameter. Quote YAML lists in the shell, for example `--set 'participants=[T12]'`. For permanent changes, edit the catalog or the JSON file it names.

`--stage` accepts individual phases (`download`, `setup`, `train`, `val`, `test`, `analysis`) and exact catalog names such as `train+val`. For example, to evaluate saved ZuCo clipping checkpoints, select `--experiment zuco/clipping --stage val+test+analysis`. Selecting the three phases separately also runs the evaluation. Each operation reads its prerequisite files from the configured directories. Use `--json` to inspect the selected calls, missing parameter values and stage conflicts before execution.

For the Kunz recording, `download` acquires or reuses the release archive, and `setup` prepares participant features. The joint `train+test+analysis` operation fits and evaluates the classifier. [Kunz single-participant example](configs/kunz/README.md)

In saved outputs, the file name tells you what each row represents. For example, THINGS-EEG2 retrieval writes one row per trial in `trials.csv`, and EEG language experiments list training windows in `train_windows.csv`. When you reuse an older run, its original `trial_manifest.csv` or `train_manifest.csv` can stay in place.

A catalog call can select its own interpreter with `python`. Calls inherit the workflow's interpreter when set, or use the Python running `main.py`.

An `all` execution skips entries marked `recovery: true`. Select a recovery ID directly when you have its saved inputs. `nieuwland/word_history_resumed` uses predictions from a partially completed GPU run. `nsd/input_processing_recovered` takes the completed training artifacts and the original held-out targets.

If Stieger motor-imagery training has already produced `best.ckpt`, use `--stage test` to finish its evaluation. To train in a new directory, set `output_dir` to that directory. If you also run its analysis, point `source_dir` to the new directory’s `evaluation/` subfolder and set `analysis_dir` to the destination for the summaries. For THINGS-EEG2 repetition retrieval, a new output path produces ordinary files. A successful rerun in an existing directory publishes the cohort through relative symlinks. When copying that result, include the hidden `.repetition-outputs` directory or dereference the links.

## Run logs and metrics

To read the paper’s results after cloning, open the bundled historical database or the three numerical tables. The catalog logs new executions in a separate store. [Paper results and historical MLflow UI](../results/README.md)

A fresh clone has no local run history. Executing your first workflow in the main environment creates `runs/mlflow/tracking.db` and records the workflow there. To inspect that run, start the UI from the repository root and open the address it prints. [Try the bundled EEG example](../README.md#view-your-own-workflow-runs-in-mlflow)

```bash
mlflow ui --backend-store-uri sqlite:///runs/mlflow/tracking.db --host 127.0.0.1 --port 5001
```

In the `paper-experiments` experiment, open the run named for your catalog workflow and expand its child runs. Each child corresponds to one function call and records its arguments, status, duration, console output (`console.log`) and scalar scores returned under `metrics`, `train/`, `val/` or `test/`. A step’s `metrics` setting can select additional scalar fields from a returned report. Other scientific outputs stay in the workflow’s results directory.

Native NeuralBench fits attach their Exca UID and directory as `exca_uid` and `exca_folder`. The Lightning trainer records mean training loss and available validation metrics at each fit epoch. The Kunz diagonal LDA runs directly with NumPy and scikit-learn. Its child runs record preparation counts and held-out accuracies.

The `tracking.directory` setting locates the SQLite database and local artifacts. Set `MLFLOW_TRACKING_URI` or `MLFLOW_EXPERIMENT_NAME` to use an existing tracking store or experiment. Set `tracking.mlflow: false` in the catalog to run with MLflow disabled. Listing experiments and previewing a plan require only Python and PyYAML.

<a id="inputs-by-experiment-family"></a>

## Inputs by dataset

| Dataset or collection | Inputs and run order |
| --- | --- |
| Nieuwland word EEG | Prepare the release and stimulus workbook. Run `nieuwland/word_retrieval` and then `nieuwland/held_out_sentences`. The word-history and candidate-list analyses also use language scores from `cross_dataset/language_context`, the configured GPT-2 weights and, for candidate lists, spaCy vectors. The overlap analysis needs the saved word-level predictions and audit records. [Language setup](configs/language/README.md) · [Saved word-history inputs](configs/nieuwland/README.md) |
| Brennan–Hale speech EEG | Extract the NEMAR 31-participant release to `data/brennan2019/nemar31`. Run `brennan/speech_retrieval` to produce the speech scores for the cross-dataset language comparison. [EEG, audio and stimulus files](configs/language/README.md) |
| ZuCo reading EEG and eye tracking | Prepare the ZuCo 1.0 study. The eye-tracking analyses read the normal-reading files under `data/Hollenstein2018Zuco/download/task2-NR` and local GPT-2 weights. Run `zuco/eye_and_eeg`, the fixed-window fit, and then the controls. For participant calibration, run sentence retrieval and then `zuco/calibration`. Its folds and checkpoints feed the calibration-amount and clipping comparisons. [Language setup](configs/language/README.md) · [ZuCo settings](configs/zuco/) |
| THINGS-EEG2 | Prepare the recordings and CLIP targets, then run `things_eeg2/retrieval`. Its trial tables and gallery feed the contrastive, session-transfer, preprocessing and training-data comparisons. The CBraMod fits also use pretrained weights and a CUDA device. Timing uses participant 1’s pretrained fit and 200 Hz epochs. Trial averaging uses the cohort checkpoints. The output-reliability analysis uses the CBraMod and public benchmark results, and target presence reads its counts. [Retrieval setup](#things-eeg2-retrieval) · [THINGS-EEG2 settings](configs/things_eeg2/) |
| EEG-EditBench stimuli | Run `things_eeg2/edited_images` after `things_eeg2/contrastive_retrieval` has produced the EEG queries. Its setup retrieves the edited-image gallery for those queries. [Catalog](experiment.yaml) |
| Stieger motor imagery | The recordings go under `data/moabb/Stieger2021Continuous`. Training and testing use the cohort, model and windows in the [motor-imagery settings](configs/stieger/motor_imagery.json). The analysis reads the held-out predictions. |
| Brain2Qwerty MEG typing | The recording-contribution setup obtains the Farmako scores and Spanish language model. Use KenLM 0.3.0 built with `MAX_ORDER=10`. The language-model interaction uses the resulting scores. For continuous detection, train the keystroke model on SpanishBCBL using the pinned NeuroAI libraries and `lmplz`, then build the grid from its split and use the selected checkpoint. [Model setup and commands](configs/brain2qwerty/README.md) |
| Tang narrative fMRI | Story-decoding setup retrieves the released models and perceived-speech inputs. Response encoding also needs the training stories and held-out recording. [Story-decoding settings](configs/tang/story_decoding.json) · [Response-encoding settings](configs/tang/response_encoding.json) · [Tang inputs](configs/tang/README.md) |
| NSD image reconstruction | Supply the subject releases, image and voxel indices, beta matrices and local CLIP weights. Session-budget scoring uses the released reconstructions. Alignment and refinement use MindEye2 weights and the SGM backend. For CPU reconstruction, `nsd/input_processing` prepares membership and encodes the targets before training. In that workflow, `profile_config` selects the CPU profiling settings and `config` selects the settings for target encoding, fitting and evaluation. Both default to the same file. The spatial-smoothing comparison reads the baseline and spatial evaluations. [Published NSD splits and settings](configs/nsd/README.md) · [Training settings](configs/nsd/input_processing.json) · [MindEye2 runtime dependencies](configs/nsd/alignment_and_refinement_requirements.txt) |
| Brain Treebank movie recordings | Run `brain_treebank/movie_language` on Brain Treebank Lite before the language-context, training-movie and input-feature comparisons. [Movie inputs](configs/brain_treebank/README.md) |
| Willett SpeechBCI | The workflow uses the released speech decoder and language-model assets. The RNN and WFST decoder run in the Python 3.9 CPU environment. OPT-6.7B rescoring uses its own CUDA environment. [SpeechBCI setup](configs/willett/README.md) |
| Kunz inner speech | Both instruction transfer and recording-window analysis use the released `interleavedVerbalBehaviors.zip` archive. The download stage acquires it or reuses a local copy. [Kunz setup](configs/kunz/README.md) |
| Levy typing EEG | The balanced and unweighted fits reuse Levy epochs prepared from `data/levy2026`. Run both before `levy/comparison`. The paper figures and tables do not use these fits. [Catalog](experiment.yaml) |
| Public NeuralBench scores | `cross_dataset/benchmark_comparisons` reads the bundled EEG score snapshot and task configurations. It runs directly on a fresh checkout. [Score snapshot](../docs/_static/neuralbench-results-data.json) |

Two workflows combine inputs from several recording datasets. For `cross_dataset/language_context`, first run the Nieuwland held-out sentence fit, Brennan speech retrieval and ZuCo sentence retrieval. The recording-resource analysis reads accounting records and timing measurements for Tang, THINGS-EEG2 and Kunz. [Language settings](configs/cross_dataset/language_context.json) · [Recording-resource inputs](configs/cross_dataset/README.md)

### THINGS-EEG2 retrieval

If you already have the release, make its recording directories, `image_metadata.npy`, `training_images/` and `test_images/` available under `data/things_eeg2/`. Otherwise, obtain access to the THINGS image collection and set `NEURALFETCH_THINGS_PASSWORD` to the supplied password. Run these commands from the repository root to download the study and make it available at the configured path. [THINGS image access](https://osf.io/jum2f/files/52wrx) · [Retrieval settings](configs/things_eeg2/retrieval.json)

```bash
mkdir -p data/Gifford2022Large
neuralfetch download Gifford2022Large --path data/Gifford2022Large
test -e data/things_eeg2 || ln -s Gifford2022Large/download data/things_eeg2
```

In the main Python environment, cache the frozen CLIP ViT-B/32 weights and image processor at the revision used for the paper. [CLIP configuration](../neuralbench-repo/README.md#things-eeg2-image-retrieval-with-clip)

```bash
python - <<'PYTHON'
from huggingface_hub import snapshot_download
from neuralbench.extractors import ThingsPaperCLIP

target = ThingsPaperCLIP()
snapshot_download(
    target.model_name,
    revision=target.revision,
    allow_patterns=["*.json", "*.txt", "pytorch_model.bin"],
)
PYTHON
```

The retrieval workflow prepares the image gallery, fits ridge regression for ten participants and EEGNet for participant 1, then scores retrieval against 200 held-out images.

```bash
python main.py --experiment things_eeg2/retrieval --execute
```
