# Running the paper experiments

## Environment setup

Run the following commands from the repository root on Linux to create the main Python 3.12 environment. This installs the four packages from this checkout and enables MLflow tracking for new runs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./neuralfetch-repo -e ./neuralset-repo \
    -e ./neuraltrain-repo -e './neuralbench-repo[tracking]' 'transformers==4.57.6'
```

We ran the manuscript experiments on Stanford Marlowe and NCSA Delta. The recorded Marlowe environment used PyTorch 2.7.1, NumPy 2.3.5 and MNE 1.13.2. Some workflows use additional packages in the main environment, including the English spaCy vectors for EEG language and KenLM compiled for order 10 for the released MEG predictions. [EEG language setup](configs/eeg_language/README.md) · [MEG language model setup](../neuralbench-repo/neuralbench/experiments/meg/README.md#farmako-prediction-ensemble)

The catalog uses separate environments for the following model implementations. Create the ones used by your selected workflows at the paths below.

| Workflow | Python executable | Packages and setup |
| --- | --- | --- |
| SpanishBCBL MEG training and readout | `.venvs/brain2qwerty/bin/python` (3.12) | Uses the released NeuralSet, NeuralFetch and NeuralTrain 0.2.2 packages and a KenLM build with the `lmplz` executable. [Brain2Qwerty setup](../neuralbench-repo/neuralbench/experiments/meg/README.md#spanishbcbl-recordings) |
| Willett SpeechBCI RNN and 5-gram decoding | `.venvs/speechbci-cpu/bin/python` (3.9) | Uses TensorFlow 2.7, PyTorch 1.13.1 CPU and the compiled WFST decoder. [SpeechBCI CPU setup](configs/ieeg/README.md#rnn-and-wfst-environment) |
| Willett SpeechBCI OPT rescoring | `.venvs/speechbci-opt/bin/python` (3.9) | Uses PyTorch 2.5.1 with CUDA 12.4 and bitsandbytes 0.45.5. [OPT setup](configs/ieeg/README.md#opt-rescoring-environment) |
| NSD MindEye2 reconstruction | `.venvs/mindeye2/bin/python` (3.11) | Create the environment with `python3.11 -m venv .venvs/mindeye2`, then run `.venvs/mindeye2/bin/python -m pip install -r settings/configs/nsd/pairing/requirements_native.txt` to install PyTorch 2.1.0 and the SGM diffusion backend. [MindEye2 requirements](configs/nsd/pairing/requirements_native.txt) |

The [experiment catalog](experiment.yaml) specifies the execution order and the paths that each workflow reads and writes. The [configuration files](configs/) set the data locations, checkpoints and analysis parameters for each study. Before running a workflow, stage its required recordings, weights and any saved predictions or accounting records listed in the [input guide](#inputs-by-experiment-family).

## Cluster resources

For a full rerun, use a Linux cluster with high-memory CPU nodes, an 80 GB NVIDIA GPU and roughly 2–3 TB of working storage. The disk budget is a planning estimate based on roughly 1.1 TB of inventoried inputs plus room for other data, extraction, caches and results. Peak storage and total CPU/GPU hours for a complete rerun have not been measured.

## Running a workflow

List the experiments for a dataset, inspect the arguments for one workflow, or run a single analysis on the bundled benchmark scores.

```bash
python main.py --dataset things_eeg2 --list
python main.py --experiment eeg/image/frozen_retrieval_reference --json
python main.py --experiment project/shared/public_benchmark_controls --stage analysis --execute
```

The default is a preview. Paths start at the repository root, including when you pass a different catalog with `--config`. For one selected experiment, use `--set KEY=VALUE` to override a catalog parameter. Quote YAML lists in the shell, for example `--set 'participants=[T12]'`. For permanent changes, edit the catalog or the JSON file it names.

`--stage` accepts individual phases (`download`, `setup`, `train`, `val`, `test`, `analysis`) and exact catalog names such as `train+val`. For example, to evaluate saved ZuCo clipping checkpoints, select `eeg/sentence/clipping_full_execution --stage val+test+analysis`. Selecting the three phases separately also runs the evaluation. Each operation reads its prerequisite files from the configured directories. Use `--json` to inspect the selected calls, missing parameter values and stage conflicts before execution.

For the Kunz recording, `download` acquires or reuses the release archive, and `setup` prepares participant features. The joint `train+test+analysis` operation fits and evaluates the classifier. [Kunz single-participant example](configs/ieeg/README.md#kunz-inner-speech)

In saved outputs, the file name tells you what each row represents. For example, THINGS-EEG2 retrieval writes one row per trial in `trials.csv`, and EEG language experiments list training windows in `train_windows.csv`. When you reuse an older run, its original `trial_manifest.csv` or `train_manifest.csv` can stay in place.

A catalog call can select its own interpreter with `python`. Calls inherit the workflow's interpreter when set, or use the Python running `main.py`.

An `all` execution skips entries marked `recovery: true`. Select a recovery ID directly when you have its saved inputs. The word-history CPU continuation uses predictions from a partially completed GPU run. NSD evaluation recovery takes the completed training artifacts and the original held-out targets.

If Stieger motor-imagery training has already produced `best.ckpt`, use `--stage test` to finish its evaluation. To train a new model, set `output_dir` to a new directory. For THINGS-EEG2 repetition retrieval, a new output path produces ordinary files. A successful rerun in an existing directory publishes the cohort through relative symlinks. When copying that result, include the hidden `.repetition-outputs` directory or dereference the links.

## Run logs and metrics

To read the paper’s results after cloning, open the bundled historical database or the three numerical tables. The catalog logs new executions in a separate store. [Paper results and historical MLflow UI](../results/README.md)

A fresh clone has no local run history. Executing your first workflow in the main environment creates `runs/mlflow/tracking.db` and records the workflow there. To inspect that run, start the UI from the repository root and open the address it prints. [Try the bundled EEG example](../README.md#view-your-own-workflow-runs-in-mlflow)

```bash
mlflow ui --backend-store-uri sqlite:///runs/mlflow/tracking.db --host 127.0.0.1 --port 5001
```

In the `paper-experiments` experiment, open the run named for your catalog workflow and expand its child runs. Each child corresponds to one function call and records its arguments, status, duration, console output (`console.log`) and scalar scores returned under `metrics`, `train/`, `val/` or `test/`. A step’s `metrics` setting can select additional scalar fields from a returned report. Other scientific outputs stay in the workflow’s results directory.

Native NeuralBench fits attach their Exca UID and directory as `exca_uid` and `exca_folder`. The Lightning trainer records mean training loss and available validation metrics at each fit epoch. The Kunz diagonal LDA runs directly with NumPy and scikit-learn. Its child runs record preparation counts and held-out accuracies.

The `tracking.directory` setting locates the SQLite database and local artifacts. Set `MLFLOW_TRACKING_URI` or `MLFLOW_EXPERIMENT_NAME` to use an existing tracking store or experiment. Set `tracking.mlflow: false` in the catalog to run with MLflow disabled. Listing experiments and previewing a plan require only Python and PyYAML.

## Inputs by experiment family

| Family | Inputs and run order |
| --- | --- |
| THINGS-EEG2 retrieval | Prepare the recordings and CLIP targets, then run the reference fit. Its participant trial tables and gallery feed the contrastive, transfer, EditBench and session-refresh workflows. EditBench setup also retrieves its edited-image gallery. [THINGS-EEG2 setup and commands](#things-eeg2-retrieval) |
| THINGS-EEG2 model comparisons | Preprocessing, repeated versus unique training and source-diversity comparisons reuse the prepared retrieval trials. CBraMod uses the specified pretrained weights and CUDA device. The CPU profile reads participant 1’s pretrained fit and 200 Hz epochs. Repetition retrieval uses the cohort checkpoints. [Model settings](configs/image_models) |
| EEG language | Supply the Nieuwland EEG release and stimulus workbook, the Brennan NEMAR 31-participant speech data or the ZuCo study directory for the selected task. Run the references before the analyses that combine neural scores with language context. Word-history and fusion settings identify the local GPT-2 snapshot. Candidate access also uses the configured spaCy vectors. [Language inputs and packages](configs/eeg_language/README.md) |
| ZuCo eye tracking and sentence EEG | The raw normal-reading files belong under `data/Hollenstein2018Zuco/download/task2-NR`. Run eye/EEG retrieval with local GPT-2 weights before fixed-window retrieval, then nuisance controls. For the separate participant-calibration experiments, prepare the native sentence reference, export its calibration data and run target access. The dose comparison and clipping profile use its folds and checkpoints. Full clipping follows the CUDA profile and operator audit. [ZuCo settings](configs/zuco) |
| EEG typing, motor imagery and shared controls | The balanced and unweighted typing fits reuse Levy epochs. Run both before their comparison. Stieger motor imagery uses `data/moabb/Stieger2021Continuous` and produces the held-out predictions for saved analysis. Benchmark controls read the bundled score snapshot. Candidate presence reads the counts produced by the paper reliability analysis. [Catalog](experiment.yaml) |
| MEG typing | Prior and pairing setup obtains the Farmako scores and Spanish language model. Use KenLM 0.3.0 built with `MAX_ORDER=10` for this decoder. Language-model interaction reuses its scores. NeuralBench trains the Brain2Qwerty keystroke model on SpanishBCBL using the pinned NeuroAI libraries and `lmplz`. Build the continuous grid from its split. The readout profile and detector use the grid and selected checkpoint. [MEG settings](configs/meg) · [Runtime instructions](../neuralbench-repo/neuralbench/experiments/meg/README.md) |
| Intracranial decoding | Run NeuralBench's movie-language prediction on Brain Treebank Lite before movie context, training-source and preprocessing comparisons. Kunz analyses take the released `interleavedVerbalBehaviors.zip`. Willett SpeechBCI uses its speech decoder and language-model assets, a Python 3.9 CPU environment with TensorFlow 2.7, PyTorch 1.13 and the compiled WFST decoder, and a separate CUDA environment for OPT-6.7B. The catalog names both Python executables. [Intracranial inputs and SpeechBCI environments](configs/ieeg/README.md) |
| Tang narratives and cross-study analyses | Tang decoding setup retrieves released models and perceived-speech inputs. Response encoding also requires the training stories and held-out recording. Paper reliability reads CBraMod and benchmark outputs. Word-history evidence and the recording-resource ledger require the corresponding saved predictions, audit records or accounting exports. [Input and output details](configs/fmri_language/README.md) |
| NSD image reconstruction | Use the NSD subject releases, image/voxel indices, beta matrices and local CLIP weights. Session-budget scoring uses the released reconstructions. NeuralBench runs pairing and refinement with the MindEye2 weights and the SGM diffusion backend in the configured generation environment. For CPU reconstruction, run membership preparation and the CPU profile first. Training setup encodes the targets. The final comparison reads both the baseline and spatial evaluations. [Training settings](configs/nsd/training.json) · [MindEye2 runtime dependencies](configs/nsd/pairing/requirements_native.txt) |

### THINGS-EEG2 retrieval

If you already have the release, make its recording directories, `image_metadata.npy`, `training_images/` and `test_images/` available under `data/things_eeg2/`. Otherwise, obtain access to the THINGS image collection and set `NEURALFETCH_THINGS_PASSWORD` to the supplied password. Run these commands from the repository root to download the study and make it available at the configured path. [THINGS image access](https://osf.io/jum2f/files/52wrx) · [Retrieval settings](configs/image_core/reference.json)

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

Prepare the image gallery before fitting the reference models. The reference workflow fits ridge regression for ten participants and EEGNet for participant 1, then scores retrieval against 200 held-out images.

```bash
python main.py --experiment eeg/image/image_clip_features --stage setup --execute
python main.py --experiment eeg/image/frozen_retrieval_reference --execute
```
