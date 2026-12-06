# NeuralBench: Unified benchmark for NeuroAI models

`neuralbench` is a unified framework to benchmark **NeuroAI models**. It is designed for evaluating pretrained or randomly initialized models on a diverse suite of downstream tasks for brain modeling -- not for pretraining itself. It supports multiple neuroimaging devices -- **EEG**, **MEG**, **fMRI**, and **EMG**.

**Examples**:
```console
neuralbench eeg audiovisual_stimulus -m eegnet   # EEG audiovisual stimulus classification with EEGNet
```

[NeuralBench documentation](../docs/neuralbench/index.rst) · [Paper experiments](../settings/README.md)

## Installation

Install the four local packages from the repository root. [Environment setup](../settings/README.md#environment-setup)

## Quick start

As an example, let's run the audiovisual stimulus classification task with the default model from EEG. This task uses the [MNE sample dataset](https://mne.tools/stable/documentation/datasets.html#sample), which is small (~1.5 GB) and can be downloaded quickly. We use it both as a sanity-check task and as a probe of model behaviour in very-low-data regimes (a single subject, 288 trials, 4-class classification).

When you first run `neuralbench`, you will be prompted to configure paths for data (`DATA_DIR`), cache (`CACHE_DIR`) and results (`SAVE_DIR`). The configuration will be saved to `~/.neuralbench/config.json` by default. Set `NEURALBENCH_CONFIG=/path/to/config.json` to override this location (useful on shared machines or in CI; see [Custom config location](../docs/neuralbench/install.md#custom-config-location)).
If using `Weights & Biases`, see [this section](#weights--biases-setup) for setup instructions.

Evaluate a model on a downstream task in three commands:

```console
neuralbench eeg audiovisual_stimulus --download   # 1. Download the data (here, the Mne2013SampleEeg study)
neuralbench eeg audiovisual_stimulus --prepare    # 2. Prepare cache (preprocessed data and targets)
neuralbench eeg audiovisual_stimulus              # 3. Run the full grid
```

Steps 2 and 3 dispatch to SLURM when it is auto-detected on your machine; step 3 additionally requires `SLURM_PARTITION` to be set in your neuralbench config. Pass `--debug` to either step to force local execution. To run the full config locally (no SLURM, full epochs and batches), set `"CLUSTER": null` in `~/.neuralbench/config.json` (the default `"auto"` uses SLURM when available; `"slurm"` always submits). Step 2 is mostly useful for larger datasets that benefit from parallel preprocessing with SLURM, and is not strictly necessary for `audiovisual_stimulus`. Add `--debug` to any command for a fast local sanity-check run with a subsampled dataset and a limited number of epochs:

```console
neuralbench eeg audiovisual_stimulus --debug      # Local validation run
```

By default, experiments use the EEGNet architecture[^1]; use `-m <model>` to swap models.

[^1]: Lawhern, Vernon J., et al. "EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces." Journal of neural engineering 15.5 (2018): 056013.

Results can be visualized on `Weights & Biases`, or aggregated locally using `--plot-cached` (see the [Visualizing Results](../docs/neuralbench/tutorials/02_results/plot_visualize_results.py) tutorial).

<p align="center">
  <img src="assets/core_rank_boxplot.png" alt="Mean normalized rank (lower is better) of 17 models on the NeuralBench-EEG-Core v1.0 suite, with foundation models, task-specific architectures, and baselines color-coded" width="80%">
</p>
<p align="center"><sub><em>Example output: model rankings on the <code>NeuralBench-EEG-Core v1.0</code> suite (one dataset per task, lower rank is better).</em></sub></p>

> [!TIP]
> See the full [quickstart tutorial](../docs/neuralbench/tutorials/01_quickstart/01_run_first_task.py) for a walkthrough of the CLI, config system, and model selection.

The same workflow applies to **MEG**, **fMRI**, and **EMG** tasks -- just swap the device and task name:
```console
neuralbench meg typing --debug          # MEG keystroke classification in debug mode
neuralbench fmri image --debug          # fMRI image retrieval in debug mode
neuralbench emg typing -m emg2qwerty --debug   # EMG → keystroke CTC decoding (emg2qwerty)
```

### THINGS-EEG2 image retrieval with CLIP

The default EEG image task uses 1,536-dimensional DINOv2 targets. The [CLIP configuration](neuralbench/tasks/eeg/image/datasets/things_eeg2_clip.yaml) uses the same EEG trials and split with one unit-normalized, 512-dimensional CLIP ViT-B/32 vector per stimulus.

Install NeuralBench from this checkout. With Transformers 4.57, use PyTorch 2.6 or later to load the checkpoint. Cache the weights and processor once in the Hugging Face cache used by your workers.

```python
from huggingface_hub import snapshot_download
from neuralbench.extractors import ThingsPaperCLIP

target = ThingsPaperCLIP()
snapshot_download(
    target.model_name, revision=target.revision,
    allow_patterns=["*.json", "*.txt", "pytorch_model.bin"],
)
```

With THINGS-EEG2 installed, run `neuralbench eeg image --dataset things_eeg2_clip -m eegnet`. The extractor reads the local checkpoint. Selecting `--dataset all` for this task also includes the CLIP configuration.

## Three ways to run it

The CLI, `run_benchmark()` and `evaluate_model()` launch the same experiments, from the same YAML configs and against the same cache. Which one you want depends on where your model lives and what you want handed back:

- **`neuralbench eeg <task>`** — run or reproduce the benchmark with a model registered in this repo. Results land in the results folder; `--plot-cached` turns them into figures and tables.
- **`run_benchmark(device="eeg", task=...)`** — the same selections from a script or notebook, launched the same way.
- **`evaluate_model(model, "eeg", ...)`** — a `torch.nn.Module` you built, weights and all, with no config in this repo. One instance serves every task in the selection, and the results come back as a DataFrame.

```python
from neuralbench import check_model, evaluate_model

print(check_model(my_model, "eeg", "motor_imagery"))  # shapes only: seconds, no data
scores = evaluate_model(my_model, "eeg", "motor_imagery", name="my-fm", debug=True)
```

> [!TIP]
> The [quickstart tutorials](../docs/neuralbench/tutorials/01_quickstart) compare the three side by side, one tutorial each.

## Running the full EEG benchmark

In this checkout, `neuralbench eeg all` selects the 37 validated EEG tasks, including `sleep_onset`. The published benchmark score table covers 36 tasks. [Bundled scores](../docs/_static/neuralbench-results-data.json)

```console
neuralbench eeg all --download          # 1. Download each task's default dataset
neuralbench eeg all --prepare           # 2. Build the preprocessing cache
neuralbench eeg all                     # 3. Run the selected tasks
```

Use `-m all_classic`, `-m all_fm`, or `-m all_classic all_fm` to evaluate across all 8 task-specific EEG models, all 6 EEG foundation models, or all 14 EEG models respectively.

See the [full EEG benchmark guide](../docs/neuralbench/full_benchmark.rst) for prerequisites, resource estimates, dataset variant options, and computational considerations.

> [!IMPORTANT]
> A handful of datasets cannot be fetched automatically and require a one-time manual step (creating an account, accepting a license agreement, or submitting an application form). The affected tasks are `pathology`, `artifact`, and `clinical_event` (TUH EEG Corpus); `image` and `meg/image` (THINGS-images); `emotion` (FACED on Synapse); `video` (SEED-DV); `fmri/image` (NSD); `motor_imagery` and `mental_arithmetic` (Shin2017OpenA and Shin2017OpenB); and `speech` (Brennan2019 on Deep Blue Data: the legacy `urlretrieve`-based downloader is currently blocked by Cloudflare's bot challenge, so the v1 files must be fetched manually via Globus until upstream restores anonymous HTTP access). See the [Datasets requiring manual download](../docs/neuralbench/full_benchmark.rst#datasets-requiring-manual-download) section of the benchmark guide for the exact steps for each one.

## Weights & Biases setup

If using Weights & Biases for experiment tracking, first set the relevant environment variable:
```console
export WANDB_API_KEY=your_wandb_api_key
```

Then configure the `WandbLoggerConfig` (from `neuraltrain.utils`) accordingly, e.g., by setting the `host`, `name`, `group` and `entity` fields to those of your project.

Leave `WANDB_HOST=""` blank in your neuralbench config to disable W&B logging entirely; results are still written to `SAVE_DIR` and remain accessible via `--plot-cached`.

## Benchmark suites

NeuralBench packages its tasks and datasets into named, versioned evaluation suites. Any reported result should cite a concrete suite, e.g. `NeuralBench-EEG-Core v1.0`. The unqualified name **NeuralBench** refers to the framework only.

**Naming scheme**: `NeuralBench-<Modality>-<Variant> v<Major>.<Minor>`

- **Modality** — `EEG`, `MEG`, `fMRI` (one version history per modality).
- **Variant** — `Core` (one dataset per task; broad coverage across paradigms) or `Full` (every dataset registered for each task; reveals within-task variability). `Full` is always a strict superset of `Core` at the same version.
- **Version** — semver-style tag for the frozen task/dataset/split specification. Minor bumps are additive and back-comparable; major bumps are breaking.

**Published EEG benchmark suites**

- **NeuralBench-EEG-Core v1.0** — one dataset for each of 36 EEG tasks.
- **NeuralBench-EEG-Full v1.0** — all datasets in the release for those same 36 tasks.

## Available Tasks

The following tasks are available in neuralbench, organized by device:

**EEG** (37 tasks): `age`, `artifact`, `audiovisual_stimulus`, `clinical_event`, `cvep`, `dementia_diagnosis`, `depression_diagnosis`, `emotion`, `ern`, `image`, `lrp`, `mental_arithmetic`, `mental_imagery`, `mental_workload`, `mismatch_negativity`, `motor_execution`, `motor_imagery`, `n170`, `n2pc`, `n400`, `p3`, `parkinsons_diagnosis`, `pathology`, `psychopathology`, `reaction_time`, `schizophrenia_diagnosis`, `seizure`, `sentence`, `sex`, `sleep_arousal`, `sleep_onset`, `sleep_stage`, `speech`, `ssvep`, `typing`, `video`, `word`

**MEG** (2 tasks): `image`, `typing`

**fMRI** (1 task): `image`

**EMG** (2 tasks): `pose`, `typing`

## Adding a new task

See the [Adding a New Task](../docs/neuralbench/tutorials/03_adding_task/create_new_task.py) tutorial.

## Adding a new model

See the [Adding a New Model](../docs/neuralbench/tutorials/04_adding_model/create_new_model.py) tutorial.

## (Advanced) Modifying the training loop

The training loop is implemented in `neuralbench/pl_module.py` as a PyTorch Lightning `LightningModule` (`BrainModule`). Override or extend this class to customize training, validation, or test steps. See the [neuralbench API reference](../docs/neuralbench/api.rst) for details.

## Citing
```bibtex
@article{banville2026neuralbench,
  title   = {NeuralBench: A Unifying Framework to Benchmark NeuroAI Models},
  author  = {Banville, Hubert and d'Ascoli, St{\'e}phane and Dahan, Simon and Rapin, J{\'e}r{\'e}my and Careil, Marl{\`e}ne and Benchetrit, Yohann and L{\'e}vy, Jarod and Panchavati, Saarang and Ratouchniak, Antoine and Zhang, Mingfang and Cascardi, Elisa and Begany, Katelyn and Brooks, Teon and King, Jean-R{\'e}mi},
  year    = {2026},
  journal = {arXiv preprint arXiv:2605.08495},
  url     = {https://arxiv.org/abs/2605.08495},
}
```

## Third-Party Content

The MEG experiments adapt Meta's Brain2Qwerty v1 model and SpanishBCBL study code under its [CC BY-NC 4.0 license](neuralbench/experiments/meg/brain2qwerty/LICENSE). Other bundled third-party code retains the notices that accompany its source.

## License

NeuralBench's own code is available under the [MIT License](LICENSE).
