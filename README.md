# When Brain Decoders Speak for Us, and What Predictions Establish About a Person

We built `neuro-ethic-decode` on Meta’s NeuroAI repository. This public release keeps its four package directories (`neuralfetch-repo/`, `neuralset-repo/`, `neuraltrain-repo/` and `neuralbench-repo/`). Our experiments on 11 EEG, MEG, fMRI and intracranial recording datasets live in `neuralbench-repo/neuralbench/experiments/`. [NeuroAI revision we started from](https://github.com/facebookresearch/neuroai/tree/cde475910dc3b55e0e89286d71c9e1f56bbd3285) · [Manuscript experiment code](neuralbench-repo/neuralbench/experiments/)

[Browse the manuscript figures and the commands to reproduce them](results/README.md#manuscript-figures)

<a id="paper-experiments"></a>

## Run the manuscript experiments

We ran the manuscript experiments on Stanford’s Marlowe cluster and NCSA’s Delta cluster.

For a full rerun, use a Linux cluster with high-memory CPU nodes, an 80 GB NVIDIA GPU and roughly 2–3 TB of working storage. [Cluster resources](settings/README.md#cluster-resources)

Follow `settings/README.md` to install the environments and stage each study’s recordings, model weights and saved inputs. Then run the following from the repository root in the main Python 3.12 environment. [Setup guide](settings/README.md#environment-setup)

```bash
python main.py --experiment all --execute
```

This runs the 60 manuscript workflows in catalog order. Two additional entries in `settings/experiment.yaml` are for resuming interrupted runs. To preview the inputs and stages, replace `--execute` with `--json`. The word-history and resource analyses also need saved predictions and job records from the separate study archive. [Experiment catalog](settings/experiment.yaml) · [Inputs by study](settings/README.md#inputs-by-experiment-family)

## Examples of running a single workflow

To run one part of the manuscript, replace `all` in the command above with a workflow ID. Use `python main.py --list` to see the available IDs.

**Analyze the bundled EEG scores.** This example uses the scores for 36 tasks already in the repository and writes `summary.json` and `model_task_cells.csv` under `results/controls/public_benchmark/`.

```bash
python main.py --experiment project/shared/public_benchmark_controls --stage analysis --execute
```

**Fit a decoder for one participant on CPU.** This example downloads the 777 MB Kunz archive, fits the seven-word decoder for participant T12 and writes held-out predictions and `summary.json` to `results/ieeg/inner_speech_access/T12/`. The reference fit identified the cued word on 201 of 280 held-out trials using the first 500 ms after the cue. [Kunz data and setup](settings/configs/ieeg/README.md#kunz-inner-speech)

```bash
python main.py --experiment ieeg/speech/inner_speech_access \
    --set 'participants=[T12]' --set output=results/ieeg/inner_speech_access/T12 \
    --execute
```

## Read the manuscript runs in MLflow

The repository includes the paper’s MLflow database. Run these commands from the repository root to open it in read-only mode.

```bash
python -m pip install 'mlflow==3.18.0'
mlflow ui --backend-store-uri 'sqlite+pysqlite:///file:results/mlflow/tracking.db?mode=ro&uri=true' --host 127.0.0.1 --port 5000
```

If MLflow is running on a cluster, forward port 5000 to your computer, then open the local UI. Under **Experiments**, the 2,813 recorded runs are grouped into three collections. [Open MLflow on port 5000](http://127.0.0.1:5000)

| Experiment | What you can find |
| --- | --- |
| `neuro-ethic-decode` | 278 primary runs, including reconstruction, image decoding, word decoding and MEG keypress detection. |
| `neuro-ethic-decode Slurm jobs` | 2,264 cluster job attempts and their recorded statuses. |
| `neuro-ethic-decode archive` | 271 runs the project catalog marked for archiving, either individually or by study. Examples include typing controls that compare EEG and eye signals, image retrieval experiments and data preparation checks. |

For example, in **neuro-ethic-decode**, open **Held-out sentence families · EEGNet · seed 33** and select **Metrics → primary_full_gallery_top1** to see the model’s top-1 accuracy across the full set of candidates. For the values reported in Supplementary Tables S5, S21 and S28, see the [manuscript tables by dataset](results/paper/README.md).

After running a workflow yourself, start the UI for your local database with the command below. Select **Experiments → paper-experiments** and open the run named for your workflow. [Open MLflow on port 5001](http://127.0.0.1:5001) · [Run logs and metrics](settings/README.md#run-logs-and-metrics)

```bash
mlflow ui --backend-store-uri sqlite:///runs/mlflow/tracking.db --host 127.0.0.1 --port 5001
```

## Plot all 27 manuscript figures

Figure 2 shows how the EEG decoder’s word predictions change when it receives the true preceding words or its own earlier predictions. To reproduce this figure after installing the plotting dependencies below, run `python paper/plot_figures.py --figure 2`. [See all figures and their commands](results/README.md#manuscript-figures)

[![Figure 2. EEG word accuracy under different word histories and intracortical decoding across instructions.](results/figures/figure_2.png)](results/README.md#figure-2-word-history-and-instruction)

The participant scores, predictions, trial counts and selected reconstructions used in the figures are bundled under `results/figure_data/`. From the repository root, run these commands to draw Figures 1–3 and S1–S24 on CPU. [Results by figure](results/figure_data/README.md)

```bash
python -m pip install -r paper/requirements.txt
python paper/plot_figures.py
```

The numbered PDFs are written to `results/plotted_figures/`. To draw individual figures, add `--figure 2 S3`. The default run works offline. For panels that illustrate a particular stimulus, add `--fetch-assets` to include the original photos, example reconstructions and story excerpt from their source releases. [Example assets and access instructions](results/figure_data/README.md#original-example-images-and-text)

## License

The NeuroAI code uses the MIT license. The Brain2Qwerty adaptations retain Meta’s CC BY-NC 4.0 license. Other third-party code, datasets and models retain their accompanying terms. [MIT license](LICENSE) · [Brain2Qwerty license](neuralbench-repo/neuralbench/experiments/meg/brain2qwerty/LICENSE)

## Citation

**Manuscript citation (placeholder)**

```bibtex
@article{brainDecodersSpeakForUs,
  title   = {When Brain Decoders Speak for Us, and What Predictions Establish About a Person},
  author  = {[Author list]},
  year    = {[Year]},
  journal = {[Publication venue]},
  doi     = {[DOI]}
}
```

If you use the upstream NeuroAI packages, please cite King et al., *NeuralSet: A High-Performing Python Package for Neuro-AI*. [NeuralSet paper](https://arxiv.org/abs/2605.03169)

<details>
<summary>Upstream BibTeX citation</summary>

```bibtex
@article{king2026neuralset,
  title   = {NeuralSet: A High-Performing Python Package for Neuro-AI},
  author  = {King, J-R. and Bel, C. and Evanson, L. and Gadonneix, J. and Houhamdi, S. and L{\'e}vy, J. and Raugel, J. and Santos Revilla, A. and Zhang, M. and Bonnaire, J. and Caucheteux, C. and D{\'e}fossez, A. and Desbordes, T. and Diego-Sim{\'o}n, P. and Khanna, S. and Millet, J. and Orhan, P. and Panchavati, S. and Ratouchniak, A. and Thual, A. and Brooks, T. and Begany, K. and Benchetrit, Y. and Careil, M. and Banville, H. and d'Ascoli, S. and Dahan, S. and Rapin, J.},
  year    = {2026},
  journal = {arXiv preprint arXiv:2605.03169},
  url     = {https://arxiv.org/abs/2605.03169},
}
```

</details>
