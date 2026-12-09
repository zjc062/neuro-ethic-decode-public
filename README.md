# When Brain Decoders Speak for Us, and What Predictions Establish About a Person

We built `neuro-ethic-decode` on Meta’s NeuroAI repository. This public release keeps its four package directories (`neuralfetch-repo/`, `neuralset-repo/`, `neuraltrain-repo/` and `neuralbench-repo/`). Our experiments on 11 EEG, MEG, fMRI and intracranial recording datasets live in `experiments/`. [Upstream NeuroAI repository](https://github.com/facebookresearch/neuroai)

The experiments ask what the matching brain recording adds to a prediction, how the supplied context or task instruction affects decoding, and which individual errors remain when an overall score improves. [Experiment index by question and dataset](experiments/README.md) · [Manuscript figures and plotting commands](results/README.md#manuscript-figures)

<a id="paper-experiments"></a>

## Run the manuscript experiments

We ran the manuscript experiments on Stanford’s Marlowe cluster and NCSA’s Delta cluster.

For a full rerun, use a Linux cluster with high-memory CPU nodes, an 80 GB NVIDIA GPU and roughly 2–3 TB of working storage. [Cluster resources](settings/README.md#cluster-resources)

Install the environments and stage the recordings, model weights and saved inputs for each study. For the word-history overlap analysis, stage the archived trial predictions and word histories. For the recording-resource analysis, stage the corresponding timing measurements and allocation records. Then run the following from the repository root in the main Python 3.12 environment. [Environment setup](settings/README.md#environment-setup) · [Inputs by dataset](settings/README.md#inputs-by-dataset)

```bash
python main.py --experiment all --execute
```

This runs 51 workflows in catalog order, including three Levy typing workflows retained from earlier work. Another two entries are for resuming interrupted runs and require explicit selection. Replace `--execute` with `--json` to preview the calls and their arguments. [Execution catalog](settings/experiment.yaml)

## Examples of running a single workflow

After setup, you can start with either example. To run another workflow, find its required inputs in the index and pass its ID to `--experiment`. Use `python main.py --list` to see all IDs. [Experiment index](experiments/README.md)

**Analyze the bundled EEG scores.** This example uses the scores for 36 tasks already in the repository and writes `summary.json` and `model_task_cells.csv` under `results/controls/public_benchmark/`.

```bash
python main.py --experiment cross_dataset/benchmark_comparisons --stage analysis --execute
```

**Fit a decoder for one participant on CPU.** This example downloads the 777 MB Kunz archive, fits the seven-word decoder for participant T12 and writes held-out predictions and `summary.json` to `results/ieeg/inner_speech_access/T12/`. The reference fit identified the cued word on 201 of 280 held-out trials using the first 500 ms after the cue. [Kunz data and setup](settings/configs/kunz/README.md)

```bash
python main.py --experiment kunz/recording_window \
    --set 'participants=[T12]' --set output=results/ieeg/inner_speech_access/T12 \
    --execute
```

## Read the manuscript runs in MLflow

The repository includes the paper’s MLflow database and the files saved with each run. From the repository root, open the historical database in read-only mode.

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

For a saved figure, open **neuro-ethic-decode → Edited image comparisons · cohort summary → Artifacts → figures → cohort_comparison.png**. The same run has the numerical results under `results/cohort_summary.json`. [Load these results in Python](results/README.md#browse-the-historical-runs)

For a metric, open **Held-out sentence families · EEGNet · seed 33** and select **Metrics → primary_full_gallery_top1** to see the model’s top-1 accuracy across the full set of candidates. [Manuscript tables S5, S21 and S28](results/paper/README.md)

## View your own workflow runs in MLflow

A fresh clone has no runs of your own. The first time you execute a workflow, it creates `runs/mlflow/tracking.db` and records your run there. To try this with the bundled EEG scores, run these commands from the repository root after setup.

```bash
python main.py --experiment cross_dataset/benchmark_comparisons --stage analysis --execute
mlflow ui --backend-store-uri sqlite:///runs/mlflow/tracking.db --host 127.0.0.1 --port 5001
```

On port 5001, open **Experiments → paper-experiments → cross_dataset/benchmark_comparisons**. Expand the run and select **analysis: analyze** to see its duration and console log. The analysis writes its results to `results/controls/public_benchmark/summary.json`. Each subsequent execution adds another run. [Open your runs on port 5001](http://127.0.0.1:5001) · [Run logs and metrics](settings/README.md#run-logs-and-metrics)

## Plot all 27 manuscript figures

The repository includes the original PDFs for Figures 1–3 and S1–S24. Figure 2 shows how EEG word predictions change when the decoder receives the true preceding words or its own earlier predictions. Open the image for the manuscript PDF. [Browse all manuscript figures](results/README.md#manuscript-figures)

[![Figure 2. EEG word accuracy under different word histories and intracortical decoding across instructions.](results/figures/figure_2.png)](results/figures/figure_2.pdf)

To export the 27 original PDFs to `results/plotted_figures/`, run `python paper/plot_figures.py` from the repository root. To export just Figure 2, add `--figure 2`. The gallery previews can also be regenerated from these PDFs.

```bash
python -m pip install -r paper/requirements.txt
python paper/export_figure_previews.py
```

To draw the plots from saved scores and predictions, run `python paper/plot_figures.py --from-data`. This writes the results to `results/data_plots/`. For example, `python paper/plot_figures.py --from-data --figure 1` draws the quantitative panels and includes the manuscript’s five photographs in panel C. [Saved results by figure](results/figure_data/README.md)

## License

The NeuroAI code uses the [MIT license](LICENSE). Third-party datasets and models retain their accompanying terms.

The MEG experiments adapt Meta's Brain2Qwerty v1 model and SpanishBCBL study code under its [CC BY-NC 4.0 license](experiments/brain2qwerty/decoder_training/LICENSE). Other bundled third-party code retains the notices that accompany its source.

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
