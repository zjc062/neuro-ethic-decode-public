# Results for the 11 recording datasets

Open the **paper tables** to find a comparison by dataset. The three CSVs give the reported estimates in their original units, sample sizes and uncertainty where the paper reports it. They cover all 11 recording datasets. [Tables S5, S21 and S28 by dataset](paper/README.md)

The numerical results and selected model outputs for Figures 1–3 and S1–S24 are in `figure_data/`. Use `python paper/plot_figures.py` from the repository root to redraw them. [Figure data and sources](figure_data/README.md) · [Plotting instructions](../README.md#plot-all-27-manuscript-figures)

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
