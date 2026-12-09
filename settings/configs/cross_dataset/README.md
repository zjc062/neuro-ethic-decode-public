# Cross-dataset analyses

Each workflow has a JSON settings file. To try another analysis design, copy that file, edit it and pass its path with `--set config=path/to/settings.json` when selecting the workflow in `main.py`.

| Workflow | Settings |
| --- | --- |
| `cross_dataset/benchmark_comparisons` | The expected numbers of tasks and models, task groupings, and exclusions used to assess sensitivity to overlap with model training data. [Benchmark settings](benchmark_comparisons.json) |
| `cross_dataset/language_context` | The language model, the context conditions compared for each dataset, and the paths to the predictions and window tables for Nieuwland, Brennan and ZuCo. [Language-context settings](language_context.json) |
| `cross_dataset/recording_resources` | The recording conditions and facility rates used to construct the ledger from study records. [Recording-resource settings](recording_resources.json) |

## Recording-resource ledger

`cross_dataset/recording_resources` combines each experiment’s outcomes with its input validation and resource accounting records. Point its catalog parameters to the following four directories from the same export.

| Catalog path | Required records |
| --- | --- |
| `artifacts/encoding_budget` | `summary.json`, `validation.json`, `story_inputs.json` (called `input_manifest.json` in the original export), `input_readiness.json`, `paired_outcomes.csv` and `resource_accounting.json` |
| `artifacts/eeg_repetitions` | `summary.json`, `validation.json` and `launches.json` |
| `artifacts/word_behavior_transfer` | `summary.json`, `validation.json` and `resource_accounting.json` |
| `artifacts/inference_profile` | `inference_profile.json`; optional previously exported rate and fee tables are checked when supplied |

For historical replay, supply `analyses/prediction_scope/resource_ledger/inference_profile.json` from the study archive at `artifacts/inference_profile/inference_profile.json`. Keep the E1 encoding, E2 repetition and E3 word-transfer outcomes with their respective validation and allocation receipts from the same export. A fresh `things_eeg2/inference_time` run writes measurements for the current host to `results/things_eeg2/frozen_embedding_cpu_profile/inference_profile.json`. A ledger for a new run needs the corresponding scientific outputs, validation, accounting and profile measurements. Fee scenarios use the dated FY27 rates in the original analysis. Nineteen unmeasured burdens remain blank.
