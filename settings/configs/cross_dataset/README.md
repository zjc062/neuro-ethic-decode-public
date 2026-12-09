# Recording-resource ledger

`cross_dataset/recording_resources` combines each experiment’s outcomes with its input validation and resource accounting records. Point its catalog parameters to the following four directories from the same export.

| Catalog path | Required records |
| --- | --- |
| `artifacts/encoding_budget` | `summary.json`, `validation.json`, `story_inputs.json` (called `input_manifest.json` in the original export), `input_readiness.json`, `paired_outcomes.csv` and `resource_accounting.json` |
| `artifacts/eeg_repetitions` | `summary.json`, `validation.json` and `launches.json` |
| `artifacts/word_behavior_transfer` | `summary.json`, `validation.json` and `resource_accounting.json` |
| `artifacts/inference_profile` | `inference_profile.json`; optional previously exported rate and fee tables are checked when supplied |

For historical replay, supply `analyses/prediction_scope/resource_ledger/inference_profile.json` from the study archive at `artifacts/inference_profile/inference_profile.json`. Keep the E1 encoding, E2 repetition and E3 word-transfer outcomes with their respective validation and allocation receipts from the same export. A fresh `things_eeg2/inference_time` run writes measurements for the current host to `results/things_eeg2/frozen_embedding_cpu_profile/inference_profile.json`. A ledger for a new run needs the corresponding scientific outputs, validation, accounting and profile measurements. Fee scenarios use the dated FY27 rates in the original analysis. Nineteen unmeasured burdens remain blank.
