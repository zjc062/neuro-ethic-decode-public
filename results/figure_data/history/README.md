# Word history and instruction transfer

The renderer reads these saved test results for Figure 2 and Supplementary Figure S3. Supplementary Figure S6 also uses the example and the paired losses.

| File | Saved result |
| --- | --- |
| `example.json` | The eight presented words, decoder outputs, and supplied prefixes for word 6 of test sequence 133, participant BIRM_1. Candidate IDs use the original zero-based 197-word menu. `shared_CN` and `selected_CN` are the shared decoded and model-generated histories, respectively. |
| `participants.csv` | One row per participant in the original cohort (C02, 222) or second laboratory (C03, 38). Accuracy and accuracy gains are fractions. Each gain subtracts language-only accuracy from EEG-plus-language accuracy. In the model-generated-history comparison each system uses its own previous predictions. Empty cells mark combinations outside the displayed results. |
| `summary.json` | Saved equal-participant means, chance level, log-loss axis limits, hexbin grid size and uniform baseline. |
| `instruction_transfer.csv` | Seven-word balanced accuracy in percent for each participant, test instruction and training relation. Each destination uses the same held-out trials and matched per-word training counts for the two training relations. |
| `word_losses.npz` | Two aligned float64 vectors, one entry per held-out word (66,060). `self_C__log_loss` is the language-only system and `selected_CN__log_loss` the combined system, in nats. The hexbin counts in S3C weight words equally. The two means stored in `summary.json` weight participants equally. |

The plotting script uses the manuscript’s original panel dimensions and positions. The dots show individual participants, the diamonds indicate means, and each connecting line joins one participant’s two accuracies. The heatmap uses a common 0–100% scale across the four participants. Figure S3C displays counts on a log color scale. [Figure 2 and S3 plotting code](../../../paper/plots/history.py)

## Source records

The following hashes identify the inputs used to export this directory. The two loss vectors retain their original dtype, order and values.

| Original source | Use | SHA-256 |
| --- | --- | --- |
| `paper/manuscript/figures/fig01_conditions.values.json` | Participant accuracies, paired contrasts, reference levels and transfer matrices | `617e06c24bf1b5eb23f02a4c2a49dc4c8acf238a6989429f353f56312f052623` |
| `paper/manuscript/analysis/word_figure_examples.json` | Example `original_word_sentence_abc3eb2d877f`, four display rows and word-6 prefixes | `e1c72d5d209c45b7ea211361614ab34ffde0d47b6dfdd1ad4d5a35c34af2b4d0` |
| `experiments/multimodal/context_and_neural_fusion/word_family/test/menu.json` | Candidate order and prefix IDs | `67e3b004a88758696310f321d98cedf4277ef71266564d4e2fc4bfde8aeba165` |
| `paper/manuscript/analysis/compact_word_panels.npz` | Paired, word-level held-out log losses | `e409ad153f89bffca471e97a8e0a6368dcbbd7729cf6a1254df7abdc90fc6336` |

## Stimulus credit

The presented sentence and ground-truth prefix in `example.json` come from Nieuwland et al. (2018), *Large-scale replication study reveals a limit on probabilistic prediction in language comprehension*. The authors released the stimulus workbook under CC BY 4.0. The example is item 18, list 1 in the `Control_experiment` sheet of `REPLICATION_ITEMS.xlsx`, inside `Stimuli/Sentence Materials/`. Words appear in lowercase without terminal punctuation as in the decoder’s candidate list. The original article choice is preserved. The other rows are study-generated decoder predictions. [Study](https://doi.org/10.7554/eLife.33468) · [Stimuli archive](https://osf.io/download/acu4r/) · [OSF project and license](https://osf.io/eyzaq/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
