# EEG language inputs

Install the repository's four Python packages first. Run these commands from the repository root in the same Python 3.12 environment. These versions match the reference environment used to check the word, sentence and speech configurations.

```bash
python -m pip install pandas==2.3.3 python-calamine==0.8.2 osfclient==0.0.5 \
    spacy==3.8.16 transformers==4.57.6 huggingface-hub==0.36.2 \
    julius==0.2.7 soundfile==0.14.0
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
```

The word-family split reads the original Excel workbook with pandas' `calamine` engine. Word reference and candidate-list scoring use the same local 300-dimensional English vectors. Set `target_index` in [the candidate-list settings](../nieuwland/candidate_lists.json) only when using the matching indexed vector cache. [spaCy model release](https://github.com/explosion/spacy-models/releases/tag/en_core_web_lg-3.8.0)

| Study | Default location | Required files |
| --- | --- | --- |
| Nieuwland word EEG | `data/Nieuwland2018Large` | Prepare the NeuralFetch study with its site-specific raw recordings and stimuli archive. The family split reads `prepare/stimuli/replication_items.xlsx`. London transfer also needs the London BDF recordings. [Nieuwland et al. on OSF](https://osf.io/eyzaq/) |
| ZuCo sentence EEG | `data/Hollenstein2018Zuco` | Prepare the NeuralFetch ZuCo 1.0 study with the raw EEG, eye-tracking and stimulus files for all three reading tasks. [ZuCo 1.0 on OSF](https://osf.io/q3zws/) |
| Brennan–Hale speech EEG | `data/brennan2019/nemar31` | Extract the NEMAR v1.1.3 BIDS release here. Keep the BrainVision triplets, events/channels TSVs and EEG JSONs under `sub-*/eeg/`, the original `sourcedata/AliceChapterOne-EEG.csv` and all twelve WAV segments under `stimuli/`. [NEMAR nm000180 v1.1.3](https://data.nemar.org/nm000180/v1.1.3/) |

NeuralFetch can populate the two OSF studies at the catalog paths.

```bash
neuralfetch download Nieuwland2018Large --path data
neuralfetch download Hollenstein2018Zuco --path data
```

Sentence and speech target extraction use the Hugging Face cache for their model weights. Fusion and word-history scoring read a local GPT-2 directory with tokenizer and float32-compatible weights. The command below downloads the GPT-2 weights and tokenizer used in the study to the directory expected by the recipes. [Sentence and context model](https://huggingface.co/openai-community/gpt2) · [Speech model](https://huggingface.co/facebook/wav2vec2-large-xlsr-53)

```bash
hf download openai-community/gpt2 --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e \
    --local-dir checkpoints/gpt2 --include '*.json' merges.txt model.safetensors
```

Prepare the word reference before the family split. The files `train_windows.csv`, `val_windows.csv` and `test_windows.csv` identify each EEG window by event, participant and recording time. Fusion pairs these rows with the fitted word-family, sentence and speech predictions in the same order. Candidate access and history analyses use the word-family and fusion outputs. For the London transfer, `word_events.csv` contains the word timings and `targets.csv` contains the answers used for evaluation.

The CPU continuation reads `GPU_prefix_groups.json` to identify the predictions already scored on GPU. Set the paths to the group list and archives in [the resumed word-history settings](../nieuwland/word_history_resumed.json).
