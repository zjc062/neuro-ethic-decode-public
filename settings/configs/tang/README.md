# Tang fMRI inputs

Run from the repository root. Supply the recordings and models described below. Relative paths in the catalog and settings start at the repository root.

## Tang perceived-speech decoding

The `tang/story_decoding` workflow uses the released GPT weights, participant encoding and word-rate models, and fMRI responses. Setup downloads these to `data/tang_native_v1` and prepares the RoBERTa-large scorer. The story-decoding settings name the source archives, participant model files and scorer. They list the opening words and set `word_policy.stop_words_file` to the repository-relative path of the 179 English stopwords used by the published beam search. The decoder uses NumPy, h5py, SciPy, Torch, Transformers and NLTK. Scoring uses bert-score 0.3.13, jiwer and the released `data_test/idf_segments.npy`. [Story-decoding settings](story_decoding.json) · [Decoder stopwords](decoder_stopwords.txt) · [NLTK Stopwords Corpus](https://www.nltk.org/nltk_data/)

Setup fetches the named `main` branch of `FacebookAI/roberta-large`, which can change upstream. To score existing predictions with your saved scorer, place its files in `scorer_roberta_large/` under the asset root and run only the analysis stage.

```bash
python main.py --experiment tang/story_decoding --stage analysis --execute
```

The default CPU setup compares the first four decoded words on S1's TRAIN story `alternateithicatom` against an archived run of the original Tang decoder. It checks all 126 ordered hypotheses, their log probabilities and embeddings, and the full 1,870-word onset schedule. It also resumes the beam from the first word and checks the result. The packaged reference was recorded with Torch 2.7.1+cu126 on CPU, NumPy 2.3.5, eight threads and deterministic algorithms. To reproduce its numerical environment, export these settings before starting Python:

```bash
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_CBWR=COMPATIBLE
```

An exact match is required for the 18 participant/condition TEST calls. If your qualification record comes from an earlier code release, rerun the setup stage on the same device before starting a new TEST decode. For a different device, prefix length or decoder settings, set `train_reference` in the Tang JSON to a project-relative path to an independently recorded reference NPZ for that configuration. Analysis reads `prediction.npz` and `timing.npz` from each `formal/<subject>/<condition>/` under the output root and writes the participant-paired scores. Existing predictions can be scored independently. [Packaged CPU reference](../../../experiments/tang/story_decoding/train_reference.npz)

## Response encoding

`tang/response_encoding` also uses `data/tang_native_v1`. Supply the full 82-story ds003020 training collection and the held-out ds004510 `wheretheressmoke` recording. For all three participants the loader reads HDF5 BOLD matrices, WAV files, story TextGrids, the training session index and response counts. It uses the released perceived-speech GPT and vocabulary. The response-encoding settings specify the participants, held-out stories, release files, acoustic and language features, training budgets and ridge penalties. [Response-encoding settings](response_encoding.json)

Tang decoding setup retrieves only the subset it uses, so encoding also requires all training responses, transcripts and WAVs. The loader accepts the native `data_train`/`data_test` organization with `stimuli/<story>.wav` and equivalent local OpenNeuro tree locations described in the [response encoding loader](../../../experiments/tang/response_encoding/inputs.py). Set `story_inputs` to a JSON file to supply the training order, response timing and expected response dimensions for each story. The full fit writes `outputs/fmri/response_encoding/result.json` and a colocated directory of per-voxel NPZ blocks. The analysis requires the blocks and the original BOLD inputs for target support.
