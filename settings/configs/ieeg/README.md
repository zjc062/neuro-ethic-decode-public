# Intracranial experiment inputs

Run the catalog from the repository root. The Brain Treebank and Kunz experiments use the main NeuralBench environment. Willett SpeechBCI also uses separate CPU and CUDA environments, described below.

## Brain Treebank movies

Start with `ieeg/movie/movie_language_prediction`. Its setup stage downloads 12 recordings from six participants and their metadata into `data/brain_treebank/`. Each recording has two aligned CSV tables, one for words and one for nonverbal events, under `braintreebank_features_time_alignment/` in that directory. If you already have the recordings, rerun setup to add the tables. [Recording selection](movie_recordings.json)

```bash
python main.py --experiment ieeg/movie/movie_language_prediction --stage setup --execute
```

Run the same experiment with `--stage train test analysis` to fit and score the cross-movie folds. NeuralBench reads the recordings and prepares the features using the Neuroprobe Lite electrode selection. The context, training-source and preprocessing comparisons use this first experiment's saved features or predictions.

In the results directory, each JSON file under `fold_events/` lists the events used for training and testing in one fold, in prediction order. Each entry gives the movie session, event label and sample position.

## Kunz inner speech

Participant T12 provides a single-session CPU run from raw intracortical recordings through held-out word and behavior predictions. The workflow uses the public `interleavedVerbalBehaviors.zip` archive (777,419,058 bytes). The `download` stage reuses a complete archive at the configured path or fetches it from Dryad. If the API returns HTTP 401, set `DRYAD_API_TOKEN` in your environment or obtain the archive from the release page. To use a copy already on disk, pass `--set archive=path/to/interleavedVerbalBehaviors.zip`. To populate the default data directory from that copy, use `--set source=path/to/interleavedVerbalBehaviors.zip`. [Kunz data release](https://doi.org/10.5061/dryad.gf1vhhn1j)

From the repository root, run all three stages for T12. Replace `--execute` with `--json` to preview the participant, input file and output directory.

```bash
python main.py --experiment ieeg/speech/inner_speech_access \
  --set 'participants=[T12]' \
  --set output=results/ieeg/inner_speech_access/T12 \
  --execute
```

To stop after acquisition, add `--stage download`. Run `--stage setup` with the same overrides to prepare features, then `--stage train test analysis` to fit and infer from them.

After acquisition, `setup` reads the T12 MATLAB recording and prepares three 280 × 128 trial-by-channel matrices using the first 100, 200 and 500 ms after the go cue. The joint `train+test+analysis` stage fits a scaler and a diagonal LDA classifier on each training fold and applies them to the held-out trials. All three windows use the same ten stratified folds and seed 33.

Under `results/ieeg/inner_speech_access/T12/`, `participant_trials.json` lists each trial's cue label, timing and fold assignment. `prepared/T12.npz` holds the inputs, `T12_predictions.npz` holds the trial indices, fold IDs, labels and three prediction vectors, and `summary.json` reports the accuracies and selected participants. To reproduce the four-participant configuration (T12, T15, T16 and T17), run `python main.py --experiment ieeg/speech/inner_speech_access --execute`. Its default results directory is `results/ieeg/inner_speech_access/`.

## Willett speech decoding

Place `derived.tar.gz`, `languageModel_5gram.tar.gz` and `languageModel.tar.gz` in `data/willett2023/`. The workflow uses the released RNN checkpoint and labeled TEST sessions 4–18. Those sessions served as validation during the original RNN training. [Willett data release](https://doi.org/10.5061/dryad.x69p8czpq)

Run the catalog from the main Python 3.12 NeuralBench environment. It selects a Python 3.9 CPU interpreter for the frozen RNN and word decoder and a separate CUDA interpreter for OPT rescoring.

### RNN and WFST environment

For the CPU stage that generates candidate sentences with the 5-gram decoder, we allocated 2 CPU cores and 384 GiB of host RAM. The completed job took 20 minutes and peaked at 321 GiB while decoding the release.

The recorded Linux x86-64 setup used CPython 3.9.25, TensorFlow CPU 2.7 and PyTorch CPU 1.13.1. NeuralBench restores the released RNN and calls the compiled `lm_decoder` extension for 3-gram and 5-gram decoding. A fresh Linux build needs Python and zlib development headers, Git with sparse-checkout support, C and C++ compilers, GNU Make and `patchelf` on `PATH`. The commands below install CMake, Ninja and the Python wheel-building tools.

```sh
uv venv --python 3.9.25 --seed .venvs/speechbci-cpu
cpu="$PWD/.venvs/speechbci-cpu"
uv pip install --python "$cpu/bin/python" \
  numpy==1.23.5 scipy==1.11.1 tensorflow-cpu==2.7.0 protobuf==3.20.3 \
  hydra-core==1.3.2 edit_distance==1.0.6 tqdm ipywidgets \
  cmake==3.29.6 ninja 'setuptools<81' wheel packaging
uv pip install --python "$cpu/bin/python" torch==1.13.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
```

The catalog's setup stage reuses an installed, importable `lm-decoder==0.0.1+neuralbench.1`. If needed, it builds that wheel from the pinned SpeechBCI C++ sources in a temporary directory. The first build requires network access for the sources and their native dependencies. The wheel includes its OpenFST shared library and loads libtorch from the CPU environment.

Setup keeps the validated wheel in `.venvs/speechbci-cpu/share/neuralbench/speechbci/`. For offline decoder installation or repair, place a wheel built for the same CPython ABI and Linux platform in this directory. Setup verifies and installs it using the environment's `torch==1.13.1+cpu`. The Dryad archives and OPT checkpoint are separate inputs.

### OPT rescoring environment

The 600-trial rescoring run used an NVIDIA H100 80 GB, CPython 3.9.25 and the CUDA 12.4 PyTorch build. Setup selects the OPT-6.7B weights, which the rescoring stage loads in 8-bit mode. The earlier CUDA 11.7 and bitsandbytes 0.39.1 stack failed during H100 model loading. [OPT-6.7B model revision](https://huggingface.co/facebook/opt-6.7b/tree/a45aa65bbeb77c1558bc99bedc6779195462dab0)

```sh
uv venv --python 3.9.25 .venvs/speechbci-opt
opt="$PWD/.venvs/speechbci-opt/bin/python"
uv pip install --python "$opt" torch==2.5.1+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$opt" 'torch==2.5.1+cu124' bitsandbytes==0.45.5 \
  transformers==4.28.1 accelerate==0.20.3 numpy==1.23.5 scipy==1.11.1 \
  huggingface_hub==0.16.4 setuptools==80.9.0
```

The catalog's setup stage extracts the archives and fetches the pinned OPT snapshot into `models/opt-6.7b`. Its test stage produces RNN emissions, fixed 5-gram candidates, OPT predictions, 3-gram and training-utterance comparisons, and matched donor rows. The analysis stage runs in the normal NeuralBench environment. It reads `paired_rows.jsonl` and writes `alignment_rescoring.json` in the selected `output_dir`. To analyze saved rows elsewhere, set `paired_rows` to the input file. Set `summary` to choose a separate report path.
