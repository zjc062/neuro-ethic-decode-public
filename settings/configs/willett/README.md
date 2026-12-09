# Willett speech decoding

Place `derived.tar.gz`, `languageModel_5gram.tar.gz` and `languageModel.tar.gz` in `data/willett2023/`. The workflow uses the released RNN checkpoint and labeled TEST sessions 4–18. Those sessions served as validation during the original RNN training. The workflow settings list the archive and checkpoint paths, included sessions, 3-gram and 5-gram search parameters, and OPT score weights. [Alignment and rescoring settings](alignment_and_rescoring.json) [Willett data release](https://doi.org/10.5061/dryad.x69p8czpq)

Run `python main.py --experiment willett/alignment_and_rescoring --execute` from the repository root in the main Python 3.12 NeuralBench environment. It selects a Python 3.9 CPU interpreter for the frozen RNN and word decoder and a separate CUDA interpreter for OPT rescoring.

## RNN and WFST environment

For the CPU stage that generates candidate sentences with the 5-gram decoder, we allocated 2 CPU cores and 384 GiB of host RAM. The completed job took 20 minutes and peaked at 321 GiB while decoding the release.

The recorded Linux x86-64 setup used CPython 3.9.25, TensorFlow CPU 2.7 and PyTorch CPU 1.13.1. The CPU workflow restores the released RNN and calls the compiled `lm_decoder` extension for 3-gram and 5-gram decoding. A fresh Linux build needs Python and zlib development headers, Git with sparse-checkout support, C and C++ compilers, GNU Make and `patchelf` on `PATH`. The commands below install CMake, Ninja and the Python wheel-building tools.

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

The catalog's setup stage reuses an installed, importable `lm-decoder==0.0.1+neuralbench.1`. If needed, it builds the wheel in a temporary directory from the SpeechBCI repository and branch named in the settings under `decoder_build`. The first build requires network access for the sources and their native dependencies. The wheel includes its OpenFST shared library and loads libtorch from the CPU environment.

Setup keeps the validated wheel in `.venvs/speechbci-cpu/share/neuralbench/speechbci/`. For offline decoder installation or repair, place a wheel built for the same CPython ABI and Linux platform in this directory. Setup verifies and installs it using the environment's `torch==1.13.1+cpu`. The Dryad archives and OPT checkpoint are separate inputs.

## OPT rescoring environment

The 600-trial rescoring run used an NVIDIA H100 80 GB, CPython 3.9.25 and the CUDA 12.4 PyTorch build. Setup selects the OPT-6.7B weights, which the rescoring stage loads in 8-bit mode. The earlier CUDA 11.7 and bitsandbytes 0.39.1 stack failed during H100 model loading. [OPT-6.7B model](https://huggingface.co/facebook/opt-6.7b)

```sh
uv venv --python 3.9.25 .venvs/speechbci-opt
opt="$PWD/.venvs/speechbci-opt/bin/python"
uv pip install --python "$opt" torch==2.5.1+cu124 \
  --index-url https://download.pytorch.org/whl/cu124
uv pip install --python "$opt" 'torch==2.5.1+cu124' bitsandbytes==0.45.5 \
  transformers==4.28.1 accelerate==0.20.3 numpy==1.23.5 scipy==1.11.1 \
  huggingface_hub==0.16.4 setuptools==80.9.0
```

The catalog's setup stage extracts the archives and fetches the OPT files listed under `opt` into `models/opt-6.7b`. Both `opt.ref` and `decoder_build.ref` currently select the upstream `main` branches, which can change. The test stage produces RNN emissions, fixed 5-gram candidates, OPT predictions, 3-gram and training-utterance comparisons, and matched donor rows. The analysis stage runs in the normal NeuralBench environment. It reads `paired_rows.jsonl` and writes `alignment_rescoring.json` in the selected `output_dir`. To analyze saved rows elsewhere, set `paired_rows` to the input file. Set `summary` to choose a separate report path.

Archived reports without embedded settings use the bundled configuration as their record of the published protocol. Keep that file as published and pass a copy with `--set config=path/to/settings.json` when testing another protocol.
