# Brain2Qwerty MEG typing

The Farmako experiments start with released model predictions. The two SpanishBCBL workflows start with continuous MEG recordings and the native Brain2Qwerty v1 keystroke model. Paths in the JSON configurations are relative to the checkout root.

## Farmako prediction ensemble

The setup stage reads five prediction tables and the 6.18 GB Spanish nine-gram language model from `release_dir`. It downloads missing files from Farmako’s `beta-0.2-open-weights` release. To use an archived copy from the paper run, set `release_dir` to that copy. The recording-contribution settings list the expected files and each table's ensemble weight. The language-model interaction uses the same ensemble. [Recording-contribution settings](recording_contribution.json) · [Language-model interaction settings](language_model_interaction.json)

When you change ensemble inputs, weights or decoding parameters, choose new `scratch_dir` and `output_dir` locations. To open a known paper run saved before the workflow recorded its settings, use that run’s original three-path JSON (`release_dir`, `scratch_dir`, `output_dir`).

The local beam decoder adapts Farmako Health's ensemble decoding script, released under CC BY-NC 4.0. Farmako built on the original Brain2Qwerty model and recordings from the Basque Center on Cognition, Brain and Language (BCBL). [Farmako Health decoder](https://huggingface.co/farmakohealth/brain2qwerty-v1-beta/blob/beta-0.2-open-weights/scripts/ensemble_decode_grid.py) · [Farmako license and attribution](https://huggingface.co/farmakohealth/brain2qwerty-v1-beta#license-and-attribution)

Run both workflows in a Python environment with NumPy, pandas, matplotlib, huggingface_hub and KenLM 0.3.0 compiled for order 10. With a C++ toolchain and CMake installed, build the KenLM Python reader from source in that environment.

```sh
MAX_ORDER=10 python -m pip install --no-cache-dir --no-binary=kenlm kenlm==0.3.0
python main.py --experiment brain2qwerty/recording_contribution --stage setup test analysis --execute
python main.py --experiment brain2qwerty/language_model_interaction --stage test analysis --execute
```

The prior/pairing analysis reproduces the published score on 521 sentences and compares aligned, prior and permuted predictions on 190 donor-matched sentences from 19 participants. The language-model interaction reuses those decode journals, turns off the LM score on the same matched support, and reports both cue and typed targets.

## SpanishBCBL recordings

The decoder training workflow loads SpanishBCBL recordings, builds keystroke windows, trains the sentence decoder and scores the held-out predictions. The local implementation adapts Meta’s Brain2Qwerty v1 model and study processing under CC BY-NC 4.0. [Study and model](../../../experiments/brain2qwerty/decoder_training/) · [License](../../../experiments/brain2qwerty/decoder_training/LICENSE) · [Upstream Brain2Qwerty](https://github.com/facebookresearch/brain2qwerty)

Use Python 3.12 with the released NeuralSet, NeuralTrain and NeuralFetch 0.2.2 APIs. Install the MEG environment from the project root.

```sh
python3.12 -m venv .venvs/brain2qwerty
.venvs/brain2qwerty/bin/python -m pip install -r settings/configs/brain2qwerty/requirements.txt
```

Training setup also uses the KenLM `lmplz` executable to fit a 5-gram language model. The experiment used a build with `KENLM_MAX_ORDER=6`. If the executable is outside PATH, set `lmplz` in the training settings to its location. [Decoder training settings](decoder_training.json)

Place the MEG subtree of the SpanishBCBL dataset under `data/SpanishBCBL`, or set `dataset` in the training settings to its location. The study reads `MEG/FIF` and `MEG/logs`. [SpanishBCBL recordings](https://huggingface.co/datasets/bcbl190626/SpanishBCBL)

The catalog selects the native interpreter automatically. From the checkout root, run the experiments in this order.

```sh
python main.py --experiment brain2qwerty/decoder_training --stage setup train val test analysis --execute
python main.py --experiment brain2qwerty/continuous_detection --stage setup train val analysis --execute
```

The pooled decoder uses 153,797 training keys and 19,299 validation keys, selects its checkpoint by validation CER, and evaluates five decoding arms on the 19,964 held-out keys. The [native decoder donor table](decoder_training_donors.csv) records the paired sentence for each of 214 held-out presentations. Its 307 empty donor entries identify presentations with no eligible partner. The training output directory contains `keystroke_splits.parquet`, with one row per keystroke giving the recording, sentence, timing and assigned split. It also contains the frozen configuration, checkpoint and character LM. The continuous grid exports guarded TRAIN/VAL windows from one recording. The corresponding `grid_times_and_events.json` lists their centers, eligible intervals and observed key presses. The profile checks native sentence logits and fixed-clock readout on that support. The detector fits neural-plus-timing and timing-only heads, calibrates each on development clocks within TRAIN, and reports event and token errors on VAL. Its analysis stage validates the saved embeddings, head normalization, thresholds and predictions.
