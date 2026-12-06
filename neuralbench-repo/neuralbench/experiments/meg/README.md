# MEG typing

The Farmako experiments start with released model predictions. The four SpanishBCBL experiments start with continuous MEG recordings and the native Brain2Qwerty v1 keystroke model. Paths in the JSON configurations are relative to the checkout root.

## Farmako prediction ensemble

The setup stage downloads five prediction tables, the reference decoder and the Spanish nine-gram language model from the pinned release. The language model is 6.18 GB. The stage checks every file against the release checksums. Use an interpreter with NumPy, pandas, matplotlib, huggingface_hub and KenLM 0.3.0 compiled for order 10. With a C++ toolchain and CMake installed, build the Python reader from source in that environment. Supply the same interpreter when running the catalog.

```sh
MAX_ORDER=10 python -m pip install --no-cache-dir --no-binary=kenlm kenlm==0.3.0
python main.py --experiment meg/typing/meg_prior_and_pairing --stage setup test analysis --execute
python main.py --experiment meg/typing/meg_language_model_interaction --stage test analysis --execute
```

The prior/pairing analysis reproduces the published score on 521 sentences and compares aligned, prior and permuted predictions on 190 donor-matched sentences from 19 participants. The language-model interaction reuses those decode journals, turns off the LM score on the same matched support, and reports both cue and typed targets.

## SpanishBCBL recordings

The catalog loads the MEG code in this directory as `experiments.meg` so that the worker can import the NeuroAI libraries installed in its own environment.

NeuralBench loads SpanishBCBL recordings, builds keystroke windows, trains the sentence decoder and scores the held-out predictions. The local implementation adapts Meta’s Brain2Qwerty v1 model and study processing under CC BY-NC 4.0. [Study and model](brain2qwerty/) · [License](brain2qwerty/LICENSE) · [Original revision](https://github.com/facebookresearch/brain2qwerty/tree/5f9889621d0df391c5aab37c996683d308e6e926)

Use Python 3.12 with the released NeuralSet, NeuralTrain and NeuralFetch 0.2.2 APIs. Install the MEG environment from the project root.

```sh
python3.12 -m venv .venvs/brain2qwerty
.venvs/brain2qwerty/bin/python -m pip install -r settings/configs/meg/requirements.txt
```

Training setup also uses the `lmplz` executable to fit a 5-gram language model. The original experiment built it from KenLM revision `5535415a7bac6d0039e696a38f9baa0ab490f2f5` with `KENLM_MAX_ORDER=6`. If the executable is outside PATH, set `lmplz` in `settings/configs/meg/brain2qwerty.json` to its location.

Place the MEG subtree of the `bcbl190626/SpanishBCBL` dataset (revision `88f9096c6ce3a3fb17cc7b8e3131ff7f96da5684`) under `data/SpanishBCBL`. The study reads `MEG/FIF` and `MEG/logs`. The catalog selects the native interpreter automatically. From the checkout root, run the experiments in this order.

```sh
python main.py --experiment meg/typing/brain2qwerty_training_and_postfit --stage setup train val test analysis --execute
python main.py --experiment meg/typing/continuous_readout_grid --stage setup --execute
python main.py --experiment meg/typing/continuous_readout_profile --stage setup --execute
python main.py --experiment meg/typing/continuous_detection --stage train val analysis --execute
```

The pooled decoder uses 153,797 training keys and 19,299 validation keys, selects its checkpoint by validation CER, and evaluates five decoding arms on the 19,964 held-out keys. Its output directory contains `keystroke_splits.parquet`, with one row per keystroke giving the recording, sentence, timing and assigned split. It also contains the frozen configuration, checkpoint and character LM. The continuous grid exports guarded TRAIN/VAL windows from one recording. The corresponding `grid_times_and_events.json` lists their centers, eligible intervals and observed key presses. The profile checks native sentence logits and fixed-clock readout on that support. The detector fits neural-plus-timing and timing-only heads, calibrates each on development clocks within TRAIN, and reports event and token errors on VAL. Its analysis stage validates the saved embeddings, head normalization, thresholds and predictions.
