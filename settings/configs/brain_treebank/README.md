# Brain Treebank movies

Run the catalog from the repository root in the main NeuralBench environment.

Start with `brain_treebank/movie_language`. Its setup stage downloads 12 recordings from six participants and their metadata into `data/brain_treebank/`. Each recording has two aligned CSV tables, one for words and one for nonverbal events, under `braintreebank_features_time_alignment/` in that directory. If you already have the recordings, rerun setup to add the tables. [Recording selection](movie_language.json)

```bash
python main.py --experiment brain_treebank/movie_language --stage setup --execute
```

Run the same experiment with `--stage train test analysis` to fit and score the cross-movie folds. The workflow reads the recordings and prepares features using the tasks, spectral settings and classifier specified in `movie_language.json`. Neuroprobe Lite supplies each participant’s movie pair, ordered electrode labels and balanced event-sampling rules. [Movie analysis settings](movie_language.json) · [Neuroprobe Lite selection](neuroprobe_lite.json) · [Neuroprobe license](../../../experiments/brain_treebank/neuroprobe_lite/LICENSE)

The context, training-movie and input-feature analyses read those saved features or predictions. Each has a settings file for its folds, models or comparisons. [Language context](language_context.json) · [Training movie](training_movie.json) · [Input features](input_features.json)

In the results directory, each JSON file under `fold_events/` lists the events used for training and testing in one fold, in prediction order. Each entry gives the movie session, event label and sample position.

Historical movie features and results use the published settings. When changing the analysis or electrode selection, use a new `cache_dir` and `output_dir`.
