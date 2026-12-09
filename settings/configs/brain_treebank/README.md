# Brain Treebank movies

Run the catalog from the repository root in the main NeuralBench environment.

Start with `brain_treebank/movie_language`. Its setup stage downloads 12 recordings from six participants and their metadata into `data/brain_treebank/`. Each recording has two aligned CSV tables, one for words and one for nonverbal events, under `braintreebank_features_time_alignment/` in that directory. If you already have the recordings, rerun setup to add the tables. [Recording selection](movie_language.json)

```bash
python main.py --experiment brain_treebank/movie_language --stage setup --execute
```

Run the same experiment with `--stage train test analysis` to fit and score the cross-movie folds. The workflow reads the recordings and prepares the features using the Neuroprobe Lite electrode selection. The context, training-source and preprocessing comparisons use this first experiment's saved features or predictions.

In the results directory, each JSON file under `fold_events/` lists the events used for training and testing in one fold, in prediction order. Each entry gives the movie session, event label and sample position.
