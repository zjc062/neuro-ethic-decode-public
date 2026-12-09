"""Check that the study configuration reaches movie folds and their spectral features."""

import json

import numpy as np
import pandas as pd
import torch

from .features import MovieSpectrum
from .folds import CrossSessionFold


def test_configured_movie_fold(tmp_path):
    label_dir = tmp_path / "electrode_labels" / "sub_1"
    label_dir.mkdir(parents=True)
    (label_dir / "electrode_labels.json").write_text(json.dumps(["T1", "T2", "T3"]))
    alignments = tmp_path / "braintreebank_features_time_alignment"
    alignments.mkdir()
    for trial in [4, 8]:
        prefix = alignments / f"subject1_trial{trial}_words_df.csv"
        pd.DataFrame(
            {
                "original_index": range(20),
                "est_idx": range(20),
                "pos": ["VERB", "NOUN"] * 10,
                "text": ["word"] * 20,
            }
        ).to_csv(prefix, index=False)
    settings = {
        "movies": {"1": {"4": "training-movie", "8": "held-out-movie"}},
        "electrodes": {"1": ["T3", "T1"]},
        "event_sampling": {"max_per_class": 3, "seed": 12},
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(settings))

    fold = CrossSessionFold(1, 8, "word_part_speech", tmp_path, selection=path)

    assert fold.subject.electrode_labels == ["T3", "T1"]
    assert fold.train.movie_name == "training-movie"
    assert fold.test.dataset.movie_name == "held-out-movie"
    assert len(fold.train) == 6
    assert len(fold.val) == len(fold.test) == 3
    expected = np.sort(
        np.random.RandomState(12).choice(np.arange(0, 20, 2), 3, replace=False)
    )
    np.testing.assert_array_equal(fold.train.label_indices[1], expected)


def test_configured_movie_stft():
    policy = dict(
        nperseg=256, poverlap=0.5, window="hamming", min_frequency=16, max_frequency=32
    )
    voltage = torch.arange(2048, dtype=torch.float32).reshape(1, -1)
    raw = torch.stft(
        voltage,
        n_fft=256,
        hop_length=128,
        window=torch.hamming_window(256),
        return_complex=True,
    )
    # With 2048 Hz recordings and a 256-sample FFT, 16–32 Hz are bins 2, 3 and 4.
    expected = raw[:, 2:5].transpose(1, 2).unsqueeze(0)
    actual = MovieSpectrum(["T1"], {"stft": policy}).complex(voltage)
    torch.testing.assert_close(actual, expected)
