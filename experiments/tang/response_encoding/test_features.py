import numpy as np
from scipy.io import wavfile

from . import features, load_settings


def test_configured_acoustic_and_contextual_features(tmp_path, monkeypatch):
    recipe = dict(
        load_settings()["features"],
        audio_hz=8000,
        mel_bands=3,
        mel_max_hz=3600,
        frame_samples=128,
        hop_samples=64,
        n_fft=128,
        preceding_context_words=2,
        contextual_layer=4,
    )
    wav = tmp_path / "stimulus.wav"
    wavfile.write(wav, 8000, np.ones(8000, dtype=np.float32))
    times, acoustic, _ = features.acoustic_features(wav, recipe=recipe)
    assert acoustic.shape == (len(times), 3)
    np.testing.assert_allclose(np.diff(times), 64 / 8000)

    class Model:
        def get_story_array(self, words, context):
            assert len(words) == 6 and context == 2
            return np.zeros((len(words), context + 1))

        def get_hidden(self, ids, layer):
            assert layer == 4
            return np.ones((*ids.shape, 4))

    monkeypatch.setattr(
        features,
        "read_intervals",
        lambda *_: [(i, i + 1, "word") for i in range(6)],
    )
    timing, context = features.word_features(
        Model(), "story", np.arange(3), recipe=recipe
    )
    assert timing.shape == (3, 1)
    assert context.shape == (3, 4)
