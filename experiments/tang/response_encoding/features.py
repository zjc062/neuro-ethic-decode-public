"""Transform each narrative into aligned acoustic, word-timing and contextual predictors."""

import json
from math import gcd
from pathlib import Path

from ...artifact_paths import renamed_keyword
from ..language_model import TangGPT
from ..story_decoding.forward_model import get_lanczos_mat
from ..transcripts import read_intervals
from . import load_settings


def acoustic_features(audio_path: Path, *, recipe=None):
    """Compute the configured HTK log-mel bands from a waveform.

    Parameters
    ----------
    audio_path : pathlib.Path
        Mono or stereo PCM or floating-point WAV file.

    Returns
    -------
    times, features, duration : tuple
        Frame centers in seconds, frame-by-band log energies and stimulus duration in seconds.
    """
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly, spectrogram

    sr, waveform = wavfile.read(audio_path)
    if waveform.dtype.kind in "iu":
        info = np.iinfo(waveform.dtype)
        midpoint = (info.max + 1) / 2 if waveform.dtype.kind == "u" else 0
        waveform = (waveform.astype(np.float64) - midpoint) / (info.max + 1 - midpoint)
    else:
        waveform = waveform.astype(np.float64)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if waveform.ndim != 1 or not np.isfinite(waveform).all():
        raise ValueError("Audio must be finite mono/stereo samples.")
    duration = len(waveform) / sr
    recipe = load_settings()["features"] if recipe is None else recipe
    audio_hz = recipe["audio_hz"]
    factor = gcd(sr, audio_hz)
    waveform = resample_poly(waveform, audio_hz // factor, sr // factor)
    freq, times, power = spectrogram(
        waveform,
        fs=audio_hz,
        window="hann",
        nperseg=recipe["frame_samples"],
        noverlap=recipe["frame_samples"] - recipe["hop_samples"],
        nfft=recipe["n_fft"],
        detrend=False,
        scaling="density",
        mode="psd",
    )
    hz_to_mel = lambda x: 2595 * np.log10(1 + x / 700)
    edges = 700 * (
        10
        ** (
            np.linspace(
                hz_to_mel(recipe["mel_min_hz"]),
                hz_to_mel(recipe["mel_max_hz"]),
                recipe["mel_bands"] + 2,
            )
            / 2595
        )
        - 1
    )
    filters = np.zeros((recipe["mel_bands"], len(freq)))
    for band, (left, center, right) in enumerate(zip(edges, edges[1:], edges[2:])):
        filters[band] = np.maximum(
            0,
            np.minimum(
                (freq - left) / (center - left), (right - freq) / (right - center)
            ),
        )
    return times, np.log(np.maximum(filters @ power, recipe["log_floor"])).T, duration


def word_features(
    model, transcript_path, query_times, *, batch_size=64, deadline=None, recipe=None
):
    """Align word-midpoint impulses and contextual embeddings to BOLD times."""
    import numpy as np

    recipe = load_settings()["features"] if recipe is None else recipe
    markers = set(recipe["excluded_transcript_markers"])
    context = recipe["preceding_context_words"]
    intervals = read_intervals(Path(transcript_path), 1)
    rows = [row for row in intervals if row[2].lower().strip("{}").strip() not in markers]
    words = [r[2].lower() for r in rows]
    times = np.array([(float(r[0]) + float(r[1])) / 2 for r in rows])
    if len(words) < context + 1:
        raise ValueError(
            f"A story needs at least {context + 1} native words for this context."
        )
    ids = model.get_story_array(words, context)
    embeddings = []
    first = None
    for start in range(0, len(ids), batch_size):
        if deadline is not None:
            deadline()
        hidden = model.get_hidden(
            ids[start : start + batch_size], layer=recipe["contextual_layer"]
        )
        if first is None:
            first = hidden[0, :context]
        embeddings.append(hidden[:, context])
    contextual = np.vstack([first, np.vstack(embeddings)[: len(words) - context]])
    align = get_lanczos_mat(times, query_times, window=recipe["interpolation_window"])
    return align @ np.ones((len(words), 1)), align @ contextual


class StoryFeatureEncoder:
    """Read the released GPT once and reuse it across all aligned narratives.

    Parameters
    ----------
    story_inputs : StoryInputs
        Sampling interval, vocabulary and model directory of this dataset.
    device : str
        Torch device for the frozen contextual feature extractor.
    deadline : callable, optional
        Wall-time check called between batches.
    """

    @renamed_keyword("manifest", "story_inputs")
    def __init__(self, story_inputs, *, device="cpu", deadline=None, recipe=None):
        self.story_inputs = story_inputs
        self.recipe = load_settings()["features"] if recipe is None else recipe
        self.device = device
        self.deadline = deadline
        self._gpt = None

    @property
    def manifest(self):
        """Compatibility name for story_inputs in existing notebooks."""
        return self.story_inputs

    @manifest.setter
    def manifest(self, inputs):
        self.story_inputs = inputs

    def story_features(self, row):
        """Calculate unscaled predictors at the response sampling times.

        Parameters
        ----------
        row : EncodingStory
            WAV, TextGrid and response timing for one narrative.

        Returns
        -------
        dict
            Arrays of acoustic, word-timing and contextual predictors per TR,
            with their response times in seconds.
        """
        import numpy as np

        inputs = self.story_inputs
        recipe = self.recipe
        query_times = (
            row.response_start_seconds + np.arange(row.response_rows) * inputs.tr_seconds
        )
        audio_times, acoustic, duration = acoustic_features(row.audio, recipe=recipe)
        if query_times[-1] > duration + inputs.tr_seconds or query_times[0] < 0:
            raise ValueError("Declared response times extend beyond the stimulus audio.")
        # Bound the acoustic interpolation matrix to 64 response times. Include the
        # previous time when the final block contains a single TR to retain its cutoff.
        blocks = []
        for start in range(0, len(query_times), 64):
            times = query_times[start : start + 64]
            count = len(times)
            if count == 1:
                times = times[0] + np.array([-inputs.tr_seconds, 0.0])
            weights = get_lanczos_mat(
                audio_times, times, window=recipe["interpolation_window"]
            )
            blocks.append((weights @ acoustic)[-count:])
        acoustic_tr = np.vstack(blocks)
        if self._gpt is None:
            self._gpt = TangGPT(
                inputs.language_model_directory,
                json.loads(inputs.vocabulary.read_text()),
                device=self.device,
            )
        timing, contextual = word_features(
            self._gpt, row.transcript, query_times, deadline=self.deadline, recipe=recipe
        )
        result = dict(
            acoustic=acoustic_tr,
            timing=timing,
            contextual=contextual,
            times_seconds=query_times,
        )
        validate_features(result, row.response_rows, recipe=recipe)
        return result


def validate_features(result, rows, *, recipe=None):
    import numpy as np

    recipe = load_settings()["features"] if recipe is None else recipe
    shapes = dict(
        acoustic=(rows, recipe["mel_bands"]),
        timing=(rows, 1),
        contextual=(rows, recipe["contextual_dimensions"]),
        times_seconds=(rows,),
    )
    if any(result[key].shape != shape for key, shape in shapes.items()):
        raise ValueError(
            "Stimulus feature shape differs from the configured feature dimensions."
        )
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Nonfinite stimulus features; no silent replacement.")
