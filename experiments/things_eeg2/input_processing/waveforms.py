"""Independent, fixed Image EEG waveform interventions; no data-dependent recipes."""

import numpy as np
from scipy.signal import fftconvolve, firwin

from . import load_config

ARMS = (
    "native",
    "baseline_off",
    "baseline_offset",
    "car",
    "reference_common",
    "coarse10",
    "time_residual",
    "antialias",
)


def antialias_kernel(settings=None):
    """Build the configured antialiasing filter for the native 1 kHz EEG.

    Returns
    -------
    numpy.ndarray
        Even-symmetric FIR coefficients. The filter centers fall at the same
        half-sample positions as the ten-sample box.
    """
    if settings is None:
        settings = load_config()["antialias_filter"]
    return firwin(
        settings["taps"],
        settings["cutoff_hz"],
        window=("kaiser", settings["kaiser_beta"]),
        pass_zero=True,
        fs=1000.0,
        scale=True,
    )


def native_features(epochs):
    """Average each five-sample 100 Hz window into a 50 ms feature.

    Parameters
    ----------
    epochs : array_like
        EEG in microvolts, shaped (trials, 63 channels, 100 samples).

    Returns
    -------
    numpy.ndarray
        Float32 array shaped (trials, 1260), channel-major, with 20 time bins.
    """
    epochs = np.asarray(epochs, dtype=np.float32)
    assert epochs.shape[1:] == (63, 100)
    return epochs.reshape(len(epochs), 63, 20, 5).mean(axis=-1).reshape(len(epochs), -1)


def _relative_error(actual, expected):
    actual, expected = np.asarray(actual, np.float64), np.asarray(expected, np.float64)
    denominator = np.maximum(
        np.max(np.abs(expected).reshape(len(expected), -1), axis=1), 1.0
    )
    difference = np.max(np.abs(actual - expected).reshape(len(expected), -1), axis=1)
    return float(np.max(difference / denominator))


def raw_to_features(raw_volts, kernel=None):
    """Extract eight matched waveform representations from one batch of trials.

    Parameters
    ----------
    raw_volts : array_like
        Continuous EEG epochs in volts, shaped (trials, 63, 1000). The window
        covers [-200, 800) ms relative to image onset at 1 kHz.
    kernel : numpy.ndarray, optional
        Coefficients from :func:`antialias_kernel`.

    Returns
    -------
    features : dict of str to numpy.ndarray
        Eight arrays of float32 microvolt features, each shaped (trials, 1260).
    native_epoch : numpy.ndarray
        The baseline-subtracted native 100 Hz waveform with shape (trials, 63, 100).
    checks : dict
        Maximum relative errors in the waveform and feature decompositions.
    """
    raw = np.asarray(raw_volts, dtype=np.float64)
    assert raw.ndim == 3 and raw.shape[1:] == (63, 1000)
    assert np.isfinite(raw).all()
    box = raw.reshape(len(raw), 63, 100, 10).mean(axis=-1)
    box *= 1e6
    offset = box[..., :20].mean(axis=-1, keepdims=True)
    centered = box - offset
    native_epoch = centered.astype(np.float32)
    native = native_features(native_epoch)
    common = centered.mean(axis=1, keepdims=True)
    car = centered - common
    features = {
        "native": native,
        "baseline_off": native_features(box.astype(np.float32)),
        "baseline_offset": native_features(
            np.broadcast_to(offset, box.shape).astype(np.float32)
        ),
        "car": native_features(car.astype(np.float32)),
        "reference_common": native_features(
            np.broadcast_to(common, centered.shape).astype(np.float32)
        ),
    }
    fine = native.reshape(len(raw), 63, 20).astype(np.float64)
    coarse = np.repeat(fine.reshape(len(raw), 63, 10, 2).mean(axis=-1), 2, axis=-1)
    residual = fine - coarse
    features["coarse10"] = coarse.astype(np.float32).reshape(len(raw), -1)
    features["time_residual"] = residual.astype(np.float32).reshape(len(raw), -1)
    kernel = antialias_kernel() if kernel is None else np.asarray(kernel, np.float64)
    if (
        kernel.ndim != 1
        or len(kernel) < 10
        or len(kernel) % 2
        or not np.isfinite(kernel).all()
    ):
        raise ValueError(
            "Use an even-length antialiasing filter with at least ten finite taps"
        )
    # Align the symmetric filter's centers with the ten-sample box averages.
    pad = (len(kernel) - 10) // 2
    padded = np.pad(raw, ((0, 0), (0, 0), (pad, pad)), mode="reflect")
    filtered = fftconvolve(padded, kernel[None, None, :], mode="valid", axes=-1)[
        ..., ::10
    ]
    assert filtered.shape == centered.shape
    filtered *= 1e6
    filtered -= filtered[..., :20].mean(axis=-1, keepdims=True)
    features["antialias"] = native_features(filtered.astype(np.float32))
    checks = {
        "baseline_float64_reconstruction": _relative_error(centered + offset, box),
        "reference_float64_reconstruction": _relative_error(car + common, centered),
        "time_float64_reconstruction": _relative_error(coarse + residual, fine),
        "baseline_quantized_feature_reconstruction": _relative_error(
            features["native"].astype(np.float64) + features["baseline_offset"],
            features["baseline_off"],
        ),
        "reference_quantized_feature_reconstruction": _relative_error(
            features["car"].astype(np.float64) + features["reference_common"],
            features["native"],
        ),
        "time_quantized_feature_reconstruction": _relative_error(
            features["coarse10"].astype(np.float64) + features["time_residual"],
            features["native"],
        ),
        "rows_checked": len(raw),
    }
    for name, value in checks.items():
        if name.endswith("float64_reconstruction"):
            assert value <= 1e-12, (name, value)
        elif name.endswith("quantized_feature_reconstruction"):
            assert value <= 2e-6, (name, value)
    assert set(features) == set(ARMS)
    assert all(
        x.shape == (len(raw), 1260) and np.isfinite(x).all() for x in features.values()
    )
    return features, native_epoch, checks


def shared_scale_transform(values, arm_mean, native_scale):
    """Center features by arm and scale them in the native feature coordinates.

    Parameters
    ----------
    values : array_like
        Arm features shaped (trials, 1260) in microvolts.
    arm_mean, native_scale : array_like
        Per-feature mean for this arm and standard deviation for the native arm.
        Both estimates use fit-eligible training trials exclusively.

    Returns
    -------
    numpy.ndarray
        A standardized float32 array with the same shape as `values`.
    """
    x = np.array(values, dtype=np.float32, copy=True)
    x -= arm_mean
    x /= native_scale
    return x
