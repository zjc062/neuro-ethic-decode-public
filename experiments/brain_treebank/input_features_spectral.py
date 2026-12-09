"""BrainTreebank magnitude, time, frequency and complex-STFT feature representations."""

import numpy as np
from sklearn.preprocessing import StandardScaler

BLOCKS = ("magnitude", "real", "imag")


def normalized_and_stats(values):
    """Normalize each contact within a single neural window.

    Parameters
    ----------
    values : array-like
        Magnitude spectra with axes (window, contact, time bin, frequency bin).

    Returns
    -------
    normalized, stats, mean, sd : tuple of ndarray
        Normalized spectra, concatenated contact means and population standard
        deviations, and the two broadcastable moments.
    """
    x = np.array(values, copy=True)
    mean = x.mean(axis=(2, 3), keepdims=True)
    sd = x.std(axis=(2, 3), keepdims=True, ddof=0)
    x -= mean
    x /= sd + 1e-5
    stats = np.concatenate((mean.reshape(len(x), -1), sd.reshape(len(x), -1)), axis=1)
    return x, stats, mean, sd


def normalization_features(feature, spec):
    """Build the classifier matrix for one normalization and reference arm.

    Parameters
    ----------
    feature : dict of ndarray
        Window-aligned magnitude blocks from retained, released or removed voltage.
    spec : dict
        The feature choice and within-window normalization settings for the arm.

    Returns
    -------
    ndarray
        Window-by-feature matrix before any TRAIN-fitted standardization.
    """
    kind = spec["feature"]
    if kind in ("kept", "stats", "kept_and_stats"):
        if spec["window_norm"] or kind in ("stats", "kept_and_stats"):
            norm, stats, _, _ = normalized_and_stats(feature["kept"])
            if kind == "stats":
                return stats
            x = norm.reshape(len(norm), -1)
            return np.concatenate((x, stats), axis=1) if kind == "kept_and_stats" else x
        x = np.array(feature["kept"], copy=True)
        return x.reshape(len(x), -1)
    if kind == "kept_and_removed":
        return np.concatenate(
            [
                np.asarray(feature[k]).reshape(len(feature[k]), -1)
                for k in ("kept", "removed")
            ],
            axis=1,
        )
    x = np.array(feature[kind], copy=True)
    return x.reshape(len(x), -1)


def fit_phase_scalers(blocks):
    """Estimate coordinate-wise standardizers on the training movie.

    Parameters
    ----------
    blocks : dict of ndarray
        Magnitude, real and imaginary blocks, sharing the same training events and
        contact, time and frequency dimensions.

    Returns
    -------
    dict of StandardScaler
        One fitted scaler for each block, reused on the held-out movie.
    """
    assert set(blocks) == set(BLOCKS)
    return {
        key: StandardScaler().fit(np.asarray(blocks[key]).reshape(len(blocks[key]), -1))
        for key in BLOCKS
    }


def phase_features(blocks, scalers, arm, batch_size=64):
    """Embed magnitude or complex coefficients in the shared classifier space.

    Parameters
    ----------
    blocks : dict of ndarray
        Magnitude, real and imaginary coefficients with window, contact, time and
        frequency axes.
    scalers : dict of StandardScaler
        Coordinate standardizers fitted on the training movie.
    arm : {"magnitude", "complex", "joint"}
        Select magnitude, the real/imaginary pair, or all three blocks.
    batch_size : int
        Number of windows transformed at a time.

    Returns
    -------
    ndarray
        Flattened float32 matrix with zero columns for inactive blocks.
    """
    if arm not in ("magnitude", "complex", "joint"):
        raise ValueError(f"Unknown phase representation {arm!r}")
    shape = blocks["magnitude"].shape
    assert all(x.shape == shape for x in blocks.values())
    n = shape[0]
    width = int(np.prod(shape[1:]))
    output = np.zeros((n, 3 * width), dtype=np.float32)
    active = {"magnitude": ("magnitude",), "complex": ("real", "imag"), "joint": BLOCKS}[
        arm
    ]
    for key in active:
        block_index = BLOCKS.index(key)
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            x = np.array(blocks[key][start:stop], dtype=np.float32, copy=True).reshape(
                stop - start, width
            )
            output[start:stop, block_index * width : (block_index + 1) * width] = scalers[
                key
            ].transform(x)
    return output


def spectral_component(values, scaler, arm, domain, batch_size=32):
    """Split centered STFT magnitudes along time or frequency.

    Parameters
    ----------
    values : ndarray
        Magnitude array with axes (window, contact, 17 time bins, 38 frequency bins).
    scaler : StandardScaler
        Full-feature standardizer fitted on TRAIN.
    arm : str
        Requested component, full spectrum, or sum of both components.
    domain : {"temporal", "frequency"}
        Decompose the time mean and residual or retain half of the frequency bins.
    batch_size : int
        Number of event windows processed at a time.

    Returns
    -------
    ndarray
        Window-by-feature matrix in the full standardized spectral coordinate system.
    """
    if values.ndim != 4 or values.shape[-1] < 2:
        raise ValueError("Expected [window, electrode, time bin, frequency bin]")
    midpoint = values.shape[-1] // 2
    shape = values.shape[1:]
    output = np.empty((len(values), int(np.prod(shape))), dtype=np.float32)
    mu, sigma = scaler.mean_.reshape(shape), scaler.scale_.reshape(shape)
    baseline = mu.mean(axis=1, keepdims=True)
    for start in range(0, len(values), batch_size):
        raw = values[start : start + batch_size]
        if domain == "frequency" or arm == "full":
            part = scaler.transform(
                np.array(raw, copy=True).reshape(len(raw), -1)
            ).reshape(raw.shape)
            if arm == "lower_half":
                part[..., midpoint:] = 0
            elif arm == "upper_half":
                part[..., :midpoint] = 0
            elif arm not in ("full", "joint_sum"):
                raise ValueError(f"Unknown frequency representation {arm!r}")
        elif domain == "temporal":
            raw64 = np.asarray(raw, dtype=np.float64)
            mean = raw64.mean(axis=2, keepdims=True)
            kept = (mean - baseline) / sigma
            removed = ((raw64 - mean) - (mu - baseline)) / sigma
            if arm == "temporal_mean":
                part = kept
            elif arm == "temporal_residual":
                part = removed
            elif arm == "joint_sum":
                part = kept + removed
            else:
                raise ValueError(f"Unknown temporal representation {arm!r}")
        else:
            raise ValueError(f"Unknown spectral domain {domain!r}")
        output[start : start + len(raw)] = part.reshape(len(raw), -1)
    return output
