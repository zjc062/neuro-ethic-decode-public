"""Levy typing log times, sentence groups, and EEG clock synchronization."""

import configparser
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat


def read_ini(path):
    """Read the structured sections of a BrainVision header or marker file."""
    text = (
        Path(path)
        .read_text(encoding="utf-8-sig", errors="replace")
        .split("[Comment]", 1)[0]
    )
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.read_string(text[text.index("[") :])
    return parser


def struct_rows(value):
    """Yield MATLAB struct records in original input order."""
    if isinstance(value, dict):
        yield value
    elif hasattr(value, "_fieldnames"):
        yield {key: getattr(value, key) for key in value._fieldnames}
    elif isinstance(value, (np.ndarray, list, tuple)):
        for item in np.asarray(value, dtype=object).flat:
            yield from struct_rows(item)


def sentence_group(text, seed, split_fractions):
    """Assign the same presented sentence to one split across all recordings.

    Parameters
    ----------
    text : str
        Lowercase sentence formed from normalized RSVP stimulus words.
    seed : int
        Seed used for all participants and recordings.
    split_fractions : sequence of float
        Ordered train, validation and test fractions.

    Returns
    -------
    group : str
        Stable identifier of the presented sentence.
    split : int
        Train (0), validation (1) or test (2) partition.
    """
    group = hashlib.sha256(text.encode()).hexdigest()
    value = hashlib.sha256(f"{seed}:sentence:{group}".encode()).hexdigest()
    draw = int(value[:16], 16) / 2**64
    train, valid, _ = split_fractions
    return group, (0 if draw < train else 1 if draw < train + valid else 2)


def read_trials(log_path, seed, split_fractions):
    """Read typing trials and events from the RSVP and keyboard log.

    Parameters
    ----------
    log_path : str or pathlib.Path
        MATLAB file containing the `pr_trials` struct.
    seed : int
        Global sentence partition seed.
    split_fractions : sequence of float
        Train, validation and test fractions, in that order.

    Returns
    -------
    trials : dict
        Trial ID mapped to log-time bounds (s), sentence group, split and
        whether the presented sentence could be reconstructed.
    events : list of tuple
        Stable time-ordered (log seconds, marker code, trial ID, is_keypress).
    """
    data = loadmat(log_path, simplify_cells=True, variable_names=["pr_trials"])[
        "pr_trials"
    ]
    keys, rsvps = data["key"], data["rsvp"]
    trials, events = {}, []
    for idx in range(max(len(keys), len(rsvps))):
        key_rows = list(struct_rows(keys[idx])) if idx < len(keys) else []
        rsvp_rows = list(struct_rows(rsvps[idx])) if idx < len(rsvps) else []
        times = [float(row["Time"]) for row in key_rows] + [
            float(row["t"]) for row in rsvp_rows
        ]
        if not times:
            continue
        sentence = " ".join(
            " ".join(str(row["stim"]).lower().split()) for row in rsvp_rows
        )
        group, split = sentence_group(sentence, seed, split_fractions)
        trials[idx] = (min(times), max(times), group, split, bool(sentence))
        # Stable chronology: the historical log parser added keypresses before RSVP.
        events.extend(
            (float(row["Time"]), int(row["Keycode"]), idx, True)
            for row in key_rows
            if int(row.get("Pressed", 0)) == 1
        )
        events.extend((float(row["t"]), 10, idx, False) for row in rsvp_rows)
    return trials, sorted(events, key=lambda row: row[0])


def fit_clock(x, y):
    """Estimate a robust affine map from matched behavioral to EEG timestamps.

    Parameters
    ----------
    x, y : numpy.ndarray, shape (n_anchors,)
        Matched behavior and acquisition times in seconds.

    Returns
    -------
    slope, offset : float
        EEG seconds equal slope times behavioral seconds plus offset.
    """
    origin = float(np.median(x))
    design = np.column_stack([x - origin, np.ones(len(x))])
    keep = np.ones(len(x), dtype=bool)
    for _ in range(10):
        coeff = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
        residual = y - design @ coeff
        center = np.median(residual)
        mad = np.median(np.abs(residual - center))
        new = np.abs(residual - center) <= max(0.005, 6 * 1.4826 * mad)
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    return float(coeff[0]), float(coeff[1] - coeff[0] * origin)


def aligned_clock(marker_path, sfreq, n_samples, events):
    """Select recordings with stable behavior-to-acquisition alignment.

    Parameters
    ----------
    marker_path : str or pathlib.Path
        BrainVision marker file containing 1-based acquisition sample positions.
    sfreq : float
        Acquisition samples per second.
    n_samples : int
        Total number of EEG samples in the recording.
    events : list of tuple
        Chronological behavioral events from `read_trials`.

    Returns
    -------
    tuple of float or None
        Slope and offset (s) taking log time to EEG time. A missing map marks
        recordings excluded by the original timing and event-coverage criteria.
    """
    from neuralset.utils import match_list

    eeg_codes, eeg_times = [], []
    segments = 0
    for marker in read_ini(marker_path)["Marker Infos"].values():
        kind, label, position, size = marker.split(",")[:4]
        position, size = int(position), int(size)
        if (
            position < 1
            or position + max(1, size) - 1 > n_samples
            or "bad" in (kind + label).lower()
        ):
            return None
        if kind == "New Segment":
            segments += 1
        if kind == "Stimulus":
            eeg_codes.append(int(label.lstrip("S ")))
            eeg_times.append((position - 1) / sfreq)
    if segments != 1 or not eeg_codes or not events:
        return None
    warmup = 255 if eeg_codes[:255] == list(range(1, 256)) else 0
    i, j = match_list(eeg_codes[warmup:], [event[1] for event in events])
    if len(i) < 20 or len(j) / len(events) < 0.99:
        return None
    all_times = np.asarray([event[0] for event in events])
    x, y = all_times[j], np.asarray(eeg_times[warmup:])[i]
    if (
        not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or (np.diff(x) < 0).any()
        or (np.diff(y) < 0).any()
    ):
        return None
    slope, offset = fit_clock(x, y)
    mapped = all_times * slope + offset
    if (
        np.max(np.abs(y - (slope * x + offset))) * 1000 > 25
        or abs(slope - 1) > 0.001
        or (mapped < 0).any()
        or (mapped >= n_samples / sfreq).any()
    ):
        return None
    idx = np.arange(len(x))
    for selection in (idx % 2 == 0, idx < max(3, int(len(x) * 0.7))):
        a, b = fit_clock(x[selection], y[selection])
        residuals = np.abs(y[~selection] - (a * x[~selection] + b))
        if np.percentile(residuals, 95) * 1000 > 10 or residuals.max() * 1000 > 25:
            return None
    return slope, offset
