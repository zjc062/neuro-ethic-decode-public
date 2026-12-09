"""Select the ZuCo normal-reading recording cohort and align the two device clocks."""

import gc
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.io import loadmat


def protocol_settings(filename="eye_and_eeg.json"):
    """Read a ZuCo eye/EEG protocol from the checkout's settings directory."""
    path = Path(__file__).resolve().parents[2] / "settings/configs/zuco" / filename
    return json.loads(path.read_text())


def affine_fit(x, y):
    """Estimate an ordinary least squares transform between two device clocks.

    Parameters
    ----------
    x, y : array-like
        Matched one-dimensional eye timestamps (ms) and EEG times (s).

    Returns
    -------
    slope, intercept : tuple of float
        EEG seconds per eye millisecond and the EEG time at eye time zero.
    """

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) <= 0:
        raise ValueError("At least three distinct matched clock anchors are required")
    center_x, center_y = float(x.mean()), float(y.mean())
    slope = float(np.dot(x - center_x, y - center_y) / np.dot(x - center_x, x - center_x))
    return slope, center_y - slope * center_x


def robust_affine_fit(x, y):
    """Fit the upstream RobustScaler/HuberRegressor clock relation.

    Parameters
    ----------
    x, y : array-like
        Paired eye times (ms) and EEG times (s).

    Returns
    -------
    slope, intercept : tuple of float
        Slope in seconds per millisecond and intercept in seconds.
    """
    from sklearn.linear_model import HuberRegressor
    from sklearn.preprocessing import RobustScaler

    x = np.asarray(x, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    sx, sy = RobustScaler(), RobustScaler()
    model = HuberRegressor(max_iter=1000).fit(
        sx.fit_transform(x), sy.fit_transform(y).ravel()
    )
    slope = float(model.coef_[0] * sy.scale_[0] / sx.scale_[0])
    intercept = float(
        sy.center_[0] + sy.scale_[0] * model.intercept_ - slope * sx.center_[0]
    )
    return slope, intercept


def residual_stats(values) -> dict:
    """Summarize alignment residuals in milliseconds.

    Parameters
    ----------
    values : array-like
        Time differences in seconds.

    Returns
    -------
    dict
        Count and signed/absolute timing residual summaries in milliseconds.
    """
    values = np.asarray(values, dtype=float) * 1000.0
    if len(values) == 0:
        return {"n": 0, "median_abs_ms": None, "p95_abs_ms": None, "max_abs_ms": None}
    return {
        "n": len(values),
        "mean_signed_ms": float(values.mean()),
        "median_abs_ms": float(np.median(np.abs(values))),
        "p95_abs_ms": float(np.percentile(np.abs(values), 95)),
        "max_abs_ms": float(np.max(np.abs(values))),
    }


def matched_anchors(eeg_times, eeg_codes, eye_times, eye_codes) -> tuple:
    """Match EEG and eye trigger sequences in original order.

    Parameters
    ----------
    eeg_times, eye_times : ndarray
        Times for the same trigger class on the EEG (s) and eye (ms) clocks.
    eeg_codes, eye_codes : ndarray
        Trigger codes in recording order.

    Returns
    -------
    tuple
        Matched EEG times, eye times and a string identifying the accepted alignment. One
        trailing EEG trigger may be discarded.
    """

    if np.array_equal(eeg_codes, eye_codes):
        return eeg_times, eye_times, "exact"
    if len(eeg_codes) == len(eye_codes) + 1 and np.array_equal(eeg_codes[:-1], eye_codes):
        return eeg_times[:-1], eye_times, "one_trailing_eeg_event_removed_as_upstream"
    raise ValueError(
        f"Trigger sequence mismatch: EEG {list(eeg_codes)}; eye {list(eye_codes)}"
    )


def clock_checks(eeg_times, eye_times, eeg_offset_times, eye_offset_times) -> dict:
    """Fit ordinary and robust clock maps and evaluate held-out timing anchors.

    Parameters
    ----------
    eeg_times, eye_times : ndarray
        Corresponding sentence onsets in EEG seconds and eye milliseconds.
    eeg_offset_times, eye_offset_times : ndarray
        Paired sentence offsets for evaluation only.

    Returns
    -------
    dict
        Fits, drift, residual statistics for held-out and offset anchors, and robust Huber
        fit parameters.
    """
    if len(eye_times) < 10:
        raise ValueError("Too few onset pairs for independent clock checks")
    slope, intercept = affine_fit(eye_times, eeg_times)
    heldout = np.arange(len(eye_times)) % 5 == 0
    cv_slope, cv_intercept = affine_fit(eye_times[~heldout], eeg_times[~heldout])
    tail_start = max(3, int(len(eye_times) * 0.8))
    tail_slope, tail_intercept = affine_fit(
        eye_times[:tail_start], eeg_times[:tail_start]
    )
    robust_slope, robust_intercept = robust_affine_fit(eye_times, eeg_times)
    rcv_slope, rcv_intercept = robust_affine_fit(eye_times[~heldout], eeg_times[~heldout])
    rtail_slope, rtail_intercept = robust_affine_fit(
        eye_times[:tail_start], eeg_times[:tail_start]
    )
    return {
        "slope_eeg_seconds_per_eye_millisecond": slope,
        "offset_eeg_seconds_at_eye_zero": intercept,
        "drift_ppm_relative_to_0_001_seconds_per_millisecond": (slope / 0.001 - 1.0)
        * 1e6,
        "in_sample_onsets": residual_stats(eeg_times - (slope * eye_times + intercept)),
        "heldout_every_fifth_onset": residual_stats(
            eeg_times[heldout] - (cv_slope * eye_times[heldout] + cv_intercept)
        ),
        "heldout_last_twenty_percent_onsets": residual_stats(
            eeg_times[tail_start:]
            - (tail_slope * eye_times[tail_start:] + tail_intercept)
        ),
        "offsets_not_used_for_clock_fit": residual_stats(
            eeg_offset_times - (slope * eye_offset_times + intercept)
        ),
        "upstream_equivalent_robust_huber": {
            "slope_eeg_seconds_per_eye_millisecond": robust_slope,
            "offset_eeg_seconds_at_eye_zero": robust_intercept,
            "heldout_every_fifth_onset": residual_stats(
                eeg_times[heldout] - (rcv_slope * eye_times[heldout] + rcv_intercept)
            ),
            "heldout_last_twenty_percent_onsets": residual_stats(
                eeg_times[tail_start:]
                - (rtail_slope * eye_times[tail_start:] + rtail_intercept)
            ),
            "offsets_not_used_for_clock_fit": residual_stats(
                eeg_offset_times - (robust_slope * eye_offset_times + robust_intercept)
            ),
        },
        "holdout_scope": "Disjoint timing anchors within the same recording; not independent recordings or independent ground truth.",
    }


def extract_eeg_metadata(path: Path) -> dict:
    """Read continuous EEG sample counts and numeric trial triggers from a MATLAB recording.

    Parameters
    ----------
    path : Path
        Original EEG .mat file containing EEG metadata and events.

    Returns
    -------
    dict
        Recording dimensions, sampling rate in Hz and a latency/code array in native
        MATLAB coordinates.
    """
    eeg = loadmat(path, variable_names=["EEG"], simplify_cells=True)["EEG"]
    data = eeg.pop("data", None)
    shape = list(data.shape) if hasattr(data, "shape") else None
    del data
    events = eeg["event"]
    events = [events] if isinstance(events, dict) else list(events)
    numeric_events, other_event_count = [], 0
    for event in events:
        try:
            numeric_code = float(str(event["type"]).strip())
            if not numeric_code.is_integer():
                raise ValueError("nonintegral event code")
            code = int(numeric_code)
            latency = float(event["latency"])
        except (ValueError, TypeError):
            other_event_count += 1
            continue
        numeric_events.append((latency, code))
    dimensions = {
        key: float(eeg[key])
        for key in ("srate", "pnts", "nbchan", "trials", "xmin", "xmax")
        if key in eeg
    }
    del eeg
    gc.collect()
    return {
        **dimensions,
        "data_shape": shape,
        "numeric_events": np.asarray(numeric_events, dtype=float),
        "nonnumeric_event_count": other_event_count,
    }


def _recording_clock(eeg_path, eye_path, screening):
    """Select recordings that meet the original clock, sample and gaze quality criteria.

    Parameters
    ----------
    eeg_path, eye_path : Path
        Paired EEG and eye MAT files from one run.
    screening : dict
        Bounds on clock errors, drift, missing samples and gaze validity.

    Returns
    -------
    dict or None
        Robust clock slope and offset for use in trial alignment, or None for excluded
        recordings.
    """
    eeg = extract_eeg_metadata(eeg_path)
    eye = loadmat(
        eye_path,
        variable_names=["event", "data", "colheader"],
        simplify_cells=True,
    )
    eeg_events = eeg.pop("numeric_events")
    eye_events = np.asarray(eye["event"], dtype=float)
    # MATLAB latencies are one-based; upstream divides directly by sfreq.
    # Correcting that convention changes the intercept by one EEG sample only.
    eeg_times = (eeg_events[:, 0] - 1.0) / eeg["srate"]
    eeg_codes, eye_codes = eeg_events[:, 1].astype(int), eye_events[:, 1].astype(int)
    mask_eeg, mask_eye = np.isin(eeg_codes, [10, 12]), np.isin(eye_codes, [10, 12])
    e_on, t_on, _ = matched_anchors(
        eeg_times[mask_eeg],
        eeg_codes[mask_eeg],
        eye_events[mask_eye, 0],
        eye_codes[mask_eye],
    )
    mask_eeg, mask_eye = np.isin(eeg_codes, [11, 13]), np.isin(eye_codes, [11, 13])
    e_off, t_off, _ = matched_anchors(
        eeg_times[mask_eeg],
        eeg_codes[mask_eeg],
        eye_events[mask_eye, 0],
        eye_codes[mask_eye],
    )
    clock = clock_checks(e_on, t_on, e_off, t_off)
    robust = clock["upstream_equivalent_robust_huber"]
    for fit in (clock, robust):
        for holdout in (
            "heldout_every_fifth_onset",
            "heldout_last_twenty_percent_onsets",
        ):
            residual = fit[holdout]
            if (
                residual["p95_abs_ms"] > screening["max_p95_clock_error_ms"]
                or residual["max_abs_ms"] > screening["max_clock_error_ms"]
            ):
                return None
        if (
            fit["offsets_not_used_for_clock_fit"]["p95_abs_ms"]
            > screening["max_p95_clock_error_ms"]
        ):
            return None
    if clock["in_sample_onsets"]["max_abs_ms"] > screening["max_clock_error_ms"]:
        return None
    if (
        abs(clock["drift_ppm_relative_to_0_001_seconds_per_millisecond"])
        > screening["max_clock_drift_ppm"]
    ):
        return None

    samples = np.asarray(eye["data"], dtype=float)
    columns = list(np.atleast_1d(eye["colheader"]))
    timestamps = samples[:, columns.index("TIME")]
    if len(timestamps) < 2 or not np.isfinite(timestamps).all():
        return None
    delta = np.diff(timestamps)
    if (delta <= 0).any() or np.mean(
        delta > screening["sample_gap_multiple"] * np.median(delta)
    ) > screening["max_gap_fraction"]:
        return None
    gaze = samples[:, [i for i, col in enumerate(columns) if "GAZE" in col]]
    valid = np.isfinite(gaze).all(axis=1) & (gaze != -32768).all(axis=1)
    for i, col in enumerate(columns):
        if "AREA" in col or "PUPIL" in col:
            valid &= samples[:, i] > 0
    if valid.mean() < screening["min_valid_gaze_fraction"]:
        return None
    end = (eeg["pnts"] - 1) / eeg["srate"]
    if any(((times < 0) | (times > end)).any() for times in (e_on, e_off)):
        return None
    if eeg.get("trials") != 1 or eeg["data_shape"] != [
        int(eeg["nbchan"]),
        int(eeg["pnts"]),
    ]:
        return None
    return {
        key: robust[key]
        for key in (
            "slope_eeg_seconds_per_eye_millisecond",
            "offset_eeg_seconds_at_eye_zero",
        )
    }


def recording_rows(dataset, recording_table, expected_recordings=None, screening=None):
    """Select the normal-reading cohort and return recording paths and fitted clocks.

    Parameters
    ----------
    dataset : path-like
        ZuCo root containing task2-NR/Rawdata and task2-NR/Matlabfiles.
    recording_table : path-like
        Reusable JSON table of relative data paths and clock maps. Created from the raw
        pairs when absent.
    expected_recordings : int
        Expected number of retained recordings.
    screening : dict or None
        Participant exclusions and quality thresholds. Omit to use a pre-screened table
        as supplied, or to screen raw recordings using the published settings.

    Returns
    -------
    list of dict
        Subject and run identifiers, paths joined to dataset, and the Huber clock slope
        (s/ms) and intercept (s).
    """
    defaults = protocol_settings()
    if expected_recordings is None:
        expected_recordings = defaults["expected_recordings"]
    root, table = Path(dataset), Path(recording_table)
    if not table.is_file():
        if screening is None:
            screening = defaults["screening"]
        raw = root / "task2-NR" / "Rawdata"
        if not raw.is_dir():
            raise FileNotFoundError(raw)
        rows = []
        for eeg in sorted(raw.rglob("*_EEG.mat")):
            subject, run, _ = eeg.stem.split("_")
            if subject in screening["excluded_participants"]:
                continue
            eye_run = run.replace("SNR", "SR")
            eye = raw / subject / f"{subject}_{eye_run}_ET.mat"
            if not eye.is_file() or not eye.stat().st_size:
                continue
            try:
                clock = _recording_clock(eeg, eye, screening)
            except ValueError as exc:
                print(f"Excluded {subject}/{run}: {exc}")
                continue
            if clock is not None:
                rows.append(
                    {
                        "subject": subject,
                        "run": run,
                        "task": "task2-NR",
                        "eeg_file": str(eeg.relative_to(root)),
                        "eye_file": str(eye.relative_to(root)),
                        "clock": clock,
                    }
                )
        if len(rows) != expected_recordings:
            raise ValueError(
                f"Expected {expected_recordings} eligible recordings, found {len(rows)}"
            )
        table.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=table.parent, delete=False) as stream:
            json.dump({"screening": screening, "recordings": rows}, stream, indent=2)
            stream.write("\n")
        Path(stream.name).replace(table)
    else:
        saved = json.loads(table.read_text())
        # Archived tables contain just the rows from the original screening.
        if isinstance(saved, list):
            table_settings = protocol_settings("archived_eye_and_eeg.json")["screening"]
            rows = saved
        else:
            table_settings, rows = saved["screening"], saved["recordings"]
        if screening is not None and screening != table_settings:
            raise ValueError(
                f"Recording screening differs from {table}. Set a new recording_table path."
            )
    if len(rows) != expected_recordings:
        raise ValueError(
            f"Expected {expected_recordings} eligible recordings, found {len(rows)}"
        )
    return [
        dict(row, eeg_file=root / row["eeg_file"], eye_file=root / row["eye_file"])
        for row in rows
    ]
