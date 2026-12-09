"""Readers and checks shared by the recording-resource analysis."""

import csv
import json
import math
from pathlib import Path


def read_json(path):
    """Read one native JSON input.

    Parameters
    ----------
    path : pathlib.Path
        UTF-8 JSON source.

    Returns
    -------
    dict
        Decoded record.
    """
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def read_protocol(config=None):
    """Read the recording-resource study scope and facility assumptions."""
    if config is None:
        config = (
            Path(__file__).resolve().parents[3]
            / "settings/configs/cross_dataset/recording_resources.json"
        )
    return read_json(Path(config))


def read_csv(path):
    """Read a native CSV table.

    Parameters
    ----------
    path : pathlib.Path
        UTF-8 CSV source with a header.

    Returns
    -------
    list of dict
        Rows with column names as keys and string-valued fields.
    """
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def finite(value, label):
    """Validate a scalar measurement.

    Parameters
    ----------
    value : int or float
        Measurement in its native units.
    label : str
        Measurement name for error reporting.

    Returns
    -------
    int or float
        The finite measurement.
    """
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Invalid numeric value for {label}: {value!r}")
    return value


def close(actual, expected, label, tolerance=1e-12):
    """Check the agreement of two scalar measurements.

    Parameters
    ----------
    actual, expected : int or float
        Values in the same units.
    label : str
        Measurement name for error reporting.
    tolerance : float
        Absolute and relative tolerances used to reconcile the values.
    """
    if not math.isclose(
        finite(actual, label),
        finite(expected, label),
        rel_tol=tolerance,
        abs_tol=tolerance,
    ):
        raise ValueError(f"Inconsistent {label}: {actual!r} versus {expected!r}")


def indexed(rows, keys, label):
    """Index records by a unique combination of fields.

    Parameters
    ----------
    rows : list of dict
        Source records.
    keys : tuple of str
        Identity columns.
    label : str
        Identity name for duplicate-key errors.

    Returns
    -------
    dict
        Source records keyed by tuples of field values.
    """
    index = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in index:
            raise ValueError(f"Duplicate {label}: {key}")
        index[key] = row
    return index


def check_scope(actual, expected, label):
    """Check that a saved experiment retains its original scope.

    Parameters
    ----------
    actual, expected
        Observed and required values for the field.
    label : str
        Field name for error reporting.
    """
    if actual != expected:
        raise ValueError(f"Unexpected {label}: {actual!r}")
