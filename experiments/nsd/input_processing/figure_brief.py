"""Format the two completed S14 evaluation summaries without opening their artifacts."""

import re
from math import isclose, isfinite
from pathlib import Path

_SUBJECTS = [1, 2, 5, 7]
_PERSON_IDS = tuple(map(str, _SUBJECTS))
_METRICS = ("mean_image_cosine", "mean_image_mse", "top1", "top5")
_CENTER = "centered_released_beta"
_SCALE = "train_standardized"
_PCA = "train_standardized_pca64"
_SMOOTH = "train_standardized_spatial_gaussian"
_PRIOR = "TRAIN_mean_prior"
_BASE_ARMS = (_CENTER, _SCALE, _PCA)


def _aligned(arm):
    return arm + "__aligned"


def _mismatched(arm):
    return arm + "__group_misaligned"


_BASE_PAIRS = [
    (_aligned(_SCALE), _aligned(_CENTER)),
    (_aligned(_PCA), _aligned(_SCALE)),
    *((_aligned(arm), _mismatched(arm)) for arm in _BASE_ARMS),
    *((_aligned(arm), _PRIOR) for arm in _BASE_ARMS),
]
_SPATIAL_PAIRS = [
    (_aligned(_SMOOTH), _aligned(_SCALE)),
    (_mismatched(_SMOOTH), _mismatched(_SCALE)),
    (_aligned(_SMOOTH), _mismatched(_SMOOTH)),
    (_aligned(_SMOOTH), _PRIOR),
]


def _identity(source):
    if (
        not isinstance(source, dict)
        or not isinstance(source.get("path"), str)
        or not Path(source["path"]).is_absolute()
        or type(source.get("bytes")) is not int
        or source["bytes"] <= 0
        or not isinstance(source.get("sha256"), str)
        or not re.fullmatch("[a-f0-9]{64}", source["sha256"])
    ):
        raise ValueError(
            "Each aggregate requires an absolute path, byte count and SHA256"
        )
    return {key: source[key] for key in ("path", "bytes", "sha256")}


def _metrics(row):
    if not isinstance(row, dict) or not all(
        type(row.get(key)) in (int, float) and isfinite(row[key]) for key in _METRICS
    ):
        raise ValueError("Missing or nonfinite S14 metric")
    return {key: row[key] for key in _METRICS}


def _condition_metrics(result, pairs, status):
    conditions = result.get("conditions")
    if (
        result.get("status") != status
        or result.get("subjects") != _SUBJECTS
        or result.get("images_per_person") != 1000
        or result.get("repeats_per_image") != 3
        or not isinstance(conditions, dict)
        or set(conditions) != set(_PERSON_IDS)
    ):
        raise ValueError(
            "S14 requires the completed four-participant, 1000-image evaluations"
        )
    arms = {arm for pair in pairs for arm in pair}
    rows = {}
    for person, conditions_for_person in conditions.items():
        if (
            not isinstance(conditions_for_person, dict)
            or set(conditions_for_person) != arms
        ):
            raise ValueError(f"Unexpected S14 conditions for participant {person}")
        rows[person] = {}
        for arm, condition in conditions_for_person.items():
            values = _metrics(condition)
            if (
                not -1 <= values["mean_image_cosine"] <= 1
                or values["mean_image_mse"] < 0
                or not 0 <= values["top1"] <= values["top5"] <= 1
            ):
                raise ValueError(f"Invalid condition metric units for {person}/{arm}")
            rows[person][arm] = values
    return rows


def _contrasts(result, conditions, pairs):
    effects = result.get("paired_effects")
    if not isinstance(effects, list) or len(effects) != len(pairs):
        raise ValueError("Incomplete S14 contrast list")
    comparisons = []
    for effect, (left, right) in zip(effects, pairs):
        name = f"{left} minus {right}"
        if not isinstance(effect, dict) or effect.get("comparison") != name:
            raise ValueError(f"Expected S14 comparison {name}")
        per_person = effect.get("per_person")
        if not isinstance(per_person, dict) or set(per_person) != set(_PERSON_IDS):
            raise ValueError(f"Expected four participant contrasts for {name}")
        saved = {person: _metrics(per_person[person]) for person in _PERSON_IDS}
        means = _metrics(effect.get("equal_person_mean"))
        for metric in _METRICS:
            for person, row in saved.items():
                values = conditions[person]
                difference = values[left][metric] - values[right][metric]
                if not isclose(row[metric], difference, rel_tol=1e-12, abs_tol=1e-15):
                    raise ValueError(f"Operand mismatch for {name}, {person}, {metric}")
            average = sum(row[metric] for row in saved.values()) / len(saved)
            if not isclose(means[metric], average, rel_tol=1e-12, abs_tol=1e-15):
                raise ValueError(f"Equal-participant mean mismatch for {name}, {metric}")
        # Return the original precision, not the values used to validate it.
        comparisons.append(
            dict(comparison=name, per_person=saved, equal_person_mean=means)
        )
    return comparisons


def build_figure_brief(baseline, spatial, sources):
    """Build a fresh brief from aggregate rows and identities of those exact inputs.

    Baseline and spatial sources are ordered. The recorded baseline path may predate
    workspace relocation; its byte count and hash still bind the spatial analysis.
    No recorded artifact path is opened here.
    """
    if not isinstance(sources, (list, tuple)) or len(sources) != 2:
        raise ValueError("Supply the baseline and spatial aggregate identities in order")
    sources = [_identity(source) for source in sources]
    recorded = _identity(spatial.get("baseline_evaluation"))
    if any(recorded[key] != sources[0][key] for key in ("bytes", "sha256")):
        raise ValueError("The spatial summary belongs to a different baseline")
    if not baseline.get("target_features") or baseline["target_features"] != spatial.get(
        "target_features"
    ):
        raise ValueError(
            "The evaluations must share their recorded target feature identity"
        )
    baseline_rows = _condition_metrics(
        baseline, _BASE_PAIRS, "complete_all4persons_24selectedmodels_plus4priors"
    )
    spatial_rows = _condition_metrics(
        spatial,
        _SPATIAL_PAIRS,
        "complete_all4persons_8spatialmodels_matched_to_frozen_baseline",
    )
    for person in _PERSON_IDS:
        for arm in baseline_rows[person].keys() & spatial_rows[person].keys():
            if baseline_rows[person][arm] != spatial_rows[person][arm]:
                raise ValueError(
                    f"Baseline and spatial evaluations disagree for {person}/{arm}"
                )
    comparisons = _contrasts(baseline, baseline_rows, _BASE_PAIRS)
    comparisons.extend(_contrasts(spatial, spatial_rows, _SPATIAL_PAIRS))
    return {
        "status": "figure_brief_from_completed_evaluation_aggregates",
        "question": "How do scaling, PCA64 and spatial smoothing change a fixed linear probe under matched and mismatched training pairs?",
        "sources": sources,
        "independent_unit": "participant",
        "n": len(_SUBJECTS),
        "images_per_person": 1000,
        "repeats_per_image": 3,
        "design": "Paired participant differences, first condition minus second; each participant has equal weight.",
        "metric_units": {
            "mean_image_cosine": "unitless cosine similarity",
            "mean_image_mse": "mean squared target-feature error",
            "top1": "fraction on the 1000-image gallery",
            "top5": "fraction on the 1000-image gallery",
        },
        "comparisons": comparisons,
        "uncertainty": "Descriptive across four participants; no intervals or significance tests.",
        "caption_limits": [
            "The readout predicts image features from released processed betas within participant.",
            "The test uses a known image gallery and compares specified additional transforms.",
            "Results do not quantify all upstream preprocessing loss.",
        ],
        "rendered": False,
        "new_statistics": False,
    }
