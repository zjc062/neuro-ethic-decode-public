"""Format the two completed S19 evaluation summaries without opening their artifacts."""

from math import isclose, isfinite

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


def _source_file(source):
    if not isinstance(source, dict):
        raise ValueError("Missing evaluation source file")
    path, size = source.get("path"), source.get("bytes")
    if not isinstance(path, str) or not path or type(size) is not int or size <= 0:
        raise ValueError("Each evaluation source needs a filename and byte count")
    return {"path": path, "bytes": size}


def baseline_results(baseline):
    """Record the selected penalties and outcomes of the paired baseline."""
    results = {}
    for person, conditions in baseline["conditions"].items():
        results[person] = {}
        for name, condition in conditions.items():
            metrics = _metrics(condition)
            if "alpha" in condition:
                metrics["alpha"] = condition["alpha"]
            results[person][name] = metrics
    return results


def check_baseline_controls(spatial, baseline):
    """Match the recorded target file and the scientific results copied into both runs."""
    paired_results = spatial.get("baseline_evaluation", {}).get("conditions")
    if paired_results is not None and paired_results != baseline_results(baseline):
        raise ValueError("Spatial evaluation was run against different baseline results")
    people = set(baseline["conditions"])
    if not people or people != set(spatial["conditions"]):
        raise ValueError("Baseline and spatial controls cover different participants")
    for key in ("subjects", "images_per_person", "repeats_per_image"):
        if key in baseline and key in spatial and baseline[key] != spatial[key]:
            raise ValueError(f"Baseline and spatial evaluations differ in {key}")
    a, b = (record["target_features"] for record in (baseline, spatial))
    # Historical evaluation exports wrapped the target file in an artifact record.
    a, b = a.get("artifact", a), b.get("artifact", b)
    if _source_file(a)["bytes"] != _source_file(b)["bytes"] or any(
        a[key] != b[key]
        for key in ("image_count", "feature_dimension")
        if key in a and key in b
    ):
        raise ValueError("The two evaluations refer to different target features")
    for person in people:
        for arm in (_aligned(_SCALE), _mismatched(_SCALE), _PRIOR):
            left, right = (
                record["conditions"][person][arm] for record in (baseline, spatial)
            )
            if _metrics(left) != _metrics(right) or any(
                left[key] != right[key]
                for key in ("alpha", "gallery_images", "arm", "alignment")
                if key in left and key in right
            ):
                raise ValueError(
                    f"Baseline and spatial controls disagree for {person}/{arm}"
                )


def _metrics(row):
    if not isinstance(row, dict) or not all(
        type(row.get(key)) in (int, float) and isfinite(row[key]) for key in _METRICS
    ):
        raise ValueError("Missing or nonfinite S19 metric")
    return {key: row[key] for key in _METRICS}


def _condition_metrics(result, pairs, status):
    conditions = result.get("conditions")
    subjects = result.get("subjects")
    if (
        result.get("status") != status
        or not isinstance(subjects, list)
        or not subjects
        or not isinstance(conditions, dict)
        or set(conditions) != {str(subject) for subject in subjects}
        or len(conditions) != len(subjects)
        or not all(
            type(result.get(key)) is int and result[key] > 0
            for key in ("images_per_person", "repeats_per_image")
        )
    ):
        raise ValueError(
            "S19 requires completed evaluations covering each reported participant"
        )
    arms = {arm for pair in pairs for arm in pair}
    rows = {}
    for person, conditions_for_person in conditions.items():
        if (
            not isinstance(conditions_for_person, dict)
            or set(conditions_for_person) != arms
        ):
            raise ValueError(f"Unexpected S19 conditions for participant {person}")
        rows[person] = {}
        for arm, condition in conditions_for_person.items():
            values = _metrics(condition)
            if (
                not -1 <= values["mean_image_cosine"] <= 1
                or values["mean_image_mse"] < 0
                or not 0 <= values["top1"] <= values["top5"] <= 1
                or condition.get("gallery_images", result["images_per_person"])
                != result["images_per_person"]
            ):
                raise ValueError(f"Invalid condition metric units for {person}/{arm}")
            rows[person][arm] = values
    return rows


def _contrasts(result, conditions, pairs):
    effects = result.get("paired_effects")
    if not isinstance(effects, list) or len(effects) != len(pairs):
        raise ValueError("Incomplete S19 contrast list")
    comparisons = []
    for effect, (left, right) in zip(effects, pairs):
        name = f"{left} minus {right}"
        if not isinstance(effect, dict) or effect.get("comparison") != name:
            raise ValueError(f"Expected S19 comparison {name}")
        per_person = effect.get("per_person")
        if not isinstance(per_person, dict) or set(per_person) != set(conditions):
            raise ValueError(f"Expected a contrast per participant for {name}")
        saved = {person: _metrics(per_person[person]) for person in conditions}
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
    """Build the figure brief from the paired baseline and spatial evaluations."""
    if not isinstance(sources, (list, tuple)) or len(sources) != 2:
        raise ValueError("Supply the baseline and spatial evaluation files in order")
    sources = [_source_file(source) for source in sources]
    check_baseline_controls(spatial, baseline)
    baseline_rows = _condition_metrics(
        baseline, _BASE_PAIRS, "complete_all4persons_24selectedmodels_plus4priors"
    )
    spatial_rows = _condition_metrics(
        spatial,
        _SPATIAL_PAIRS,
        "complete_all4persons_8spatialmodels_matched_to_frozen_baseline",
    )
    comparisons = _contrasts(baseline, baseline_rows, _BASE_PAIRS)
    comparisons.extend(_contrasts(spatial, spatial_rows, _SPATIAL_PAIRS))
    return {
        "status": "figure_brief_from_completed_evaluation_aggregates",
        "question": "How do scaling, PCA64 and spatial smoothing change a fixed linear probe under matched and mismatched training pairs?",
        "sources": sources,
        "independent_unit": "participant",
        "n": len(baseline_rows),
        "images_per_person": baseline["images_per_person"],
        "repeats_per_image": baseline["repeats_per_image"],
        "design": "Paired participant differences, first condition minus second; each participant has equal weight.",
        "metric_units": {
            "mean_image_cosine": "unitless cosine similarity",
            "mean_image_mse": "mean squared target-feature error",
            "top1": f"fraction on the {baseline['images_per_person']}-image gallery",
            "top5": f"fraction on the {baseline['images_per_person']}-image gallery",
        },
        "comparisons": comparisons,
        "uncertainty": "Descriptive across participants; no intervals or significance tests.",
        "caption_limits": [
            "The readout predicts image features from released processed betas within participant.",
            "The test uses a known image gallery and compares specified additional transforms.",
            "Results do not quantify all upstream preprocessing loss.",
        ],
        "rendered": False,
        "new_statistics": False,
    }
