"""Reconcile saved encoding metrics against held-out target support and export tables."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from ...artifact_paths import renamed_keyword
from . import DEFAULT_CONFIG, load_settings
from .fit import ARMS, MISSINGNESS_POLICY
from .ridge import nested_story_budgets, restore_response_columns


def weight_shape(path):
    """Read the (delayed predictors, response voxels) weight shape from an NPZ header."""
    import numpy as np

    with zipfile.ZipFile(path) as archive, archive.open("weights.npy") as stream:
        version = np.lib.format.read_magic(stream)
        reader = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }[version]
        shape, _, dtype = reader(stream)
    if dtype.hasobject:
        raise ValueError("Object weight array is not allowed.")
    return shape


def target_support(dataset, subject, story, *, skip_tr=None):
    """Check target availability, without predicting or computing a new score."""
    import h5py
    import numpy as np

    if skip_tr is None:
        skip_tr = max(load_settings()["ridge"]["response_delays_tr"])
    row = dataset.stories[story]
    path = row.responses[subject]
    with h5py.File(path, "r") as stream:
        if stream["data"].shape != (row.response_rows, row.response_columns[subject]):
            raise ValueError(
                "Evaluation response shape differs from the released alignment"
            )
        raw = np.asarray(stream["data"][skip_tr:], dtype=np.float64)
    all_nan = np.isnan(raw).all(axis=0)
    partial = np.isnan(raw).any(axis=0) & ~all_nan
    restored = restore_response_columns(raw)
    # Availability is target-defined; never threshold a model's performance.
    # Exact variability avoids copying the scorer's floating-point mean/sum
    # implementation and recognizes every finite constant, including nonzero.
    valid = np.any(restored != restored[:1], axis=0)
    return valid, dict(
        subject=subject,
        story=story,
        original_columns=raw.shape[1],
        used_rows=len(raw),
        all_nan_story_columns=np.flatnonzero(all_nan).tolist(),
        replaced_nan_values=int(np.isnan(raw).sum()),
        partial_nan_columns=int(partial.sum()),
        infinite_values=int(np.isinf(raw).sum()),
        finite_constant_columns=np.flatnonzero(~all_nan & ~valid).tolist(),
        undefined_test_r2_columns=int((~valid).sum()),
        defined_test_r2_columns=int(valid.sum()),
    )


@renamed_keyword("manifest", "story_inputs")
def analyze(result_path, data_root, output, story_inputs="", config=DEFAULT_CONFIG):
    """Check full voxel coverage and write participant-paired encoding scores.

    Parameters
    ----------
    result_path : str or Path
        Completed fit result JSON. Its relative block directory (the same
        directory for an original fit) must contain all voxel-wise NPZ files.
    data_root : str or Path
        Root of the local Tang release. Held-out response HDF5 files define
        the common support for both arms.
    output : str or Path
        Destination for summary.json, validation.json, paired_outcomes.csv and
        secondary_correlations.csv.
    story_inputs : str or Path, optional
        Story input JSON with recording paths, timing and split assignments. An empty
        string uses the released session metadata.

    Returns
    -------
    dict
        Reconciliation of all model cells and participant-by-budget outcomes.
        R² uses each held-out story's own variance. Pearson correlation is
        averaged over voxels with defined correlation within each model arm.
    """
    import numpy as np

    from .inputs import load_story_inputs

    result_path = Path(result_path)
    result = json.loads(result_path.read_text())
    settings = load_settings(config)
    ridge = settings["ridge"]
    features = settings["features"]
    delays = ridge["response_delays_tr"]
    unrecorded_settings = []
    for key in ("acquisition", "ridge", "features"):
        if key not in result:
            # Earlier fits stored budgets and output dimensions but not the full recipe.
            unrecorded_settings.append(key)
        elif result[key] != settings[key]:
            raise ValueError(f"Saved {key} differ from the requested settings")
    dataset = load_story_inputs(
        data_root, story_inputs_path=story_inputs or None, settings=settings
    )
    subjects, test, arms = list(dataset.subjects), list(dataset.test_stories), ARMS
    plans = nested_story_budgets(
        dataset.training_order,
        {story: row.recording_seconds for story, row in dataset.stories.items()},
        ridge["training_duration_fractions"],
    )
    expected_cells = len(subjects) * len(plans) * len(arms)
    if (result["status"], result["mode"], result["completed_final_fits"]) != (
        "complete",
        "fit",
        expected_cells,
    ):
        raise ValueError("A completed fit with all configured encoding cells is required")
    if (
        subjects != settings["participants"]
        or test != settings["held_out_stories"]
        or result["independent_people"] != len(subjects)
    ):
        raise ValueError(
            "Story inputs disagree with configured participants or held-out stories"
        )
    if result["budgets"] != plans or result["test_stories"] != test:
        raise ValueError("Fit and local dataset disagree on budgets or held-out stories")
    if len(result["paired_story_metrics"]) != len(subjects) * len(test) * len(
        plans
    ) or len(result["budget_summaries"]) != len(plans):
        raise ValueError("Incomplete paired results")
    if result["response_missingness_policy"] != MISSINGNESS_POLICY:
        raise ValueError("Unexpected response missingness policy")
    targets, target_records = {}, []
    for subject in subjects:
        for story in test:
            mask, record = target_support(dataset, subject, story, skip_tr=max(delays))
            targets[(subject, story)] = mask
            target_records.append(record)
    directory = result_path.parent / result.get("block_directory", ".")
    cells = {}
    checked_files = []
    for plan in result["budgets"]:
        for subject in subjects:
            nvox = dataset.stories[plan["stories"][0]].response_columns[subject]
            for arm in arms:
                cell = f"{subject}-budget{plan['fraction']:g}-{arm}"
                candidates = list(directory.glob(f"{cell}-voxels*.npz"))
                blocks = []
                for path in candidates:
                    first, last = map(int, path.stem.rsplit("-voxels", 1)[1].split("-"))
                    blocks.append((first, last, path))
                cursor = 0
                r2_parts, correlation_parts = [], []
                for first, last, path in sorted(blocks):
                    if first != cursor or not first < last <= nvox:
                        raise ValueError(
                            f"Missing/overlapping/out-of-range voxel support: {cell}"
                        )
                    with np.load(path, allow_pickle=False) as block:
                        r2 = block["r2"]
                        correlations = block["correlation"]
                        if (
                            r2.shape != (len(test), last - first)
                            or correlations.shape != r2.shape
                        ):
                            raise ValueError(f"Wrong metric dimensions: {path}")
                        if np.isinf(r2).any() or np.isinf(correlations).any():
                            raise ValueError("Infinite saved metrics.")
                        penalties = block["selected_alphas"]
                        if (
                            penalties.shape != (last - first,)
                            or not np.isin(penalties, ridge["penalties"]).all()
                        ):
                            raise ValueError(
                                "Saved regularization differs from the frozen grid."
                            )
                    width = features["mel_bands"] + 1
                    if arm == arms[1]:
                        width += features["contextual_dimensions"]
                    columns = len(delays) * width
                    if weight_shape(path) != (columns, last - first):
                        raise ValueError(
                            "Saved model dimensions disagree with the fixed feature recipe."
                        )
                    r2_parts.append(r2)
                    correlation_parts.append(correlations)
                    checked_files.append(dict(file=path.name, first=first, last=last))
                    cursor = last
                if cursor != nvox:
                    raise ValueError(
                        f"Incomplete released voxel coverage: {cell} ({cursor}/{nvox})"
                    )
                cells[(subject, plan["fraction"], arm)] = dict(
                    r2=np.concatenate(r2_parts, axis=1),
                    correlation=np.concatenate(correlation_parts, axis=1),
                    all_voxels=nvox,
                )
    if len(cells) != expected_cells or len(checked_files) != result["blocks_complete"]:
        raise ValueError("Checkpoint count does not match the completed model cells.")
    paired_rows, secondary = [], []
    for plan in result["budgets"]:
        for subject in subjects:
            baseline = cells[(subject, plan["fraction"], arms[0])]
            joint = cells[(subject, plan["fraction"], arms[1])]
            if not np.array_equal(np.isfinite(baseline["r2"]), np.isfinite(joint["r2"])):
                raise ValueError(
                    "The paired arms do not have the same valid target support."
                )
            for index, story in enumerate(test):
                valid = np.isfinite(baseline["r2"][index])
                if not np.array_equal(valid, targets[(subject, story)]):
                    raise ValueError(
                        "Saved R2 support differs from the exact target-defined mask."
                    )
                if not valid.any():
                    raise ValueError(
                        "No target-defined R2 support for a planned participant/story."
                    )
                means = {
                    arm: float(
                        np.mean(
                            cells[(subject, plan["fraction"], arm)]["r2"][index, valid]
                        )
                    )
                    for arm in arms
                }
                delta = means[arms[1]] - means[arms[0]]
                matching = [
                    row
                    for row in result["paired_story_metrics"]
                    if (row["subject"], row["fraction"], row["story"])
                    == (subject, plan["fraction"], story)
                ]
                if len(matching) != 1:
                    raise ValueError("Missing or duplicated paired outcome.")
                saved = matching[0]
                if saved["valid_voxels"] != int(valid.sum()):
                    raise ValueError(
                        "Valid voxel denominator differs from saved metrics."
                    )
                for arm in arms:
                    if not np.isclose(
                        means[arm], saved["means"][arm], rtol=0, atol=1e-11
                    ):
                        raise ValueError(
                            "Absolute saved mean does not reconcile with voxel metrics."
                        )
                    corr = cells[(subject, plan["fraction"], arm)]["correlation"][index]
                    mask = np.isfinite(corr)
                    secondary.append(
                        dict(
                            subject=subject,
                            fraction=plan["fraction"],
                            story=story,
                            arm=arm,
                            mean_voxelwise_correlation=float(corr[mask].mean())
                            if mask.any()
                            else None,
                            defined_correlation_voxels=int(mask.sum()),
                            all_released_voxels=baseline["all_voxels"],
                        )
                    )
                if not np.isclose(
                    delta, saved["joint_minus_baseline"], rtol=0, atol=1e-11
                ):
                    raise ValueError("Paired difference does not reconcile.")
                paired_rows.append(
                    dict(
                        subject=subject,
                        budget_fraction=plan["fraction"],
                        realized_fraction=plan["realized_fraction"],
                        training_stories=len(plan["stories"]),
                        recording_seconds=plan["recording_seconds"],
                        recording_minutes=plan["recording_seconds"] / 60,
                        evaluation_story=story,
                        baseline_mean_r2=means[arms[0]],
                        joint_mean_r2=means[arms[1]],
                        joint_minus_baseline=delta,
                        valid_voxels=int(valid.sum()),
                        all_released_voxels=baseline["all_voxels"],
                        undefined_test_r2_voxels=int((~valid).sum()),
                    )
                )
    for plan in result["budgets"]:
        values = [
            r["joint_minus_baseline"]
            for r in paired_rows
            if r["budget_fraction"] == plan["fraction"]
        ]
        saved = [
            r for r in result["budget_summaries"] if r["fraction"] == plan["fraction"]
        ]
        if len(saved) != 1 or not np.isclose(
            np.mean(values), saved[0]["equal_participant_mean_delta"], rtol=0, atol=1e-11
        ):
            raise ValueError("Equal-participant summary does not reconcile.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(
        result, secondary_correlations=secondary, held_out_target_support=target_records
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    for filename, rows in [
        ("paired_outcomes.csv", paired_rows),
        ("secondary_correlations.csv", secondary),
    ]:
        with (output / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    validation = dict(
        status="passed",
        model_cells=len(cells),
        paired_outcomes=len(paired_rows),
        checkpoints=len(checked_files),
        settings_not_recorded_by_fit=unrecorded_settings,
        common_valid_support=True,
        full_released_voxel_coverage=True,
        checkpoints_verified=checked_files,
    )
    (output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    return validation
