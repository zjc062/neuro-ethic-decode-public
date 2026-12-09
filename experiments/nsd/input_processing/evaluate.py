"""Evaluate the frozen NSD feature probes against all 1,000 shared images."""

import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import data, linear, spatial_linear
from .fit import ALIGNMENTS, SPATIAL, folder, frozen, identity


def metrics(predictions, support, features, ids, tie_tolerance):
    """Exact gallery plus an independent NumPy primary-metric replay."""
    import numpy as np

    report, means = linear.grouped_metrics(predictions, support, features, ids)
    similarities = (means / means.norm(dim=1, keepdim=True)) @ features.T
    diagonal = similarities.diagonal()
    ranks = 1 + (similarities > diagonal[:, None] + tie_tolerance).sum(1)
    ranks = ranks + 0.5 * (
        (similarities - diagonal[:, None]).abs().le(tie_tolerance).sum(1) - 1
    )
    report.update(
        per_image_midrank=ranks.cpu().tolist(),
        top1=float((ranks <= 1).double().mean()),
        top5=float((ranks <= 5).double().mean()),
        gallery_images=len(ids),
    )
    # Reconstruct averages from physical-row IDs independently of the torch gather.
    pred = predictions.cpu().numpy()
    target = features.cpu().numpy()
    positions = {i: [] for i in ids}
    for j, image_id in enumerate(support["row_image_ids"]):
        positions[image_id].append(j)
    grouped = np.stack([np.mean(pred[positions[i]], axis=0) for i in ids])
    mse = np.mean((grouped - target) ** 2, axis=1)
    cosine = np.sum(
        grouped / np.linalg.norm(grouped, axis=1, keepdims=True) * target, axis=1
    )
    if not np.allclose(
        mse, report["per_image_mse"], atol=1e-12, rtol=1e-12
    ) or not np.allclose(cosine, report["per_image_cosine"], atol=1e-12, rtol=1e-12):
        raise RuntimeError("Independent saved-prediction primary metric replay failed")
    report["independent_numpy_primary_replay"] = "passed"
    return report


def _effects(conditions, pairs):
    effects = []
    for left, right in pairs:
        differences = {
            person: {
                m: rows[left][m] - rows[right][m]
                for m in ("mean_image_cosine", "mean_image_mse", "top1", "top5")
            }
            for person, rows in conditions.items()
        }
        effects.append(
            {
                "comparison": f"{left} minus {right}",
                "per_person": differences,
                "equal_person_mean": {
                    m: sum(row[m] for row in differences.values()) / len(differences)
                    for m in ("mean_image_cosine", "mean_image_mse", "top1", "top5")
                },
            }
        )
    return effects


def check_evaluated_fits(report, fits):
    """Compare an evaluation's reported selections with the current frozen fits."""
    if {str(s) for s in report["subjects"]} != set(fits) or set(
        report["conditions"]
    ) != set(fits):
        raise ValueError("Evaluation and frozen fits cover different participants")
    # Native archives refer to a separate cohort freeze file. Their scores still
    # record the participant, processing arm, alignment and selected penalty.
    receipts = report["freeze"]
    if "path" not in receipts and set(receipts) != set(fits):
        raise ValueError("Evaluation is missing a participant's fit record")
    for person, fit in fits.items():
        models = fit["selected_models"]
        if person in receipts:
            receipt = receipts[person]
            if (
                receipt["subject"] != fit["subject"]
                or receipt["spatial"] != fit["spatial"]
            ):
                raise ValueError(
                    "Evaluation belongs to another participant or processing arm"
                )
            if "selected_models" in receipt and receipt["selected_models"] != models:
                raise ValueError("Evaluation refers to a different DEV selection")
        for arm, heads in models.items():
            for alignment, head in heads.items():
                row = report["conditions"][person][f"{arm}__{alignment}"]
                if (row["arm"], row["alignment"], row["alpha"]) != (
                    arm,
                    alignment,
                    head["alpha"],
                ):
                    raise ValueError("Evaluation and selected fit use different settings")
                if (
                    not math.isfinite(row["mean_image_mse"])
                    or row["mean_image_mse"] < 0
                    or not -1 <= row["mean_image_cosine"] <= 1
                    or not 0 <= row["top1"] <= row["top5"] <= 1
                ):
                    raise ValueError("Invalid saved evaluation metrics")


def _evaluate(c, spatial, test_target_file):
    # Freeze the DEV selections for the full cohort before opening any TEST array.
    freeze = {str(s): frozen(c, s, spatial) for s in c["subjects"]}
    root = Path(c["spatial_output" if spatial else "output"])
    destination = root / "evaluation"
    baseline_path = Path(c["output"]) / "evaluation/complete.json"
    if destination.exists():
        raise FileExistsError(f"Evaluation already exists at {destination}")
    if spatial:
        baseline = json.loads(baseline_path.read_text())
        baseline_fits = {str(s): frozen(c, s) for s in c["subjects"]}
        check_evaluated_fits(baseline, baseline_fits)
        for name, fit in freeze.items():
            if (
                "baseline_models" in fit
                and fit["baseline_models"] != baseline_fits[name]["selected_models"]
            ):
                raise ValueError("Spatial fits refer to a different baseline")
        target_path = baseline_path.parent / "test_targets.pt"
        test_target_file = target_path
    supports = data.test_supports(c)
    torch.set_num_threads(c["fit_threads"])
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        out = Path(tmp) / "evaluation"
        out.mkdir()
        ids, features = data.test_targets(
            c, test_target_file, output=out / "test_targets.pt"
        )
        if not spatial and test_target_file is not None:
            import shutil

            shutil.copyfile(test_target_file, out / "test_targets.pt")
        source = target_path if spatial else out / "test_targets.pt"
        target_id = identity(source)
        target_id.update(image_count=len(ids), feature_dimension=features.shape[1])
        target_id["path"] = str((baseline_path.parent / "test_targets.pt").resolve())
        conditions = {}
        for subject in c["subjects"]:
            name = str(subject)
            path = folder(c, subject, spatial) / "selected.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            train_dev = data.subject_supports(c, subject)
            if state["supports"] != train_dev or state["subject"] != subject:
                raise ValueError(
                    "Selected model differs from this participant's fitted split"
                )
            support = supports[name]
            x = data.load_beta_rows(c, subject, support["row_ids"])
            rows = {}
            expected_arms = [SPATIAL] if spatial else list(linear.ARMS)
            if list(state["models"]) != expected_arms:
                raise ValueError("Missing or unexpected fitted processing arm")
            for arm, heads in state["models"].items():
                if set(heads) != set(ALIGNMENTS):
                    raise ValueError("Both alignment conditions are required")
                transformed = linear.transform(
                    x,
                    state["transform"],
                    linear.ARMS[1] if spatial else arm,
                    state["basis"],
                )
                if spatial:
                    transformed = spatial_linear.mix_rows(transformed, state["mixing"])
                for alignment, model in heads.items():
                    slug = f"{arm}__{alignment}"
                    file = out / f"subj{subject:02d}_{slug}.pt"
                    predicted = transformed @ model["weights"] + state["intercept"]
                    torch.save(
                        {"predictions": predicted, "image_ids": ids, "support": support},
                        file,
                    )
                    saved = torch.load(file, weights_only=True, map_location="cpu")
                    replay = transformed @ model["weights"] + state["intercept"]
                    if not torch.allclose(
                        saved["predictions"], replay, rtol=1e-12, atol=1e-12
                    ):
                        raise ValueError("Selected-model prediction replay failed")
                    result = metrics(
                        saved["predictions"],
                        support,
                        features,
                        ids,
                        c["gallery_tie_tolerance"],
                    )
                    result.update(
                        arm=arm,
                        alignment=alignment,
                        alpha=model["alpha"],
                        model_prediction_replay="passed",
                    )
                    (out / f"subj{subject:02d}_{slug}.json").write_text(
                        json.dumps(result, allow_nan=False)
                    )
                    rows[slug] = {
                        k: v
                        for k, v in result.items()
                        if not k.startswith("per_image") and k != "image_ids"
                    }
            if spatial:
                for slug in (
                    "train_standardized__aligned",
                    "train_standardized__group_misaligned",
                    "TRAIN_mean_prior",
                ):
                    rows[slug] = {
                        key: value
                        for key, value in baseline["conditions"][name][slug].items()
                        if key != "predictions"
                    }
            else:
                prior = metrics(
                    state["intercept"].expand(support["rows"], -1),
                    support,
                    features,
                    ids,
                    c["gallery_tie_tolerance"],
                )
                rows["TRAIN_mean_prior"] = {
                    k: v
                    for k, v in prior.items()
                    if not k.startswith("per_image") and k != "image_ids"
                }
            conditions[name] = rows
        from .figure_brief import _BASE_PAIRS, _SPATIAL_PAIRS, baseline_results

        n_subjects = len(c["subjects"])
        selected_count = n_subjects * len(expected_arms) * len(ALIGNMENTS)
        result = dict(
            status=(
                f"complete_all{n_subjects}persons_{selected_count}spatialmodels_matched_to_frozen_baseline"
                if spatial
                else f"complete_all{n_subjects}persons_{selected_count}selectedmodels_plus{n_subjects}priors"
            ),
            subjects=c["subjects"],
            images_per_person=len(ids),
            repeats_per_image=c["trials_per_image"],
            freeze=freeze,
            conditions=conditions,
            target_features=target_id,
            paired_effects=_effects(
                conditions, _SPATIAL_PAIRS if spatial else _BASE_PAIRS
            ),
        )
        if spatial:
            result["baseline_evaluation"] = {
                **identity(baseline_path),
                "conditions": baseline_results(baseline),
            }
        (out / "complete.json").write_text(
            json.dumps(result, allow_nan=False, indent=2) + "\n"
        )
        os.rename(out, destination)
    return destination / "complete.json"


def evaluate(config_path, test_target_file=None):
    """Score all frozen baseline probes on the shared test gallery.

    Parameters
    ----------
    config_path : path-like
        Study settings used to fit the six selected heads per person.
    test_target_file : path-like, optional
        Recovered immutable target bundle. Otherwise encode the test pixels on CPU.

    Returns
    -------
    pathlib.Path
        Completed four-participant baseline evaluation JSON.
    """
    return _evaluate(data.load_config(config_path), False, test_target_file)


def evaluate_spatial(config_path):
    """Score the spatial probes with the frozen baseline gallery and controls.

    Parameters
    ----------
    config_path : path-like
        Settings for the four spatial fits and corresponding baseline evaluation.

    Returns
    -------
    pathlib.Path
        Completed spatial evaluation JSON with matched participant-level effects.
    """
    return _evaluate(data.load_config(config_path), True, None)
