"""Evaluate the frozen NSD feature probes against all 1,000 shared images."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..full import linear, spatial_linear
from . import data
from .fit import ALIGNMENTS, SPATIAL, _check_file, folder, frozen, identity


def metrics(predictions, support, features, ids):
    """Exact gallery plus an independent NumPy primary-metric replay."""
    import numpy as np

    report, means = linear.grouped_metrics(predictions, support, features, ids)
    similarities = (means / means.norm(dim=1, keepdim=True)) @ features.T
    diagonal = similarities.diagonal()
    ranks = 1 + (similarities > diagonal[:, None] + 1e-7).sum(1)
    ranks = ranks + 0.5 * ((similarities - diagonal[:, None]).abs().le(1e-7).sum(1) - 1)
    report.update(
        per_image_midrank=ranks.cpu().tolist(),
        top1=float((ranks <= 1).double().mean()),
        top5=float((ranks <= 5).double().mean()),
        gallery_images=1000,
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
                    m: sum(row[m] for row in differences.values()) / 4
                    for m in differences["1"]
                },
            }
        )
    return effects


def _evaluate(c, spatial, test_target_file):
    # Verify the full cohort's selected-model identities before opening any TEST array.
    freeze = {str(s): frozen(c, s, spatial) for s in c["subjects"]}
    root = Path(c["spatial_output" if spatial else "output"])
    destination = root / "evaluation"
    baseline_path = Path(c["output"]) / "evaluation/complete.json"
    if destination.exists():
        raise FileExistsError(f"Evaluation already exists at {destination}")
    if spatial:
        baseline = json.loads(baseline_path.read_text())
        for s in c["subjects"]:
            if (
                freeze[str(s)]["baseline_selected_sha256"]
                != baseline["freeze"][str(s)]["selected_sha256"]
            ):
                raise ValueError("Spatial fits refer to a different baseline")
        target_path = baseline_path.parent / "test_targets.pt"
        _check_file(target_path, baseline["target_features"]["sha256"])
        test_target_file = target_path
    supports = data.test_supports(c)
    torch.set_num_threads(2)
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
        target_id["path"] = str((baseline_path.parent / "test_targets.pt").resolve())
        conditions = {}
        for subject in c["subjects"]:
            name = str(subject)
            path = folder(c, subject, spatial) / "selected.pt"
            _check_file(path, freeze[name]["selected_sha256"])
            state = torch.load(path, weights_only=True, map_location="cpu")
            train_dev = data.subject_supports(c, subject)
            if state["supports"] != train_dev or state["subject"] != subject:
                raise ValueError(
                    "Selected model differs from this participant's fitted split"
                )
            spec = c["beta_files"][name]
            _check_file(spec["path"], spec["sha256"])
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
                    result = metrics(saved["predictions"], support, features, ids)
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
                    rows[slug] = baseline["conditions"][name][slug]
            else:
                prior = metrics(
                    state["intercept"].expand(support["rows"], -1), support, features, ids
                )
                rows["TRAIN_mean_prior"] = {
                    k: v
                    for k, v in prior.items()
                    if not k.startswith("per_image") and k != "image_ids"
                }
            conditions[name] = rows
        from ..full.figure_brief import _BASE_PAIRS, _SPATIAL_PAIRS

        result = dict(
            status=(
                "complete_all4persons_8spatialmodels_matched_to_frozen_baseline"
                if spatial
                else "complete_all4persons_24selectedmodels_plus4priors"
            ),
            subjects=c["subjects"],
            images_per_person=1000,
            repeats_per_image=3,
            freeze=freeze,
            conditions=conditions,
            target_features=target_id,
            paired_effects=_effects(
                conditions, _SPATIAL_PAIRS if spatial else _BASE_PAIRS
            ),
        )
        if spatial:
            result["baseline_evaluation"] = identity(baseline_path)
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
