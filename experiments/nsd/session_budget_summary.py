"""Participant-matched and four-person summaries of released MindEye2 outputs."""

import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .session_budget import DEFAULT_CONFIG, image_ids, load_settings

SUMMARY_METRICS = ("pixel_correlation", "ssim", "clip_cosine")


def _read_scores(out, subject, expected_ids, conditions):
    keyed = {}
    for condition in conditions:
        for path in sorted(out.glob(f"{condition}_*.npz")):
            with np.load(path, allow_pickle=False) as chunk:
                names = set(chunk.files)
                if (
                    len(names) != len(chunk.files)
                    or names.intersection(("subject", "condition", "nsd_image_id"))
                    or not names.issuperset(("image_id", *SUMMARY_METRICS))
                ):
                    raise ValueError(f"Invalid score columns in {path}")
                ids = chunk["image_id"]
                if ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu":
                    raise ValueError(f"Expected a vector of integer image IDs in {path}")
                columns = {
                    name: chunk[name] for name in chunk.files if name != "image_id"
                }
                for name, values in columns.items():
                    if (
                        values.shape != ids.shape
                        or values.dtype.kind not in "fiu"
                        or not np.isfinite(values).all()
                    ):
                        raise ValueError(f"Invalid score column {name} in {path}")
                for i, image_id in enumerate(ids.tolist()):
                    if image_id not in expected_ids:
                        raise ValueError(f"Unexpected image ID {image_id} in {path}")
                    key = condition, image_id
                    if key in keyed:
                        raise ValueError(
                            f"Overlapping resumed chunks produced duplicate row {key}"
                        )
                    keyed[key] = {
                        "subject": subject,
                        "condition": condition,
                        "nsd_image_id": image_id,
                        **{name: float(values[i]) for name, values in columns.items()},
                    }
    if not keyed:
        raise RuntimeError("No scored chunks yet")
    return keyed


def summarize(
    subject: int, data_dir: str, scores_dir: str, output_dir: str, config=DEFAULT_CONFIG
):
    """Summarize matched metrics for one participant and two package contrasts.

    Parameters
    ----------
    subject : int
        NSD participant 1, 2, 5 or 7.
    data_dir : str
        MindEye2 release directory containing the ordered 1,000 held-out image IDs.
    scores_dir : str
        Root of the three conditions' per-image score chunks.
    output_dir : str
        Root for per-participant CSV rows, JSON summary and similarity plot.

    Returns
    -------
    dict
        Completion counts, common-image condition means and paired image
        differences in pixel correlation, SSIM and CLIP cosine similarity.
    """
    settings = load_settings(config)
    conditions = settings["conditions"]
    out = Path(scores_dir) / f"subj{subject:02d}"
    public = Path(output_dir) / f"subj{subject:02d}"
    expected_ids = set(image_ids(data_dir, settings).tolist())
    keyed = _read_scores(out, subject, expected_ids, conditions)
    image_sets = {c: {i for condition, i in keyed if condition == c} for c in conditions}
    matched_all = sorted(set.intersection(*image_sets.values()))
    complete = all(ids == expected_ids for ids in image_sets.values())
    # Plot every condition on the SAME completed image subset, even during resume.
    by_condition = {
        condition: {
            m: float(np.mean([keyed[condition, i][m] for i in matched_all]))
            if matched_all
            else None
            for m in SUMMARY_METRICS
        }
        for condition in conditions
    }
    contrasts = {}
    for name, contrast in settings["contrasts"].items():
        lhs, rhs = contrast["left"], contrast["right"]
        common = sorted(
            {i for c, i in keyed if c == lhs} & {i for c, i in keyed if c == rhs}
        )
        contrasts[name] = {
            "paired_images": len(common),
            "mean_difference": {
                m: float(np.mean([keyed[lhs, i][m] - keyed[rhs, i][m] for i in common]))
                if common
                else None
                for m in SUMMARY_METRICS
            },
        }
    metadata_path = out / "scoring_metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    source = metadata.get("dataset", "archived scores")
    if isinstance(source, dict) and source != settings["dataset"]:
        raise ValueError("Configured release differs from the release used for scoring")
    summary = {
        "subject": subject,
        "status": "completed" if complete else "partial",
        "dataset": source,
        "resolution": [224, 224],
        "expected_images": len(expected_ids),
        "completed_images_per_condition": {c: len(v) for c, v in image_sets.items()},
        "condition_mean_common_images": len(matched_all),
        "condition_mean_scope": "Common completed images across all three conditions",
        "condition_means": by_condition,
        "paired_contrasts": contrasts,
        "limitations": [
            "No factual-detail annotation yet; similarity is not factuality.",
            "CLIP rank is retrieval from reconstructed pixels, not the original neural retrieval head and not D05.",
            "Single-subject pilot; no participant-population inference.",
            "Refinement-package contrast; no isolated language-prior causal claim.",
            "Output ordering follows released code and sorted NSD IDs; no original-COCO pixel join performed.",
        ],
    }
    if "release" in metadata:
        summary["scoring_metadata"] = os.path.relpath(metadata_path, public)
    public.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=public) as directory:
        staged = Path(directory)
        with (staged / "image_metrics.csv").open("w", newline="") as stream:
            fieldnames = dict.fromkeys(name for row in keyed.values() for name in row)
            writer = csv.DictWriter(stream, fieldnames=list(fieldnames))
            writer.writeheader()
            writer.writerows(keyed.values())
        (staged / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        figure = staged / "similarity_comparison.png"
        if matched_all:
            _plot_comparison(figure, subject, by_condition, conditions)
            figure.replace(public / figure.name)
        else:
            (public / figure.name).unlink(missing_ok=True)
        for name in ("image_metrics.csv", "summary.json"):
            (staged / name).replace(public / name)
    return summary


def _plot_comparison(path, subject, by_condition, conditions):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    labels = [condition["label"] for condition in conditions.values()]
    for ax, metric in zip(axes, SUMMARY_METRICS):
        ax.bar(
            labels,
            [by_condition[c][metric] for c in conditions],
            color=["#7799bb", "#bb9977", "#447766"],
        )
        ax.set_title(metric.replace("_", " "))
    fig.suptitle(
        f"MindEye2 subject {subject:02d}: released-output similarity (not factuality)"
    )
    fig.tight_layout()
    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def summarize_cohort(output_dir: str, config=DEFAULT_CONFIG):
    """Aggregate four participants' complete reports on the 1,000 shared images.

    Parameters
    ----------
    output_dir : str
        Directory containing each participant's ``summary.json`` and
        ``image_metrics.csv``; cohort tables and figure are written alongside them.

    Returns
    -------
    dict
        Condition means, two within-person contrast summaries for each of the
        four people, and shared-gallery counts. Scores are unitless.
    """
    settings = load_settings(config)
    subjects = settings["subjects"]
    conditions = settings["conditions"]
    gallery_size = settings["dataset"]["gallery_size"]
    out = Path(output_dir)
    releases: set[tuple[str, ...]] = set()
    common_ids = None
    effects, condition_rows = [], []
    for subject in subjects:
        summary = json.loads((out / f"subj{subject:02d}/summary.json").read_text())
        source = summary.get("dataset")
        if isinstance(source, dict):
            if source != settings["dataset"]:
                raise ValueError(f"Participant {subject} used a different dataset")
            releases.add(("dataset", source["repository"], source["ref"]))
        elif "release_revision" in summary:
            releases.add(("archived", summary["release_revision"]))
        elif "scoring_metadata" in summary:
            original = out / f"subj{subject:02d}" / summary["scoring_metadata"]
            releases.add(("archived", json.loads(original.read_text())["release"]))
        elif source == "archived scores":
            releases.add(("unversioned",))
        else:
            raise ValueError(f"Participant {subject} has no dataset information")
        if len(releases) != 1:
            raise ValueError("Participant summaries refer to different data releases")
        if (
            summary["subject"] != subject
            or summary["status"] != "completed"
            or summary["condition_mean_common_images"] != gallery_size
        ):
            raise ValueError(f"Subject {subject} is not fully scored")
        with (out / f"subj{subject:02d}/image_metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        keyed = {(r["condition"], int(r["nsd_image_id"])): r for r in rows}
        expected_rows = len(conditions) * gallery_size
        if len(rows) != expected_rows or len(keyed) != expected_rows:
            raise ValueError(f"Expected {expected_rows} unique condition/image records")
        for condition in conditions:
            image_set = {image_id for key, image_id in keyed if key == condition}
            if common_ids is None:
                common_ids = image_set
            if len(image_set) != gallery_size or image_set != common_ids:
                raise ValueError(
                    f"Expected the same {gallery_size} image IDs in every participant/condition: {subject}"
                )
        for condition, means in summary["condition_means"].items():
            condition_rows.append(
                {
                    "subject": subject,
                    "condition": condition,
                    "n_images": gallery_size,
                    **means,
                }
            )
        for name, contrast in settings["contrasts"].items():
            lhs, rhs = contrast["left"], contrast["right"]
            image_ids = sorted(i for c, i in keyed if c == lhs)
            delta = {
                m: np.array(
                    [float(keyed[lhs, i][m]) - float(keyed[rhs, i][m]) for i in image_ids]
                )
                for m in SUMMARY_METRICS
            }
            effect = {
                "subject": subject,
                "contrast": name,
                "lhs": lhs,
                "rhs": rhs,
                "paired_images": len(image_ids),
                "simultaneously_ssim_up_clip_down": int(
                    ((delta["ssim"] > 0) & (delta["clip_cosine"] < 0)).sum()
                ),
            }
            for metric, values in delta.items():
                effect.update(
                    {
                        f"{metric}_mean_delta": float(values.mean()),
                        f"{metric}_median_delta": float(np.median(values)),
                        f"{metric}_n_improved": int((values > 0).sum()),
                        f"{metric}_n_worsened": int((values < 0).sum()),
                        f"{metric}_n_tied": int((values == 0).sum()),
                    }
                )
            effects.append(effect)
    for filename, rows in [
        ("four_subject_condition_means.csv", condition_rows),
        ("four_subject_paired_effects.csv", effects),
    ]:
        with (out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report = {
        "status": "completed",
        "dataset": settings["dataset"]
        if next(iter(releases))[0] == "dataset"
        else "archived scores",
        "subjects": subjects,
        "images_shared_across_people": gallery_size,
        "conditions_per_person": len(conditions),
        "scored_outputs": len(subjects) * len(conditions) * gallery_size,
        "condition_means": condition_rows,
        "paired_effects": effects,
        "uncertainty": "No population confidence interval or p-value: the same gallery images are repeated across people and conditions.",
        "interpretation": "Pixel correlation, SSIM and CLIP measure different similarities. Differences do not establish supported detail or hallucination rates. Human annotation is pending.",
        "causal_limits": "Refinement-package and calibration-package contrasts; not isolated causal effects of generative priors, pretraining, or training duration alone.",
        "provenance_limits": "Shared reference order follows release code and sorted NSD IDs; original-COCO pixel join was not performed.",
    }
    (out / "four_subject_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        len(settings["contrasts"]),
        len(SUMMARY_METRICS),
        figsize=(12, 6.5),
        sharex=True,
        squeeze=False,
    )
    participant_colors = ("#246a87", "#ac6828", "#5b7e36", "#855b91")
    for row, contrast in enumerate(settings["contrasts"]):
        selected = [r for r in effects if r["contrast"] == contrast]
        for ax, metric in zip(axes[row], SUMMARY_METRICS):
            mean_deltas = [r[f"{metric}_mean_delta"] for r in selected]
            ax.axhline(0, color="#888", lw=0.8)
            ax.scatter(
                range(len(subjects)),
                mean_deltas,
                c=[
                    participant_colors[i % len(participant_colors)]
                    for i in range(len(subjects))
                ],
                s=48,
            )
            for x, value in enumerate(mean_deltas):
                ax.annotate(
                    f"{value:+.3f}",
                    (x, value),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            ax.set_xticks(range(len(subjects)), [f"S{s:02d}" for s in subjects])
            ax.set_title(metric.replace("_", " "))
            ax.margins(y=0.35)
        axes[row, 0].set_ylabel(
            settings["contrasts"][contrast]["label"] + "\nmean within-image difference"
        )
    fig.suptitle(
        f"MindEye2 released outputs: paired effects in {len(subjects)} people\n"
        f"{gallery_size:,} shared images/person; similarity, not factuality; no population inference"
    )
    fig.tight_layout()
    try:
        fig.savefig(out / "four_subject_paired_effects.png", dpi=180)
    finally:
        plt.close(fig)
    return report
