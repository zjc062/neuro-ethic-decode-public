"""Participant-matched and four-person summaries of released MindEye2 outputs."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .session_budget import CONDITIONS, DATA_RELEASE, SUBJECTS, image_ids

SUMMARY_METRICS = ("pixel_correlation", "ssim", "clip_cosine")
CONTRASTS = {
    "refinement_40_sessions": ("forty_sessions_refined", "forty_sessions_unrefined"),
    "calibration_refined": ("forty_sessions_refined", "one_session_refined"),
}


def _read_scores(out, subject, expected_ids):
    keyed = {}
    for condition in CONDITIONS:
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


def summarize(subject: int, data_dir: str, scores_dir: str, output_dir: str):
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
    out = Path(scores_dir) / f"subj{subject:02d}"
    public = Path(output_dir) / f"subj{subject:02d}"
    expected_ids = set(image_ids(data_dir).tolist())
    keyed = _read_scores(out, subject, expected_ids)
    image_sets = {c: {i for condition, i in keyed if condition == c} for c in CONDITIONS}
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
        for condition in CONDITIONS
    }
    contrasts = {}
    for name, (lhs, rhs) in CONTRASTS.items():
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
    summary = {
        "subject": subject,
        "status": "completed" if complete else "partial",
        "release_revision": DATA_RELEASE,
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
            _plot_comparison(figure, subject, by_condition)
            figure.replace(public / figure.name)
        else:
            (public / figure.name).unlink(missing_ok=True)
        for name in ("image_metrics.csv", "summary.json"):
            (staged / name).replace(public / name)
    return summary


def _plot_comparison(path, subject, by_condition):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    labels = ["1 session\nrefined", "40 sessions\nunrefined", "40 sessions\nrefined"]
    for ax, metric in zip(axes, SUMMARY_METRICS):
        ax.bar(
            labels,
            [by_condition[c][metric] for c in CONDITIONS],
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


def summarize_cohort(output_dir: str):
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
    out = Path(output_dir)
    common_ids = None
    effects, condition_rows = [], []
    for subject in SUBJECTS:
        summary = json.loads((out / f"subj{subject:02d}/summary.json").read_text())
        if (
            summary["subject"] != subject
            or summary["release_revision"] != DATA_RELEASE
            or summary["status"] != "completed"
            or summary["condition_mean_common_images"] != 1000
        ):
            raise ValueError(f"Subject {subject} is not fully scored")
        with (out / f"subj{subject:02d}/image_metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        keyed = {(r["condition"], int(r["nsd_image_id"])): r for r in rows}
        if len(rows) != 3000 or len(keyed) != 3000:
            raise ValueError("Expected 3 x 1000 unique condition/image records")
        for condition in CONDITIONS:
            image_set = {image_id for key, image_id in keyed if key == condition}
            if common_ids is None:
                common_ids = image_set
            if len(image_set) != 1000 or image_set != common_ids:
                raise ValueError(
                    f"Expected the same 1000 image IDs in every participant/condition: {subject}"
                )
        for condition, means in summary["condition_means"].items():
            condition_rows.append(
                {"subject": subject, "condition": condition, "n_images": 1000, **means}
            )
        for name, (lhs, rhs) in CONTRASTS.items():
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
        "release_revision": DATA_RELEASE,
        "subjects": list(SUBJECTS),
        "images_shared_across_people": 1000,
        "conditions_per_person": 3,
        "scored_outputs": 12000,
        "condition_means": condition_rows,
        "paired_effects": effects,
        "uncertainty": "No population confidence interval or p-value: only four people, with the same 1000 images repeated across people and conditions.",
        "interpretation": "Pixel correlation, SSIM and CLIP measure different similarities. Differences do not establish supported detail or hallucination rates. Human annotation is pending.",
        "causal_limits": "Refinement-package and calibration-package contrasts; not isolated causal effects of generative priors, pretraining, or training duration alone.",
        "provenance_limits": "Shared reference order follows release code and sorted NSD IDs; original-COCO pixel join was not performed.",
    }
    (out / "four_subject_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
    for row, contrast in enumerate(CONTRASTS):
        selected = [r for r in effects if r["contrast"] == contrast]
        for ax, metric in zip(axes[row], SUMMARY_METRICS):
            mean_deltas = [r[f"{metric}_mean_delta"] for r in selected]
            ax.axhline(0, color="#888", lw=0.8)
            ax.scatter(
                range(4),
                mean_deltas,
                c=["#246a87", "#ac6828", "#5b7e36", "#855b91"],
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
            ax.set_xticks(range(4), ["S01", "S02", "S05", "S07"])
            ax.set_title(metric.replace("_", " "))
            ax.margins(y=0.35)
        axes[row, 0].set_ylabel(
            (
                "40 sessions: refined \u2212 unrefined"
                if row == 0
                else "Refined: 40 \u2212 1 sessions"
            )
            + "\nmean within-image difference"
        )
    fig.suptitle(
        "MindEye2 released outputs: paired effects in four people\n1,000 shared images/person; similarity, not factuality; no population inference"
    )
    fig.tight_layout()
    try:
        fig.savefig(out / "four_subject_paired_effects.png", dpi=180)
    finally:
        plt.close(fig)
    return report
