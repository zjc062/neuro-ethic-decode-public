"""Format already-computed evaluation summaries; no arrays, fits or new statistics."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .figure_brief import build_figure_brief

PEOPLE = [1, 2, 5, 7]
ARMS = [
    ("centered_released_beta", "Released beta + TRAIN centering"),
    ("train_standardized", "TRAIN standardization"),
    ("train_standardized_pca64", "TRAIN standardization + PCA64"),
    (
        "train_standardized_spatial_gaussian",
        "TRAIN standardization + fixed spatial Gaussian",
    ),
]


def identity(path, payload):
    return dict(
        path=str(path),
        bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def report(baseline, spatial, output_dir):
    """Write the S14 figure brief and report from two completed, matched evaluations.

    Parameters
    ----------
    baseline : path-like
        Baseline evaluation JSON for all four subjects and 24 selected models.
    spatial : path-like
        Paired spatial evaluation JSON with the corresponding baseline content digest.
    output_dir : path-like
        Directory for the report, provenance and structured figure brief.

    Returns
    -------
    pathlib.Path
        Path of the formatted report.
    """
    base_path, space_path = Path(baseline).resolve(), Path(spatial).resolve()
    output_dir = Path(output_dir)
    baseline_bytes, spatial_bytes = base_path.read_bytes(), space_path.read_bytes()
    baseline, spatial = json.loads(baseline_bytes), json.loads(spatial_bytes)
    sources = [identity(base_path, baseline_bytes), identity(space_path, spatial_bytes)]
    brief = build_figure_brief(baseline, spatial, sources)
    lines = [
        "Full fMRI processing contrasts: completed evaluation",
        "",
        "Four participants (S1, S2, S5, S7); 1,000 shared TEST images per participant, "
        "three repetitions per image. All 24 baseline and 8 spatial selected models were "
        "frozen before their respective TEST evaluation. No participant or condition is omitted.",
        "",
        "This is a matched B32/512 linear feature probe on released processed betas, "
        "with fixed image-disjoint TRAIN/DEV identities and DEV-only alpha selection. "
        "It is separate from native MindEye generative retraining.",
        "",
        "Values below are copied from completed allocated evaluations; this formatter "
        "does not recompute metrics or add statistical tests.",
        "",
        "| Participant | Processing | Aligned cosine | Misaligned cosine | Aligned top-1 | Misaligned top-1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for person in PEOPLE:
        for arm, label in ARMS:
            result = spatial if arm == ARMS[-1][0] else baseline
            conditions = result["conditions"][str(person)]
            a, m = conditions[arm + "__aligned"], conditions[arm + "__group_misaligned"]
            assert a.get("model_prediction_replay") == "passed"
            assert m.get("model_prediction_replay") == "passed"
            lines.append(
                f"| S{person} | {label} | {a['mean_image_cosine']:.6f} | "
                f"{m['mean_image_cosine']:.6f} | {a['top1']:.6f} | {m['top1']:.6f} |"
            )
    lines += [
        "",
        "Cosine and top-1 are unitless; top-1 is a fraction on the complete "
        "1,000-image candidate gallery. Repetition-averaged predictions define each image query.",
        "",
        "| Participant | TRAIN-mean prior cosine | TRAIN-mean prior top-1 |",
        "|---|---:|---:|",
    ]
    for person in PEOPLE:
        prior = baseline["conditions"][str(person)]["TRAIN_mean_prior"]
        lines.append(
            f"| S{person} | {prior['mean_image_cosine']:.6f} | {prior['top1']:.6f} |"
        )
    effects = baseline["paired_effects"] + spatial["paired_effects"]
    lines += [
        "",
        "The following differences and equal-participant means were computed "
        "inside the allocated evaluations. Positive cosine/top-1 differences favor "
        "the first condition; negative MSE differences favor it.",
        "",
        "| Comparison (first minus second) | Mean cosine difference | Mean MSE difference | Mean top-1 difference |",
        "|---|---:|---:|---:|",
    ]
    for effect in effects:
        values = effect["equal_person_mean"]
        lines.append(
            f"| {effect['comparison']} | {values['mean_image_cosine']:.6f} | "
            f"{values['mean_image_mse']:.8f} | {values['top1']:.6f} |"
        )
    lines += [
        "",
        "Independent unit: participant, n=4. These are descriptive comparisons; "
        "no confidence intervals, significance or equivalence claims are supplied.",
        "",
        "Interpretation limits:",
        "",
        "- Scaling changes the learning problem and regularization; invertible scaling is not an information-loss estimate.",
        "- PCA64 and the prespecified mask-normalized Gaussian (FWHM 2 native voxel steps) are specific additional transforms. They do not measure all upstream preprocessing losses.",
        "- All 55,723 spatial columns were checked against fixed 16-row TRAIN signatures and native coordinates. This is not a check of all 30,000 beta rows; original producer normalization fit scope remains unknown.",
        "- The shared TEST set was examined in earlier studies. This evaluation is exploratory, within calibrated participants and a known 1,000-image gallery.",
        "- Aligned versus group-misaligned and TRAIN-mean controls distinguish these specified explanations; they do not yield additive neural/prior/noise fractions.",
        "",
        f"Baseline evaluation: [{base_path.name}]({base_path})",
        "",
        f"Spatial evaluation: [{space_path.name}]({space_path})",
        "",
    ]
    provenance = dict(
        status="formatted_complete_evaluations_no_new_statistics",
        sources=sources,
        formatter=identity(Path(__file__), Path(__file__).read_bytes()),
        independent_unit="participant",
        independent_unit_count=4,
        uncertainty="Descriptive only; no intervals or new statistical tests",
        arrays_read=False,
        scientific_fits=False,
        paired_effects=effects,
    )
    outputs = {output_dir / "final_report.md": "\n".join(lines)}
    for name, document in (
        ("final_report.provenance.json", provenance),
        ("figure_brief.json", brief),
    ):
        outputs[output_dir / name] = (
            json.dumps(document, indent=2, allow_nan=False) + "\n"
        )
    missing = {}
    for path, text in outputs.items():
        if not path.exists():
            missing[path] = text
        elif path.read_text(encoding="utf-8") != text:
            raise RuntimeError(
                f"Existing evidence differs at {path}. Select a new --output-dir."
            )
    if missing:
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as temporary:
            for path, text in missing.items():
                staged = Path(temporary) / path.name
                staged.write_text(text, encoding="utf-8")
                try:
                    os.link(staged, path)
                except FileExistsError:
                    if path.read_text(encoding="utf-8") != text:
                        raise RuntimeError(f"Conflicting concurrent output at {path}")
    return output_dir / "final_report.md"
