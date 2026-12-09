"""EditBench scoring with saved THINGS-EEG2 projections and paired crossed uncertainty."""

import csv
from pathlib import Path

import numpy as np

from .edited_images_gallery import (
    DEFAULT_CONFIG,
    gallery_images_path,
    read_json,
    require_scored_queries,
    write_json,
)


def summarize(rows):
    """Average comparisons within concept, then weight concepts equally.

    Parameters
    ----------
    rows : list of dict
        One participant's query/edit comparisons. Each records the edit type,
        concept ID, cosine margin and whether the margin was strictly positive.

    Returns
    -------
    dict
        Overall and edit-type-specific macro accuracies, margins and concept means.
    """
    output = {}
    for kind in ["overall"] + sorted({r["edit_type"] for r in rows}):
        selected = (
            rows if kind == "overall" else [r for r in rows if r["edit_type"] == kind]
        )
        concepts = sorted({r["concept_id"] for r in selected})
        by_concept = []
        for concept in concepts:
            values = [r for r in selected if r["concept_id"] == concept]
            by_concept.append(
                dict(
                    concept_id=concept,
                    comparisons=len(values),
                    accuracy=float(np.mean([r["original_preferred"] for r in values])),
                    margin=float(np.mean([r["margin"] for r in values])),
                )
            )
        output[kind] = dict(
            concepts=len(concepts),
            comparisons=len(selected),
            concept_macro_accuracy=float(np.mean([r["accuracy"] for r in by_concept])),
            concept_macro_margin=float(np.mean([r["margin"] for r in by_concept])),
            per_concept=by_concept,
        )
    return output


def score(
    subject,
    model,
    query_source,
    gallery,
    output,
    repeat_values=None,
    decoder_label=None,
    config=DEFAULT_CONFIG,
):
    """Score one participant's saved EEG predictions against matched edits.

    Parameters
    ----------
    subject : int
        One-based THINGS-EEG2 participant identifier.
    model : str
        Model subdirectory below the participant directory.
    query_source : path-like
        Root containing saved test query metadata and normalized predictions
        of shape ``(n_queries, 512)`` for each repeat count and control condition.
    gallery : path-like
        Directory containing the indexed original/edit image projections and
        the privileged true-category text projections.
    output : path-like
        Root for participant-level results.
    repeat_values : sequence of int
        Number of EEG repetitions per query, either 1 or 4.
    decoder_label : str, optional
        Decoder description for the report.

    Returns
    -------
    pathlib.Path
        Participant summary. The sibling CSVs contain paired comparisons and
        source-to-edit cosine distances. Tied comparisons count as incorrect.
    """
    require_scored_queries(query_source, model)
    settings = read_json(config)
    if repeat_values is None:
        repeat_values = settings["repeat_values"]
    run = Path(query_source) / f"sub-{subject:02d}" / model
    gallery = Path(gallery)
    destination = Path(output) / f"sub-{subject:02d}" / model
    destination.mkdir(parents=True, exist_ok=True)
    images = read_json(gallery_images_path(gallery))
    edits = read_json(gallery / "edits.json")
    embeddings = np.load(gallery / "features.npy", mmap_mode="r", allow_pickle=False)
    image_index = {r["image_key"]: r["row"] for r in images}
    with np.load(
        gallery / "privileged_category_oracle.npz", allow_pickle=False
    ) as package:
        oracle = {
            str(c): v.copy() for c, v in zip(package["concept_id"], package["features"])
        }
    all_results = {}
    all_rows = []
    for repeats in repeat_values:
        queries = read_json(run / f"test_R{repeats}_queries.json")
        by_image = {}
        for i, query in enumerate(queries):
            by_image.setdefault(query["image_key"], []).append(i)
        expected_sources = {
            "test_images/" + e["source_image_path"].removeprefix("data/images/")
            for e in edits
        }
        if set(by_image) != expected_sources:
            raise ValueError(
                "Original-image/EEG query identities do not match the released edit gallery"
            )
        variants = {}
        for name in ("aligned", "pairing_control", "no_eeg_prior"):
            with np.load(
                run / f"test_R{repeats}_{name}.npz",
                allow_pickle=False,
            ) as package:
                variants[name] = package["query_embeddings"]
            if variants[name].shape != (len(queries), embeddings.shape[1]):
                raise ValueError(
                    f"{name} predictions do not match query rows and image dimensions"
                )
        variants["privileged_category_oracle"] = np.stack(
            [oracle[q["concept"][:5]] for q in queries]
        )
        summaries = {}
        for variant, vectors in variants.items():
            rows = []
            for edit in edits:
                source = edit["source_image_path"]
                key = "test_images/" + source.removeprefix("data/images/")
                original_vector = embeddings[image_index[source]]
                edit_vector = embeddings[image_index[edit["edited_image_path"]]]
                for index in by_image[key]:
                    margin = float(vectors[index] @ (original_vector - edit_vector))
                    row = dict(
                        subject=subject,
                        model=model,
                        repeats=repeats,
                        variant=variant,
                        query_id=queries[index]["query_id"],
                        concept_id=edit["concept_id"],
                        record_id=edit["record_id"],
                        edit_type=edit["edit_type"],
                        original_preferred=int(margin > 0),
                        margin=margin,
                    )
                    rows.append(row)
            summaries[variant] = summarize(rows)
            all_rows.extend(rows)
        all_results[str(repeats)] = summaries
    # Encoder geometry is only a representation diagnostic. Original-image
    # self-retrieval would be tautological, so do not label it decoding accuracy.
    geometry = []
    for edit in edits:
        a = embeddings[image_index[edit["source_image_path"]]]
        b = embeddings[image_index[edit["edited_image_path"]]]
        geometry.append(
            dict(
                concept_id=edit["concept_id"],
                record_id=edit["record_id"],
                edit_type=edit["edit_type"],
                cosine_distance=float(1 - a @ b),
            )
        )
    for name, rows in [("comparisons.csv", all_rows), ("encoder_geometry.csv", geometry)]:
        with (destination / name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(
        subject=subject,
        model=model,
        status="completed",
        decoder=decoder_label or f"Our fitted {model} EEG-to-CLIP decoder",
        query_source=str(query_source),
        output=str(output),
        scoring="Original preferred iff cosine(original)-cosine(edit)>0; ties incorrect",
        aggregation="Average repetitions/edits within each concept; average concepts equally",
        conditions=all_results,
        limitations=[
            "Our fitted decoder, not authors published performance.",
            "Privileged category oracle uses the correct category: not a deployable or EEG-derived baseline.",
            "Edit discrimination is not semantic answer-absence or calibrated rejection.",
            "Edited-image realism and target-encoder preferences may affect margins.",
            "Concepts/repeats/edits are not independent participants.",
        ],
    )
    write_json(destination / "summary.json", summary)
    return destination / "summary.json"


def crossed_summary(matrix, seed=None, repetitions=None):
    """Bootstrap participant and shared-concept means after aggregating edits.

    Parameters
    ----------
    matrix : ndarray
        Array of shape ``(n_participants, n_concepts, 2)``. The last axis
        contains original-over-edit accuracy and mean cosine margin.
    seed : int
        Random seed for reproducible shared concept draws.
    repetitions : int
        Number of bootstrap replicates. Each crossed replicate resamples
        participants and uses the same resampled concepts across participants.

    Returns
    -------
    dict
        Point estimates and percentile intervals for the crossed,
        participant-only and concept-only resampling schemes.
    """
    if matrix.ndim != 3 or matrix.shape[-1] != 2 or not np.isfinite(matrix).all():
        raise ValueError(
            "Expected finite participant x shared-concept x (accuracy, margin) matrix"
        )
    if seed is None or repetitions is None:
        defaults = read_json(DEFAULT_CONFIG)["bootstrap"]
        seed = defaults["seed"] if seed is None else seed
        repetitions = defaults["repetitions"] if repetitions is None else repetitions
    n_subjects, n_concepts, _ = matrix.shape
    rng = np.random.default_rng(seed)
    crossed, participant, concept = [], [], []
    for _ in range(repetitions):
        subject_draw = rng.integers(n_subjects, size=n_subjects)
        concept_draw = rng.integers(n_concepts, size=n_concepts)
        crossed.append(matrix[subject_draw][:, concept_draw].mean(axis=(0, 1)))
        participant.append(matrix[subject_draw].mean(axis=(0, 1)))
        concept.append(matrix[:, concept_draw].mean(axis=(0, 1)))
    fields = ["accuracy", "margin"]
    return dict(
        participants=n_subjects,
        shared_concepts=n_concepts,
        mean={key: float(value) for key, value in zip(fields, matrix.mean(axis=(0, 1)))},
        crossed_participant_concept_bootstrap_95ci={
            key: np.quantile(np.asarray(crossed)[:, i], [0.025, 0.975]).tolist()
            for i, key in enumerate(fields)
        },
        participant_only_bootstrap_95ci={
            key: np.quantile(np.asarray(participant)[:, i], [0.025, 0.975]).tolist()
            for i, key in enumerate(fields)
        },
        shared_concept_only_bootstrap_95ci={
            key: np.quantile(np.asarray(concept)[:, i], [0.025, 0.975]).tolist()
            for i, key in enumerate(fields)
        },
    )


def concept_matrix(reports, repeats, variant, kind):
    """Align participant summaries on the same set of concept IDs.

    Parameters
    ----------
    reports : list of dict
        Completed participant reports in the desired participant order.
    repeats : int
        EEG repetitions per query.
    variant : str
        Aligned EEG, pairing control, no-EEG prior or privileged category oracle.
    kind : str
        Edit type or ``overall``.

    Returns
    -------
    matrix : ndarray
        Participant by shared concept by metric (accuracy, cosine margin).
    concepts : list of str
        Sorted concept IDs for aligning paired contrasts.
    """
    maps = [
        {
            row["concept_id"]: row
            for row in report["conditions"][str(repeats)][variant][kind]["per_concept"]
        }
        for report in reports
    ]
    concepts = sorted(maps[0])
    if not concepts or any(set(mapping) != set(concepts) for mapping in maps):
        raise ValueError(f"Nonmatching shared concepts for {repeats}/{variant}/{kind}")
    return np.asarray(
        [
            [
                [mapping[concept]["accuracy"], mapping[concept]["margin"]]
                for concept in concepts
            ]
            for mapping in maps
        ],
        dtype=float,
    ), concepts


def cohort_summary(
    model,
    query_source,
    gallery,
    output,
    repeat_values=None,
    decoder_label=None,
    config=DEFAULT_CONFIG,
):
    """Estimate crossed participant and concept uncertainty for the ten-person cohort.

    Parameters
    ----------
    model : str
        Directory name of the scored decoder.
    query_source : path-like
        Query root recorded in each participant's report.
    gallery : path-like
        Directory holding the dataset and target-encoder metadata.
    output : path-like
        Root holding the ten participant summaries.
    repeat_values : sequence of int
        Scored repeat counts, either 1 or 4.
    decoder_label : str, optional
        Decoder description for the cohort report.

    Returns
    -------
    pathlib.Path
        Cohort summary with condition means, paired contrasts and bootstrap
        intervals. A companion figure displays the participant-level effects.
    """
    require_scored_queries(query_source, model)
    settings = read_json(config)
    if repeat_values is None:
        repeat_values = settings["repeat_values"]
    destination = Path(output)
    gallery = Path(gallery)
    subjects = settings["participants"]
    if not subjects or len(subjects) != len(set(subjects)):
        raise ValueError("Specify a nonempty list of distinct participants")
    bootstrap = settings["bootstrap"]
    reports = [
        read_json(destination / f"sub-{subject:02d}" / model / "summary.json")
        for subject in subjects
    ]
    if any(
        report["status"] != "completed"
        or report["subject"] != subject
        or report["model"] != model
        or report.get("query_source", str(query_source)) != str(query_source)
        for subject, report in zip(subjects, reports)
    ):
        raise ValueError(
            "All configured participants require completed summaries for the selected model and query source"
        )
    variants = [
        "aligned",
        "pairing_control",
        "no_eeg_prior",
        "privileged_category_oracle",
    ]
    kinds = ["overall"] + sorted(
        set(reports[0]["conditions"][str(repeat_values[0])]["aligned"]) - {"overall"}
    )
    conditions, contrasts, matrices = {}, {}, {}
    for repeats in repeat_values:
        conditions[str(repeats)] = {}
        contrasts[str(repeats)] = {}
        for variant in variants:
            conditions[str(repeats)][variant] = {}
            for kind in kinds:
                matrix, concepts = concept_matrix(reports, repeats, variant, kind)
                matrices[repeats, variant, kind] = (matrix, concepts)
                conditions[str(repeats)][variant][kind] = crossed_summary(
                    matrix, **bootstrap
                )
        for control in variants[1:]:
            contrasts[str(repeats)][f"aligned_minus_{control}"] = {}
            for kind in kinds:
                aligned, concepts = matrices[repeats, "aligned", kind]
                other, other_concepts = matrices[repeats, control, kind]
                if concepts != other_concepts:
                    raise ValueError("Contrast concepts differ")
                contrasts[str(repeats)][f"aligned_minus_{control}"][kind] = (
                    crossed_summary(aligned - other, **bootstrap)
                )
    repetition_effect = {}
    if 1 in repeat_values and 4 in repeat_values:
        for variant in variants:
            a, concepts = matrices[4, variant, "overall"]
            b, other_concepts = matrices[1, variant, "overall"]
            if concepts != other_concepts:
                raise ValueError("R1/R4 concepts differ")
            repetition_effect[variant] = crossed_summary(a - b, **bootstrap)
    by_participant = {
        f"sub-{subject:02d}": {
            str(repeats): {
                variant: {
                    key: report["conditions"][str(repeats)][variant]["overall"][key]
                    for key in ("concept_macro_accuracy", "concept_macro_margin")
                }
                for variant in variants
            }
            for repeats in repeat_values
        }
        for subject, report in zip(subjects, reports)
    }
    neural_path = destination / "sub-01/eegnet/summary.json"
    neural = None
    if model == "ridge" and 1 in subjects and neural_path.exists():
        neural_report = read_json(neural_path)
        if neural_report["status"] != "completed":
            raise ValueError("Subject-1 EEGNet is incomplete")
        neural = dict(
            subject=1,
            model="Our trained EEGNet EEG-to-CLIP decoder",
            scope="One participant only; concept-resampling intervals condition on this participant, not ten-person EEGNet evidence.",
            conditions={},
            paired_eegnet_minus_subject1_ridge={},
        )
        for repeats in repeat_values:
            neural["conditions"][str(repeats)] = {}
            neural["paired_eegnet_minus_subject1_ridge"][str(repeats)] = {}
            for variant in variants:
                a, concepts = concept_matrix([neural_report], repeats, variant, "overall")
                b, other_concepts = concept_matrix(
                    [reports[subjects.index(1)]], repeats, variant, "overall"
                )
                if concepts != other_concepts:
                    raise ValueError("Ridge/EEGNet concepts differ")
                neural["conditions"][str(repeats)][variant] = crossed_summary(
                    a, **bootstrap
                )
                neural["paired_eegnet_minus_subject1_ridge"][str(repeats)][variant] = (
                    crossed_summary(a - b, **bootstrap)
                )
    metadata = read_json(gallery / "metadata.json")
    result = dict(
        status="completed",
        subjects=subjects,
        decoder=decoder_label
        or f"Our subject-specific {model} EEG-to-frozen-CLIP decoder; not authors published EEG-EditBench performance",
        query_source=str(query_source),
        output=str(output),
        repeat_values=list(repeat_values),
        target_encoder=dict(model=metadata["model"]),
        gallery_dataset=metadata.get("dataset", settings["dataset"]["repository"]),
        aggregation="Average repetitions/edits within participant x concept; then equal weights for participants and shared concepts.",
        uncertainty=dict(
            replicates=bootstrap["repetitions"],
            seed=bootstrap["seed"],
            primary="Crossed participant/shared-concept bootstrap. The concept draw is shared across participants; all contrasts are paired before resampling.",
            secondary="Participant-only intervals condition on the concept gallery; concept-only intervals condition on participants.",
            conditioning="All intervals condition on the already fitted decoders and fixed released edit sets; retraining, model-seed and edit-generation uncertainty are not included.",
            independence="Edits and repeated EEG trials are not independently resampled or counted as participants.",
        ),
        conditions=conditions,
        paired_contrasts=contrasts,
        paired_R4_minus_R1=repetition_effect,
        by_participant=by_participant,
        subject1_eegnet_reference=neural,
        limitations=[
            "Exploratory self-run decoder results, not a reproduction of the authors trained decoders.",
            "True-category text oracle uses the correct category and is privileged, not deployable or EEG-derived.",
            "Original-versus-edit preference measures released image identity/detail discrimination, not semantic answer absence, text hallucination, or calibrated rejection.",
            "CLIP representation preferences and edit realism can influence margins; absolute above-half preference is not by itself neural detail evidence.",
            "R4 averages four selected EEG signals. Where R1 is reported, it averages scores over those same individual trials; these are paired access conditions.",
            "Participant and shared-concept sampling are treated separately from nested edits and repeated trials.",
        ],
    )
    write_json(destination / "cohort_summary.json", result)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(variants))
    plot_styles = [
        (repeats, (i - (len(repeat_values) - 1) / 2) * 0.36, ["#30679c", "#d49242"][i])
        for i, repeats in enumerate(repeat_values)
    ]
    for repeats, offset, color in plot_styles:
        values = [
            conditions[str(repeats)][variant]["overall"]["mean"]["accuracy"]
            for variant in variants
        ]
        bounds = np.asarray(
            [
                conditions[str(repeats)][variant]["overall"][
                    "crossed_participant_concept_bootstrap_95ci"
                ]["accuracy"]
                for variant in variants
            ]
        ).T
        axes[0].bar(x + offset, values, width=0.36, color=color, label=f"R{repeats}")
        # Percentile intervals need not enclose the point estimate.
        axes[0].vlines(x + offset, bounds[0], bounds[1], color="black", linewidth=1)
        axes[0].hlines(
            bounds[0], x + offset - 0.035, x + offset + 0.035, color="black", linewidth=1
        )
        axes[0].hlines(
            bounds[1], x + offset - 0.035, x + offset + 0.035, color="black", linewidth=1
        )
    axes[0].set_xticks(
        x,
        [
            "Aligned EEG",
            "EEG pairing",
            "No-EEG prior",
            "True-category\noracle (privileged)",
        ],
    )
    axes[0].axhline(0.5, color="black", ls="--", lw=1)
    axes[0].set(
        ylim=(0, 1),
        ylabel="Concept-macro original-over-edit preference",
        title=f"Our {model} decoder, {len(subjects)} participants",
    )
    axes[0].legend(title="EEG repeats")
    for repeats, _, color in plot_styles:
        aligned, _ = matrices[repeats, "aligned", "overall"]
        control, _ = matrices[repeats, "pairing_control", "overall"]
        axes[1].plot(
            subjects,
            (aligned - control)[:, :, 0].mean(1),
            marker="o",
            color=color,
            label=f"R{repeats}",
        )
    axes[1].axhline(0, color="black", ls="--", lw=1)
    axes[1].set_xticks(subjects)
    axes[1].set(
        xlabel="Participant",
        ylabel="Aligned minus pairing-control preference",
        title="Paired participant effects on shared concepts",
    )
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(destination / "cohort_comparison.png", dpi=180)
    plt.close(fig)
    return destination / "cohort_summary.json"
