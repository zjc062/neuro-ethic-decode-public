"""Participant/stimulus-clustered summaries of the frozen IMAGE/D05 experiment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .retrieval import (
    load_retrieval_config,
    retrieval_training_settings,
    same_retrieval_config,
    save_json,
)


def per_concept(archive, threshold):
    """Compute query-level success and rejection rates for each gallery image.

    Parameters
    ----------
    archive : numpy.lib.npyio.NpzFile
        One condition's held-out scores of shape (queries, 200), target columns,
        and per-query maxima and correctness flags for the 199-image menus.
    threshold : float
        Cosine cutoff fitted on the matching participant, condition and
        repetition count's calibration set.

    Returns
    -------
    dict
        Four arrays of 200 fractions, ordered by gallery column. Repeated
        queries for one image contribute equally to that image's fraction.
    """
    true = archive["target"]
    scores = archive["full_scores"]
    best = scores.max(axis=1)
    closed_correct = (scores[np.arange(len(scores)), true] == best) & (
        (scores == best[:, None]).sum(axis=1) == 1
    )
    accepted = archive["present_max"] > threshold
    values = dict(
        closed_top1=closed_correct,
        present_correct_accepted=accepted & archive["present_correct"],
        present_wrong_accepted=accepted & ~archive["present_correct"],
        absent_false_acceptance=archive["absent_max"] > threshold,
    )
    return {
        k: np.array([v[true == i].mean() for i in range(scores.shape[1])])
        for k, v in values.items()
    }


def bootstrap(matrix, rng, repetitions=2000):
    """Resample participants and shared gallery stimuli independently.

    Parameters
    ----------
    matrix : array_like
        Rates or signed differences of shape (participants, stimuli) with the
        same stimulus in each column across all participants.
    rng : numpy.random.Generator
        Generator shared across the summary's conditions and contrasts.
    repetitions : int
        Number of bootstrap draws. The reference uses 2,000.

    Returns
    -------
    dict
        Grand mean, percentile 95% interval and support on both axes. With
        one participant, only between-stimulus variation contributes.
    """
    matrix = np.asarray(matrix)
    point = float(matrix.mean())
    samples = np.empty(repetitions)
    for b in range(repetitions):
        people = rng.integers(0, matrix.shape[0], matrix.shape[0])
        stimuli = rng.integers(0, matrix.shape[1], matrix.shape[1])
        samples[b] = matrix[np.ix_(people, stimuli)].mean()
    return dict(
        mean=point,
        ci95=list(map(float, np.quantile(samples, [0.025, 0.975]))),
        participant_n=matrix.shape[0],
        stimulus_n=matrix.shape[1],
        uncertainty=f"Crossed participant + shared-stimulus percentile bootstrap, {repetitions} resamples; descriptive, no seed pseudo-replication."
        if matrix.shape[0] > 1
        else "Stimulus-only descriptive bootstrap; n=1 participant, no population inference.",
    )


def summarize(
    config: str | Path | dict,
    model: str = "ridge",
    expected_subjects: int = 10,
    training_config: str | Path | dict | None = None,
):
    """Aggregate retrieval and acceptance over participants and shared test images.

    Parameters
    ----------
    config : str, Path or dict
        Reference or contrastive evaluation settings, including participant IDs,
        seed, score directory and results directory.
    model : str
        Name used when the per-participant score archives and reports were written.
    expected_subjects : int
        Required number of completed participant reports for this cohort.
    training_config : str, Path or dict, optional
        Settings giving the number of bootstrap draws for estimates and contrasts.

    Returns
    -------
    dict
        Per-condition means and crossed bootstrap intervals at R1 and R4, their
        paired aligned-minus-control contrasts, and participant-level results.
        The same report is written under the configured results directory.
    """
    config = load_retrieval_config(config)
    repetitions = retrieval_training_settings(training_config)["summary_bootstrap_draws"]
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("summary_bootstrap_draws must be a positive integer")
    results = Path(config["results"])
    reports = []
    for subject in config["subjects"]:
        path = results / f"sub-{subject:02d}" / f"{model}_results.json"
        if path.exists():
            with path.open() as stream:
                report = json.load(stream)
            if (
                not same_retrieval_config(report["config"], config)
                or report["subject"] != subject
                or report["model"] != model
            ):
                raise ValueError(
                    f"Report does not match participant, model or configuration: {path}"
                )
            reports.append(report)
    if not reports or len(reports) != expected_subjects:
        raise ValueError(
            f"Found {len(reports)} {model} reports; expected {expected_subjects}"
        )
    by_repetition = {}
    rng = np.random.default_rng(config["seed"])
    for repeat in (1, 4):
        conditions = {}
        aligned_matrices: dict[str, np.ndarray] = {}
        for variant in ("aligned", "pairing_control", "no_eeg_prior"):
            participant_rates: dict[str, list[np.ndarray]] = {}
            for report in reports:
                threshold = report["conditions"][str(repeat)][variant]["threshold"]
                file = (
                    Path(config["scratch"])
                    / f"sub-{report['subject']:02d}"
                    / model
                    / f"test_R{repeat}_{variant}.npz"
                )
                with np.load(file, allow_pickle=False) as archive:
                    rates = per_concept(archive, threshold)
                for metric, values in rates.items():
                    participant_rates.setdefault(metric, []).append(values)
            matrices = {k: np.stack(v) for k, v in participant_rates.items()}
            conditions[variant] = {
                k: bootstrap(v, rng, repetitions) for k, v in matrices.items()
            }
            conditions[variant]["by_participant"] = {
                str(r["subject"]): r["conditions"][str(repeat)][variant]["test"]
                for r in reports
            }
            if variant == "aligned":
                aligned_matrices = matrices
            else:
                conditions[variant]["aligned_minus_control"] = {
                    k: bootstrap(aligned_matrices[k] - v, rng, repetitions)
                    for k, v in matrices.items()
                }
        by_repetition[str(repeat)] = conditions
    output = dict(
        model=model,
        subjects=[r["subject"] for r in reports],
        config=config,
        conditions=by_repetition,
    )
    save_json(results / f"{model}_summary_n{len(reports)}.json", output)
    return output
