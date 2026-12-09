"""Compare Levy EEGNet fits and evaluate within-sentence pairing controls."""

import csv
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..artifact_paths import renamed_keyword
from .typing_data import epoch_index_path, normalized_fit_config

METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "top5")
_LEGACY_NAMES = {
    "typing_science_v1": "class_balanced",
    "typing_frequency_v2": "unweighted",
}


def _setup(result):
    name = result.get("variant") or result["config"].get("version")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a named EEGNet variant")
    return _LEGACY_NAMES.get(name, name)


def compare_fits(
    reference: str | Path, candidate: str | Path, output: str | Path
) -> Path:
    """Compare key decoding at each jitter amplitude on the same held-out keys.

    Parameters
    ----------
    reference, candidate : str or Path
        JSON reports for the class-balanced and unweighted fits, respectively.
        Both must have the same signal, classes, sentence split and query counts.
    output : str or Path
        Destination for one TSV row per jitter amplitude and metric.

    Returns
    -------
    Path
        The TSV containing scores in percent and candidate-minus-reference
        differences in percentage points.
    """
    reference, candidate, output = map(Path, (reference, candidate, output))
    if output.resolve() in {reference.resolve(), candidate.resolve()}:
        raise ValueError("Use a separate TSV path for the comparison")
    first, second = [json.loads(path.read_text()) for path in (reference, candidate)]
    names = (_setup(first), _setup(second))
    if names[0] == names[1]:
        raise ValueError("Expected two distinct variants")
    for key in (
        "model",
        "classes",
        "eeg_channels",
        "training_n",
        "validation_n",
        "test_n",
    ):
        if first[key] != second[key]:
            raise ValueError(f"The fits differ in {key}")
    left_config = normalized_fit_config(first["config"])
    right_config = normalized_fit_config(second["config"])
    for key in (
        "split_fractions",
        "seed",
        "max_records",
        "epoch_start_s",
        "epoch_end_s",
        "epoch_hz",
    ):
        if left_config[key] != right_config[key]:
            raise ValueError(f"The fits differ in {key}")
    # Archived fits record the source audit. New fits reference their prepared epochs.
    both_have_index = "epoch_index" in left_config and "epoch_index" in right_config
    source = "epoch_index" if both_have_index else "audit"
    if source not in left_config or left_config[source] != right_config.get(source):
        raise ValueError("The fits used different input records")
    left, right = first["test_key_conditions"], second["test_key_conditions"]
    if not left or set(left) != set(right):
        raise ValueError("Expected identical jitter conditions")
    rows = []
    for jitter in sorted(left, key=float):
        n = left[jitter]["n"]
        if n <= 0 or n != right[jitter]["n"] or n != first["test_n"]:
            raise ValueError(f"Unequal test-key support at {jitter} s jitter")
        for metric in METRICS:
            a, b = left[jitter][metric], right[jitter][metric]
            if not all(
                type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1
                for v in (a, b)
            ):
                raise ValueError(
                    f"Expected fractional {metric} scores at {jitter} s jitter"
                )
            rows.append(
                (
                    jitter,
                    n,
                    metric,
                    names[0],
                    f"{100 * a:.4f}",
                    names[1],
                    f"{100 * b:.4f}",
                    f"{100 * (b - a):+.4f}",
                    first.get("job_id"),
                    second.get("job_id"),
                )
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "comparison.tsv"
        with stage.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(
                (
                    "jitter_s",
                    "test_keys",
                    "metric",
                    "reference_setup",
                    "reference_pct",
                    "candidate_setup",
                    "candidate_pct",
                    "candidate_minus_reference_pp",
                    "reference_job_id",
                    "candidate_job_id",
                )
            )
            writer.writerows(rows)
        try:
            os.link(stage, output)
        except FileExistsError:
            if (
                not output.is_file()
                or output.is_symlink()
                or stage.read_bytes() != output.read_bytes()
            ):
                raise FileExistsError(f"Existing comparison differs: {output}") from None
    return output


def shifted_trial_rows(recordings, sentence_groups, seed):
    """Rotate query indices within each recording and held-out sentence.

    Parameters
    ----------
    recordings, sentence_groups : array-like of str
        Recording and sentence identifiers in held-out query order.
    seed : int
        Fit seed used to generate the five within-group permutations.

    Yields
    ------
    numpy.ndarray
        Index vector for one control. Groups with multiple queries use a
        nonzero circular shift, and singleton queries keep their index.
    """
    recordings = np.asarray(recordings, dtype=str)
    sentences = np.asarray(sentence_groups, dtype=str)
    if recordings.ndim != 1 or recordings.shape != sentences.shape:
        raise ValueError("Expected one recording and sentence per query")
    keys = np.char.add(np.char.add(recordings, "|"), sentences)
    cells = [np.flatnonzero(keys == key) for key in np.unique(keys)]
    for replicate in range(5):
        rng = np.random.default_rng(seed + 10000 + replicate)
        permutation = np.arange(len(keys))
        for cell in cells:
            if len(cell) > 1:
                permutation[cell] = np.roll(cell, int(rng.integers(1, len(cell))))
        yield permutation


def _training_majority(fit, classes, epoch_index):
    prior = fit["global_training_frequency_baseline"]
    if "majority_class" in prior:
        return prior["majority_class"]
    if epoch_index is None:
        raise ValueError(
            "Supply epoch_index to recover the training-majority key for an archived fit"
        )
    index_path = epoch_index_path(epoch_index)
    counts = np.zeros(len(classes), dtype=np.int64)
    for record in json.loads(index_path.read_text())["recordings"]:
        with np.load(
            index_path.parent / record["epoch_path"], allow_pickle=False
        ) as data:
            codes = data["codes"][data["splits"] == 0]
            counts += [np.count_nonzero(codes == key) for key in classes]
    if not counts.any():
        raise ValueError("Training epochs contain no retained keys")
    return classes[counts.argmax()]


def _equal_person_sentence(matrix):
    return float(np.nanmean(np.nanmean(matrix, axis=1)))


def _plot(summary, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4))
    FigureCanvasAgg(figure)
    pooled = summary["pooled_accuracy"]
    scores = summary["equal_person_then_sentence_accuracy"]
    axes = figure.subplots(1, 2)
    axes[0].bar(
        ["EEGNet", "Training frequency", "Pairing control"],
        [100 * scores[k] for k in ("aligned", "frequency_prior", "pairing_control_mean")],
    )
    axes[0].set(ylabel="Accuracy (%)", title="Equal person / sentence weight")
    jitter = sorted(summary["timing_jitter"], key=float)
    axes[1].plot(
        [1000 * float(j) for j in jitter],
        [100 * summary["timing_jitter"][j]["accuracy"] for j in jitter],
        marker="o",
    )
    axes[1].axhline(
        100 * pooled["frequency_prior"],
        color="gray",
        linestyle="--",
        label="Training-frequency prior",
    )
    axes[1].set(
        xlabel="Uniform timing jitter half-width (ms)",
        ylabel="Pooled key accuracy (%)",
        title="Same held-out keys, shifted EEG windows",
    )
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)


@renamed_keyword("epoch_manifest", "epoch_index")
def summarize_unweighted(
    result: str | Path,
    predictions: str | Path,
    output_dir: str | Path,
    epoch_index: str | Path | None = None,
) -> Path:
    """Compare the aligned unweighted fit to its frequency prior and five pairing controls.

    Parameters
    ----------
    result : str or Path
        Unweighted fit report for the validation-selected checkpoint.
    predictions : str or Path
        Held-out logits, key labels, and recording, participant and sentence
        identifiers in query order.
    output_dir : str or Path
        Destination for the summary, control permutations and comparison plot.
    epoch_index : str or Path, optional
        Recording-to-epoch-file index for archived reports without the majority key.

    Returns
    -------
    Path
        Summary JSON with pooled and equal-participant-then-sentence scores,
        crossed bootstrap intervals, and jitter sensitivity.
    """
    fit = json.loads(Path(result).read_text())
    if _setup(fit) != "unweighted":
        raise ValueError("Expected the unweighted EEGNet fit")
    with np.load(predictions, allow_pickle=False) as data:
        logits, labels, classes = (data[k] for k in ("logits", "labels", "classes"))
        subjects, sentences, recordings = (
            data[k] for k in ("subject", "sentence_group", "recording")
        )
    if (
        len(labels) != fit["test_n"]
        or not len(labels)
        or logits.shape != (len(labels), len(classes))
        or classes.tolist() != fit["classes"]
        or any(x.shape != (len(labels),) for x in (subjects, sentences, recordings))
    ):
        raise ValueError(
            "Test predictions do not match the fitted classes and query support"
        )
    config = fit["config"]
    predicted = classes[logits.argmax(1)]
    permutations = np.stack(
        list(shifted_trial_rows(recordings, sentences, config["seed"]))
    )
    correct = predicted[permutations] == labels
    controls = fit["same_recording_sentence_pairing_controls"]
    if len(controls) != 5 or not np.allclose(
        correct.mean(axis=1), [c["accuracy"] for c in controls]
    ):
        raise ValueError("Pairing control predictions disagree with the fitted report")
    majority = _training_majority(fit, classes, epoch_index)
    values = {
        "aligned": predicted == labels,
        "frequency_prior": labels == majority,
        "pairing_control_mean": correct.mean(axis=0),
    }
    pooled = {k: float(v.mean()) for k, v in values.items()}
    if not np.isclose(
        pooled["frequency_prior"], fit["global_training_frequency_baseline"]["accuracy"]
    ):
        raise ValueError("Frequency baseline disagrees with the fitted report")

    people, person = np.unique(subjects, return_inverse=True)
    groups, group = np.unique(sentences, return_inverse=True)
    cells = person * len(groups) + group
    counts = np.bincount(cells, minlength=len(people) * len(groups))
    matrices = {}
    for name, value in values.items():
        totals = np.bincount(cells, weights=value, minlength=len(counts))
        means = np.divide(
            totals, counts, where=counts > 0, out=np.full(len(counts), np.nan)
        )
        matrices[name] = means.reshape(len(people), len(groups))
    effects = {}
    for name in ("frequency_prior", "pairing_control_mean"):
        diff = matrices["aligned"] - matrices[name]
        rng = np.random.default_rng(26420261004)
        samples = []
        for _ in range(2000):
            p = rng.integers(0, len(people), len(people))
            g = rng.integers(0, len(groups), len(groups))
            samples.append(_equal_person_sentence(diff[np.ix_(p, g)]))
        effects["aligned_minus_" + name] = {
            "equal_person_then_sentence_difference": _equal_person_sentence(diff),
            "descriptive_crossed_bootstrap_95ci": np.quantile(
                samples, [0.025, 0.975]
            ).tolist(),
        }
    report = {
        "participants": len(people),
        "retained_test_sentence_groups": len(groups),
        "retained_test_keys": len(labels),
        "observed_person_sentence_cells": int((counts > 0).sum()),
        "model_selection": f"{config['gpu_epochs']} epochs with checkpoint selected by validation {fit['selection_metric']}",
        "pooled_accuracy": pooled,
        "equal_person_then_sentence_accuracy": {
            k: _equal_person_sentence(v) for k, v in matrices.items()
        },
        "paired_effects": effects,
        "timing_jitter": {
            s: {k: v[k] for k in METRICS} for s, v in fit["test_key_conditions"].items()
        },
        "interpretation": "Held-out sentence groups from the same participants. Intervals resample "
        "participants and shared sentences conditional on the fitted model.",
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        np.savez_compressed(
            stage / "pairing_control_predictions.npz",
            permutations=permutations,
            correct=correct,
            cell_keys=np.char.add(np.char.add(recordings, "|"), sentences),
            labels=labels,
            classes=classes,
            aligned_predictions=predicted,
        )
        _plot(report, stage / "comparison.png")
        (stage / "summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        for name in ("pairing_control_predictions.npz", "comparison.png", "summary.json"):
            (stage / name).replace(out / name)
    return out / "summary.json"
